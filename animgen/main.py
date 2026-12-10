"""AnimGen - instruction-following 3D animated film generator on Modal.

Usage (from the repo root):

    # whole film, end to end
    modal run -m animgen.main --prompt "..." --minutes 3 --language hindi

    # review / edit the storyboard first, then render it
    modal run -m animgen.main --prompt "..." --minutes 3 --storyboard-only
    modal run -m animgen.main --job <job> --board-file board.json

    # long films: run on Modal even if your laptop closes
    modal run --detach -m animgen.main --prompt "..." --minutes 5

Re-running with the same --job resumes: finished keyframes, clips and audio
are reused, so a failed shot costs only that shot.
"""

from __future__ import annotations

import hashlib
import json
import os
import time

from . import config
from .animate import Animator
from .assemble import assemble
from .common import OUTPUTS_DIR, VOLUMES, app, director_image, outputs_vol
from .director import validate, write_storyboard
from .keyframes import ArtDept
from .lipsync import LipSync
from .voice import VoiceCast, pick_speaker


def _seed(*parts) -> int:
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:8], 16)


def _log(job: str, msg: str, state: str = "rendering"):
    """Print progress and keep a status.json in the job folder for the web UI."""
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(f"[{job}] {line}", flush=True)
    path = f"{OUTPUTS_DIR}/{job}/status.json"
    try:
        with open(path, encoding="utf-8") as f:
            st = json.load(f)
    except (OSError, ValueError):
        st = {"log": []}
    st["state"] = state
    st["log"] = (st.get("log", []) + [line])[-200:]
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(st, f, ensure_ascii=False)
    outputs_vol.commit()


@app.function(image=director_image, volumes=VOLUMES, timeout=1800)
def storyboard_job(job: str, prompt: str, minutes: float, language: str) -> dict:
    """Write a storyboard on Modal and save it as <job>/board.json (used by the web UI)."""
    _log(job, "Director is writing the storyboard ...", "writing")
    try:
        board = write_storyboard(prompt, minutes, language)
    except Exception as e:
        _log(job, f"Storyboard failed: {str(e)[:1500]}", "error")
        raise
    with open(f"{OUTPUTS_DIR}/{job}/board.json", "w", encoding="utf-8") as f:
        json.dump(board, f, ensure_ascii=False, indent=2)
    with open(f"{OUTPUTS_DIR}/{job}/request.json", "w", encoding="utf-8") as f:
        json.dump({"prompt": prompt, "minutes": minutes, "language": language}, f, ensure_ascii=False)
    _log(job, f"Storyboard ready: {board['title']} ({len(board['shots'])} shots)", "storyboard")
    return board


@app.function(image=director_image, volumes=VOLUMES, timeout=24 * 3600)
def produce(job: str, board: dict, lipsync: bool = True, music_path: str | None = None,
            burn_subtitles: bool = False) -> dict:
    """Run every stage after the storyboard. Runs on Modal (CPU) and fans out to GPUs."""
    try:
        result = _produce(job, board, lipsync, music_path, burn_subtitles)
    except Exception as e:
        _log(job, f"Render failed: {str(e)[:1500]}", "error")
        raise
    _log(job, f"Film ready. Failed shots: {result['failed'] or 'none'}", "done")
    return result


def _produce(job: str, board: dict, lipsync: bool, music_path: str | None, burn_subtitles: bool) -> dict:
    base = f"{OUTPUTS_DIR}/{job}"
    os.makedirs(base, exist_ok=True)
    with open(f"{base}/board.json", "w", encoding="utf-8") as f:
        json.dump(board, f, ensure_ascii=False, indent=2)
    outputs_vol.commit()

    chars = {c["id"]: c for c in board["characters"]}
    locs = {l["id"]: l for l in board["locations"]}
    shots = board["shots"]
    language = board.get("language", "hindi")
    exists = lambda p: os.path.exists(p) and os.path.getsize(p) > 0  # noqa: E731

    # ---- voices (start first, runs in parallel with the art department)
    narrator = {"id": "narrator", "name": "Narrator", "gender": "male",
                "voice": "a warm, deep, calm storyteller voice with a gentle pace"}
    speakers = {}
    for i, c in enumerate(list(chars.values()) + [narrator]):
        speakers[c["id"]] = pick_speaker(language, c["gender"], i)
    lines = []
    for s in shots:
        if s["line"] and not exists(f"{base}/audio/{s['id']}.wav"):
            c = chars.get(s["speaker_id"], narrator)
            lines.append({
                "shot_id": s["id"], "text": s["line"], "speaker": speakers[c["id"]],
                "voice": c["voice"], "emotion": s["emotion"], "seed": _seed(job, c["id"]),
            })
    voice_call = VoiceCast().speak_all.spawn(job, lines) if lines else None
    _log(job, f"voice: {len(lines)} lines queued")

    # ---- character sheets + location plates
    art = ArtDept()
    todo_c = [c for c in chars.values() if not exists(f"{base}/characters/{c['id']}.png")]
    todo_l = [l for l in locs.values() if not exists(f"{base}/locations/{l['id']}.png")]
    calls = [art.character_sheet.spawn(job, c, _seed(job, c["id"])) for c in todo_c]
    calls += [art.location_plate.spawn(job, l, _seed(job, l["id"])) for l in todo_l]
    for c in calls:
        c.get()
    _log(job, f"art: {len(todo_c)} character sheets, {len(todo_l)} location plates")

    # ---- keyframes
    calls = {}
    for s in shots:
        if exists(f"{base}/keyframes/{s['id']}.png"):
            continue
        cids = s["character_ids"]
        calls[s["id"]] = art.keyframe.spawn(
            job, s,
            [f"{base}/characters/{c}.png" for c in cids],
            [chars[c]["name"] for c in cids],
            f"{base}/locations/{s['location_id']}.png" if s["location_id"] in locs else None,
            locs.get(s["location_id"], {}).get("description", ""),
            _seed(job, s["id"], "kf"),
        )
    for sid, c in calls.items():
        c.get()
    _log(job, f"keyframes: {len(calls)} rendered")

    # ---- dialogue audio
    audio = voice_call.get() if voice_call else {}
    for s in shots:
        p = f"{base}/audio/{s['id']}.wav"
        if s["line"] and s["id"] not in audio and exists(p):
            import soundfile as sf  # only needed on resume
            audio[s["id"]] = {"path": p, "seconds": sf.info(p).duration}

    # ---- animation (lip-synced S2V for on-screen speakers, I2V for the rest)
    animator, talker = Animator(), LipSync()
    calls = {}
    for s in shots:
        out = f"{base}/clips/{s['id']}.mp4"
        kf = f"{base}/keyframes/{s['id']}.png"
        on_screen_talk = lipsync and s["id"] in audio and s["speaker_id"] in chars
        s["_lipsync"] = bool(on_screen_talk)
        if exists(out):
            continue
        if on_screen_talk:
            calls[s["id"]] = ("s2v", talker.talk.spawn(job, s, kf, audio[s["id"]]["path"], _seed(job, s["id"], "v")))
        else:
            calls[s["id"]] = ("i2v", animator.animate.spawn(job, s, kf, _seed(job, s["id"], "v")))
    _log(job, f"animation: {len(calls)} shots on up to {config.MAX_PARALLEL_VIDEO} GPUs")

    clips, failed = {}, []
    for sid, (kind, c) in calls.items():
        try:
            clips[sid] = c.get()
        except Exception as e:  # lip-sync failure -> fall back to plain animation
            _log(job, f"{sid} {kind} failed: {str(e)[:400]}")
            shot = next(x for x in shots if x["id"] == sid)
            if kind == "s2v":
                shot["_lipsync"] = False
                try:
                    clips[sid] = animator.animate.remote(job, shot, f"{base}/keyframes/{sid}.png", _seed(job, sid, "v2"))
                    continue
                except Exception as e2:
                    _log(job, f"{sid} fallback failed: {str(e2)[:400]}")
            failed.append(sid)
    outputs_vol.reload()
    for s in shots:
        p = f"{base}/clips/{s['id']}.mp4"
        if s["id"] not in clips and exists(p):
            clips[s["id"]] = p
    _log(job, f"animation done: {len(clips)} clips, failed: {failed or 'none'}")

    # ---- edit
    final = assemble.remote(job, board, clips, audio, music_path, burn_subtitles)
    _log(job, f"final film: {final}")
    return {"final": final, "failed": failed, "shots": len(shots)}


@app.local_entrypoint()
def main(prompt: str = "", minutes: float = 2.0, language: str = "hindi", job: str = "",
         storyboard_only: bool = False, board_file: str = "", lipsync: bool = True,
         music: str = "", subtitles: bool = False, out_dir: str = "renders"):
    job = job or time.strftime("film-%Y%m%d-%H%M%S")

    if board_file:
        with open(board_file, encoding="utf-8") as f:
            board = validate(json.load(f))
    else:
        if not prompt:
            raise SystemExit("Give --prompt \"your story instruction\" (Hindi or English), or --board-file.")
        print(f"[{job}] writing storyboard ...")
        board = write_storyboard(prompt, minutes, language)

    os.makedirs(out_dir, exist_ok=True)
    board_path = os.path.join(out_dir, f"{job}.board.json")
    with open(board_path, "w", encoding="utf-8") as f:
        json.dump(board, f, ensure_ascii=False, indent=2)
    total = sum(s["seconds"] for s in board["shots"])
    print(f"[{job}] '{board['title']}': {len(board['characters'])} characters, "
          f"{len(board['shots'])} shots, ~{total / 60:.1f} min -> {board_path}")
    if storyboard_only:
        print(f"Edit it if you like, then: modal run -m animgen.main --job {job} --board-file {board_path}")
        return

    music_path = None
    if music:
        music_path = f"{OUTPUTS_DIR}/{job}/music{os.path.splitext(music)[1]}"
        with outputs_vol.batch_upload(force=True) as b:
            b.put_file(music, music_path.removeprefix(OUTPUTS_DIR))

    result = produce.remote(job, board, lipsync, music_path, subtitles)
    local = os.path.join(out_dir, f"{job}.mp4")
    with open(local, "wb") as f:
        for chunk in outputs_vol.read_file(result["final"].removeprefix(OUTPUTS_DIR)):
            f.write(chunk)
    print(f"[{job}] done -> {local}  (failed shots: {result['failed'] or 'none'})")
