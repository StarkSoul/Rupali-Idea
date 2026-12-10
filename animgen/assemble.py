"""Stage 5 - Editing and finishing.

Per shot: motion-interpolate 16 -> 24 fps, upscale 720p -> 1080p, fit the clip
to the shot length, lay the dialogue in. Then cut all shots together, add the
optional music bed (ducked under dialogue), and write subtitles.
"""

from __future__ import annotations

import os
import subprocess

from . import config
from .common import OUTPUTS_DIR, VOLUMES, app, assemble_image, outputs_vol

AUDIO_LEAD = 0.25  # seconds of breath before a line starts


def _run(cmd: list[str]):
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {' '.join(cmd)}\n{r.stderr[-3000:]}")


def _duration(path: str) -> float:
    r = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path],
        capture_output=True, text=True,
    )
    return float(r.stdout.strip() or 0)


def _finish_shot(clip: str, audio: str | None, seconds: float, out: str):
    h = config.FINAL_HEIGHT
    w = int(round(h * 16 / 9 / 2) * 2)
    vf = (
        f"minterpolate=fps={config.FINAL_FPS}:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:vsbmc=1,"
        f"scale={w}:{h}:flags=lanczos:force_original_aspect_ratio=decrease,"
        f"pad={w}:{h}:(ow-iw)/2:(oh-ih)/2,"
        f"tpad=stop_mode=clone:stop_duration=10,"
        f"trim=duration={seconds:.3f},setpts=PTS-STARTPTS,format=yuv420p"
    )
    cmd = ["ffmpeg", "-y", "-i", clip]
    if audio:
        cmd += ["-i", audio]
        af = (
            f"[1:a]aresample=48000,aformat=channel_layouts=stereo,"
            f"adelay={int(AUDIO_LEAD * 1000)}:all=1,apad,atrim=duration={seconds:.3f}[a]"
        )
    else:
        cmd += ["-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo"]
        af = f"[1:a]atrim=duration={seconds:.3f}[a]"
    cmd += [
        "-filter_complex", f"[0:v]{vf}[v];{af}",
        "-map", "[v]", "-map", "[a]",
        "-c:v", "libx264", "-preset", "slow", "-crf", "16", "-r", str(config.FINAL_FPS),
        "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
        "-t", f"{seconds:.3f}", out,
    ]
    _run(cmd)


def _srt_time(t: float) -> str:
    ms = int(round(t * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


@app.function(image=assemble_image, volumes=VOLUMES, cpu=16, memory=32768, timeout=4 * 3600)
def assemble(job: str, board: dict, clips: dict, audio: dict, music_path: str | None = None,
             burn_subtitles: bool = False) -> str:
    outputs_vol.reload()
    base = f"{OUTPUTS_DIR}/{job}"
    os.makedirs(f"{base}/final_shots", exist_ok=True)

    names = {c["id"]: c["name"] for c in board["characters"]}
    names["narrator"] = ""
    parts, srt, t = [], [], 0.0
    for i, shot in enumerate(board["shots"]):
        sid = shot["id"]
        if sid not in clips:
            continue
        a = audio.get(sid)
        seconds = shot["seconds"]
        if a:
            seconds = max(seconds, a["seconds"] + AUDIO_LEAD + 0.45)
        if shot.get("_lipsync"):
            seconds = max(seconds, _duration(clips[sid]))
        out = f"{base}/final_shots/{sid}.mp4"
        _finish_shot(clips[sid], a["path"] if a else None, seconds, out)
        parts.append(out)
        if a and shot["line"]:
            who = names.get(shot["speaker_id"], "")
            text = f"{who}: {shot['line']}" if who else shot["line"]
            srt.append(f"{len(srt) + 1}\n{_srt_time(t + AUDIO_LEAD)} --> "
                       f"{_srt_time(t + AUDIO_LEAD + a['seconds'])}\n{text}\n")
        t += seconds

    srt_path = f"{base}/subtitles.srt"
    with open(srt_path, "w", encoding="utf-8") as f:
        f.write("\n".join(srt))

    listfile = f"{base}/concat.txt"
    with open(listfile, "w") as f:
        f.writelines(f"file '{p}'\n" for p in parts)
    cut = f"{base}/cut.mp4"
    _run(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", listfile, "-c", "copy", cut])

    final = f"{base}/final.mp4"
    if music_path and os.path.exists(music_path):
        # Music loops under the whole film and ducks when someone speaks.
        _run([
            "ffmpeg", "-y", "-i", cut, "-stream_loop", "-1", "-i", music_path,
            "-filter_complex",
            "[1:a]aresample=48000,aformat=channel_layouts=stereo,volume=0.35[m];"
            "[0:a]asplit=2[d][sc];"
            "[m][sc]sidechaincompress=threshold=0.03:ratio=8:attack=20:release=400[duck];"
            "[d][duck]amix=inputs=2:duration=first:normalize=0,loudnorm=I=-16:TP=-1.5[a]",
            "-map", "0:v", "-map", "[a]", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
            "-shortest", final,
        ])
    else:
        _run(["ffmpeg", "-y", "-i", cut, "-c:v", "copy", "-af", "loudnorm=I=-16:TP=-1.5",
              "-c:a", "aac", "-b:a", "192k", final])

    if burn_subtitles and srt:
        burned = f"{base}/final_subtitled.mp4"
        _run(["ffmpeg", "-y", "-i", final, "-vf",
              f"subtitles={srt_path}:force_style='FontName=Noto Sans Devanagari,FontSize=22,Outline=2'",
              "-c:v", "libx264", "-preset", "slow", "-crf", "16", "-c:a", "copy", burned])
    outputs_vol.commit()
    return final
