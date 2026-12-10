"""Stage 1 - the Director.

Turns the user's instruction (Hindi, English or Hinglish) into a complete,
shot-by-shot storyboard: characters with fixed visual designs and voices,
locations, and for every shot a keyframe description, a motion/camera
description and the line of dialogue (if any).

Default director: Qwen3-Next-80B-A3B-Instruct on your own Modal GPU (no API key).
Set config.DIRECTOR_BACKEND = "claude" to use Claude Opus 5.5 instead.
"""

from __future__ import annotations

import json

from . import config
import modal

from .common import MODELS_DIR, VOLUMES, app, director_image, hf_secret, llm_image, models_vol

_str = {"type": "string"}

STORYBOARD_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["title", "logline", "language", "characters", "locations", "shots"],
    "properties": {
        "title": _str,
        "logline": _str,
        "language": {"type": "string", "enum": ["hindi", "english", "hinglish"]},
        "characters": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["id", "name", "visual_design", "voice", "gender", "age_group"],
                "properties": {
                    "id": _str,
                    "name": _str,
                    "visual_design": _str,
                    "voice": _str,
                    "gender": {"type": "string", "enum": ["male", "female", "other"]},
                    "age_group": {"type": "string", "enum": ["child", "teen", "adult", "elder", "creature"]},
                },
            },
        },
        "locations": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["id", "description"],
                "properties": {"id": _str, "description": _str},
            },
        },
        "shots": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": [
                    "id", "location_id", "character_ids", "keyframe", "motion",
                    "camera", "speaker_id", "line", "emotion", "seconds",
                ],
                "properties": {
                    "id": _str,
                    "location_id": _str,
                    "character_ids": {"type": "array", "items": _str},
                    "keyframe": _str,
                    "motion": _str,
                    "camera": _str,
                    "speaker_id": _str,
                    "line": _str,
                    "emotion": _str,
                    "seconds": {"type": "number"},
                },
            },
        },
    },
}

SYSTEM_PROMPT = """You are the director and head of story at a world-class 3D animation studio.
You turn a client's instruction into a production-ready storyboard for an AI pipeline.

Absolute rule: follow every instruction in the client's request - story, characters,
names, setting, tone, language, length, ending, any specific line or shot they ask for.
Never drop, soften or replace something they asked for. If something is unspecified,
make the choice a top animation studio would make.

How the pipeline uses your storyboard (write for it):
- Each character gets ONE reference sheet from `visual_design`, reused in every shot.
  Make it exhaustive and fixed: species, age, body shape, face shape, eye colour,
  hair style+colour, skin tone, exact outfit with colours, accessories. 60-90 words, English.
- `voice`: an English description for a TTS model: gender, age, pitch, pace, timbre,
  emotional colour, e.g. "a young girl with a bright, high-pitched, energetic voice,
  speaking quickly". Every character must sound clearly different.
- Each shot = one keyframe image, then animated. `keyframe` (English, 50-90 words):
  the exact frozen moment - who is where, pose, facial expression, action, framing,
  lighting, background from the location. Name characters by name.
- `motion` (English, 25-60 words): what moves during the shot - body acting, facial
  acting, environment motion (wind, water, particles). Keep it physically simple and
  achievable in ~5 seconds; one clear action per shot.
- `camera`: one camera move (slow push in, gentle pan left, static, orbit, crane up...).
- `speaker_id`: the character id who speaks in this shot, "narrator" for voice-over,
  or "" for no speech. At most one speaker per shot. The speaker must be visible in
  the shot unless they are the narrator.
- `line`: the spoken words. Hindi -> Devanagari script; English -> English;
  Hinglish -> Devanagari for Hindi words, Latin script only for English words.
  Keep each line under ~18 words so it fits one shot. "" if no speech.
- `emotion`: how the line is delivered (joyful, whispering, angry...), "" if none.
- `seconds`: 4-8. Silent shots 4-5 s; a spoken shot is long enough for its line.
- Use ids like "c1", "c2" for characters, "l1" for locations, "s001" for shots.
- Total of all `seconds` must match the requested runtime (within 10%).
- Real film grammar: establishing shot, varied shot sizes (wide, medium, close-up),
  reaction shots, a clear beginning, middle and satisfying end.
- At most 4 characters in one shot; prefer 1-2 for clarity.
"""


def _user_message(instruction: str, minutes: float, language: str) -> str:
    target_s = int(minutes * 60)
    return (
        f"Client instruction (follow it exactly):\n<<<\n{instruction}\n>>>\n\n"
        f"Target runtime: {target_s} seconds (~{max(1, round(target_s / 5.5))} shots).\n"
        f"Spoken language: {language}.\n"
        "Write the complete storyboard as JSON matching the schema."
    )


@app.cls(
    image=llm_image,
    gpu=config.GPU_DIRECTOR,
    volumes=VOLUMES,
    secrets=[hf_secret],
    timeout=3600,
    scaledown_window=120,
)
class QwenDirector:
    """Open-source director: Qwen3-Next-80B-A3B-Instruct on vLLM, JSON-schema constrained."""

    @modal.enter()
    def load(self):
        from vllm import LLM

        self.llm = LLM(
            model=config.QWEN_DIRECTOR_MODEL,
            max_model_len=32768,
            gpu_memory_utilization=0.90,
            download_dir=f"{MODELS_DIR}/hf/hub",
        )
        models_vol.commit()

    @modal.method()
    def write(self, instruction: str, minutes: float, language: str) -> dict:
        from vllm import SamplingParams
        from vllm.sampling_params import StructuredOutputsParams

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": _user_message(instruction, minutes, language)},
        ]
        params = SamplingParams(
            temperature=0.7,
            top_p=0.8,
            max_tokens=24000,
            structured_outputs=StructuredOutputsParams(json=STORYBOARD_SCHEMA),
        )
        last_err = None
        for attempt in range(3):
            out = self.llm.chat(messages, params)[0].outputs[0]
            try:
                return validate(json.loads(out.text))
            except (json.JSONDecodeError, KeyError, TypeError) as e:
                last_err = f"{e} (finish_reason={out.finish_reason})"
        raise RuntimeError(f"Director could not produce a valid storyboard: {last_err}")


def _claude_write(instruction: str, minutes: float, language: str) -> dict:
    import anthropic

    client = anthropic.Anthropic()
    with client.beta.messages.stream(
        model=config.CLAUDE_DIRECTOR_MODEL,
        max_tokens=64000,
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
        thinking={"type": "adaptive"},
        output_config={
            "effort": "high",
            "format": {"type": "json_schema", "schema": STORYBOARD_SCHEMA},
        },
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": _user_message(instruction, minutes, language)}],
    ) as stream:
        msg = stream.get_final_message()

    if msg.stop_reason == "refusal":
        raise RuntimeError(f"Director declined the request: {msg.stop_details}")
    if msg.stop_reason == "max_tokens":
        raise RuntimeError("Storyboard was cut off (max_tokens). Ask for a shorter film.")
    text = next(b.text for b in msg.content if b.type == "text")
    return validate(json.loads(text))


if config.DIRECTOR_BACKEND == "claude":
    # Registered only when chosen, so no "anthropic" secret is needed otherwise.
    claude_director = app.function(
        image=director_image,
        secrets=[modal.Secret.from_name("anthropic")],
        timeout=1800,
        name="claude_director",
    )(_claude_write)


def write_storyboard(instruction: str, minutes: float, language: str) -> dict:
    """Call from a local entrypoint: runs the configured director on Modal."""
    if config.DIRECTOR_BACKEND == "claude":
        return claude_director.remote(instruction, minutes, language)
    return QwenDirector().write.remote(instruction, minutes, language)


def validate(board: dict) -> dict:
    """Repair small inconsistencies so later stages never crash on them."""
    char_ids = {c["id"] for c in board["characters"]}
    loc_ids = {l["id"] for l in board["locations"]}
    for i, s in enumerate(board["shots"]):
        s["id"] = f"s{i + 1:03d}"
        s["character_ids"] = [c for c in s["character_ids"] if c in char_ids][:4]
        if s["location_id"] not in loc_ids and board["locations"]:
            s["location_id"] = board["locations"][0]["id"]
        if s["speaker_id"] not in char_ids and s["speaker_id"] != "narrator":
            s["speaker_id"] = ""
        if not s["line"].strip():
            s["speaker_id"], s["line"] = "", ""
        if s["speaker_id"] and s["speaker_id"] != "narrator" and s["speaker_id"] not in s["character_ids"]:
            s["character_ids"] = ([s["speaker_id"]] + s["character_ids"])[:4]
        s["seconds"] = float(min(max(s["seconds"], 3.0), 10.0))
    return board
