"""Stage 4b - Talking shots with Wan 2.2 Speech-to-Video (S2V-14B).

For shots where an on-screen character speaks, S2V animates the keyframe
driven by the dialogue audio: real lip-sync, facial acting and body motion,
and the clip is as long as the line.
"""

from __future__ import annotations

import modal

from . import config
from .common import MODELS_DIR, OUTPUTS_DIR, VOLUMES, app, hf_secret, lipsync_image, models_vol, outputs_vol

CKPT = f"{MODELS_DIR}/wan2.2-s2v-14b"


@app.cls(
    image=lipsync_image,
    gpu=config.GPU_LIPSYNC,
    volumes=VOLUMES,
    secrets=[hf_secret],
    timeout=4 * 3600,
    scaledown_window=300,
    max_containers=config.MAX_PARALLEL_VIDEO,
)
class LipSync:
    @modal.enter()
    def fetch(self):
        import os

        from huggingface_hub import snapshot_download

        if not os.path.exists(f"{CKPT}/.complete"):
            snapshot_download(config.LIPSYNC_MODEL, local_dir=CKPT)
            open(f"{CKPT}/.complete", "w").close()
            models_vol.commit()

    @modal.method()
    def talk(self, job: str, shot: dict, keyframe_path: str, audio_path: str, seed: int) -> str:
        import os
        import subprocess

        outputs_vol.reload()
        out = f"{OUTPUTS_DIR}/{job}/clips/{shot['id']}.mp4"
        os.makedirs(os.path.dirname(out), exist_ok=True)
        prompt = (
            f"{config.STYLE_PREFIX}. {shot['motion']} The character speaks "
            f"{shot.get('emotion') or 'naturally'} with clear lip sync and expressive facial acting. "
            f"Camera: {shot['camera']}."
        )
        cmd = [
            "python", "generate.py",
            "--task", "s2v-14B",
            "--size", "1024*704",
            "--ckpt_dir", CKPT,
            "--offload_model", "False",
            "--convert_model_dtype",
            "--prompt", prompt,
            "--image", keyframe_path,
            "--audio", audio_path,
            "--base_seed", str(seed),
            "--save_file", out,
        ]
        r = subprocess.run(cmd, cwd="/opt/Wan2.2", capture_output=True, text=True)
        if r.returncode != 0 or not os.path.exists(out):
            raise RuntimeError(f"S2V failed for {shot['id']}:\n{r.stdout[-3000:]}\n{r.stderr[-3000:]}")
        outputs_vol.commit()
        return out
