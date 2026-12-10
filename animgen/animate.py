"""Stage 4 - Animation with Wan 2.2 Image-to-Video A14B (MoE, 720p).

Each shot's keyframe is animated into ~5 s segments. Shots longer than one
segment are extended by starting the next segment from the last frame of the
previous one, so motion continues without a cut.
"""

from __future__ import annotations

import math

import modal

from . import config
from .common import OUTPUTS_DIR, VOLUMES, app, diffusion_image, hf_secret, models_vol, outputs_vol


@app.cls(
    image=diffusion_image,
    gpu=config.GPU_VIDEO,
    volumes=VOLUMES,
    secrets=[hf_secret],
    timeout=4 * 3600,
    scaledown_window=300,
    max_containers=config.MAX_PARALLEL_VIDEO,
)
class Animator:
    @modal.enter()
    def load(self):
        import torch
        from diffusers import WanImageToVideoPipeline

        self.torch = torch
        self.pipe = WanImageToVideoPipeline.from_pretrained(config.VIDEO_MODEL, torch_dtype=torch.bfloat16).to("cuda")
        models_vol.commit()

    def _size(self, image):
        import numpy as np

        mod = self.pipe.vae_scale_factor_spatial * self.pipe.transformer.config.patch_size[1]
        aspect = image.height / image.width
        h = round(np.sqrt(config.VIDEO_MAX_AREA * aspect)) // mod * mod
        w = round(np.sqrt(config.VIDEO_MAX_AREA / aspect)) // mod * mod
        return int(w), int(h)

    def _segment(self, image, prompt: str, seed: int):
        w, h = self._size(image)
        image = image.resize((w, h))
        out = self.pipe(
            image=image,
            prompt=prompt,
            negative_prompt=config.NEGATIVE_VIDEO,
            height=h,
            width=w,
            num_frames=config.FRAMES_PER_SEGMENT,
            guidance_scale=config.VIDEO_GUIDANCE,
            guidance_scale_2=config.VIDEO_GUIDANCE_2,
            num_inference_steps=config.VIDEO_STEPS,
            generator=self.torch.Generator("cuda").manual_seed(seed),
        )
        return out.frames[0]  # list of PIL images or np arrays

    @modal.method()
    def animate(self, job: str, shot: dict, keyframe_path: str, seed: int) -> str:
        import os

        import numpy as np
        from diffusers.utils import export_to_video
        from PIL import Image

        outputs_vol.reload()
        image = Image.open(keyframe_path).convert("RGB")
        prompt = (
            f"{config.STYLE_PREFIX}. {shot['motion']} Camera: {shot['camera']}. "
            f"Smooth, fluid, expressive character animation with appealing timing."
        )
        if shot.get("line") and shot.get("speaker_id") not in ("", "narrator"):
            prompt += " The speaking character talks with natural lip and facial movement."

        seg_seconds = (config.FRAMES_PER_SEGMENT - 1) / config.VIDEO_FPS
        n_seg = max(1, math.ceil(shot["seconds"] / seg_seconds - 0.15))

        frames: list = []
        cur = image
        for i in range(n_seg):
            seg = self._segment(cur, prompt, seed + i)
            seg = [f if isinstance(f, Image.Image) else Image.fromarray((np.asarray(f) * 255).clip(0, 255).astype("uint8")) for f in seg]
            frames.extend(seg if i == 0 else seg[1:])
            cur = seg[-1]

        n_keep = min(len(frames), int(round(shot["seconds"] * config.VIDEO_FPS)) + 1)
        frames = frames[:n_keep]

        path = f"{OUTPUTS_DIR}/{job}/clips/{shot['id']}.mp4"
        os.makedirs(os.path.dirname(path), exist_ok=True)
        export_to_video(frames, path, fps=config.VIDEO_FPS)
        outputs_vol.commit()
        return path
