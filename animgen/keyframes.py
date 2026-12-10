"""Stage 2 - Art department.

1. Character reference sheets with Qwen-Image (one per character, reused everywhere).
2. Location plates with Qwen-Image.
3. Shot keyframes with Qwen-Image-Edit-2509, conditioned on the character sheets
   (and the location plate) so faces, outfits and colours stay consistent from
   the first shot to the last.
"""

from __future__ import annotations

import modal

from . import config
from .common import OUTPUTS_DIR, VOLUMES, app, diffusion_image, hf_secret, models_vol, outputs_vol


@app.cls(
    image=diffusion_image,
    gpu=config.GPU_IMAGE,
    volumes=VOLUMES,
    secrets=[hf_secret],
    timeout=3600,
    scaledown_window=300,
    max_containers=config.MAX_PARALLEL_IMAGE,
)
class ArtDept:
    @modal.enter()
    def load(self):
        import torch
        from diffusers import QwenImageEditPlusPipeline, QwenImagePipeline

        self.torch = torch
        self.t2i = QwenImagePipeline.from_pretrained(config.IMAGE_MODEL, torch_dtype=torch.bfloat16).to("cuda")
        # Share the Qwen2.5-VL text encoder and VAE between both pipelines (same
        # weights) so both 20B transformers fit on one H200 together.
        self.edit = QwenImageEditPlusPipeline.from_pretrained(
            config.IMAGE_EDIT_MODEL,
            text_encoder=self.t2i.text_encoder,
            vae=self.t2i.vae,
            torch_dtype=torch.bfloat16,
        ).to("cuda")
        models_vol.commit()

    def _gen(self, seed: int):
        return self.torch.Generator("cuda").manual_seed(seed)

    @modal.method()
    def character_sheet(self, job: str, char: dict, seed: int) -> str:
        prompt = (
            f"{config.STYLE_PREFIX}. Character design reference: full body, front view, "
            f"standing in a neutral friendly pose, centered, plain soft light-grey studio "
            f"background, even lighting, entire character visible from head to toe. "
            f"{char['name']}: {char['visual_design']}"
        )
        img = self.t2i(
            prompt=prompt,
            negative_prompt=config.NEGATIVE_IMAGE,
            width=1024,
            height=1024,
            num_inference_steps=config.IMAGE_STEPS,
            true_cfg_scale=config.IMAGE_CFG,
            generator=self._gen(seed),
        ).images[0]
        path = f"{OUTPUTS_DIR}/{job}/characters/{char['id']}.png"
        _save(img, path)
        return path

    @modal.method()
    def location_plate(self, job: str, loc: dict, seed: int) -> str:
        prompt = (
            f"{config.STYLE_PREFIX}. Empty environment establishing shot, no characters, "
            f"wide cinematic composition. {loc['description']}"
        )
        img = self.t2i(
            prompt=prompt,
            negative_prompt=config.NEGATIVE_IMAGE + ", people, characters",
            width=config.KEYFRAME_W,
            height=config.KEYFRAME_H,
            num_inference_steps=config.IMAGE_STEPS,
            true_cfg_scale=config.IMAGE_CFG,
            generator=self._gen(seed),
        ).images[0]
        path = f"{OUTPUTS_DIR}/{job}/locations/{loc['id']}.png"
        _save(img, path)
        return path

    @modal.method()
    def keyframe(self, job: str, shot: dict, char_paths: list[str], names: list[str],
                 loc_path: str | None, loc_desc: str, seed: int) -> str:
        from PIL import Image

        outputs_vol.reload()
        refs = [Image.open(p).convert("RGB") for p in char_paths[:3]]
        if loc_path and len(refs) < 3:
            refs.append(Image.open(loc_path).convert("RGB"))

        if refs:
            ref_txt = "; ".join(f"the character in reference image {i + 1} is {n}" for i, n in enumerate(names[:3]))
            if loc_path and len(char_paths) < 3:
                ref_txt += f"; the last reference image shows the location"
            prompt = (
                f"{config.STYLE_PREFIX}. Create a new cinematic 16:9 film frame. {ref_txt}. "
                f"Keep every character exactly on-model: same face, proportions, hair, colours "
                f"and outfit as their reference. Scene: {shot['keyframe']} Setting: {loc_desc}. "
                f"Camera framing: {shot['camera']}."
            )
            img = self.edit(
                image=refs,
                prompt=prompt,
                negative_prompt=config.NEGATIVE_IMAGE,
                width=config.KEYFRAME_W,
                height=config.KEYFRAME_H,
                num_inference_steps=config.IMAGE_STEPS,
                true_cfg_scale=config.IMAGE_CFG,
                generator=self._gen(seed),
            ).images[0]
        else:
            img = self.t2i(
                prompt=f"{config.STYLE_PREFIX}. {shot['keyframe']} Setting: {loc_desc}.",
                negative_prompt=config.NEGATIVE_IMAGE,
                width=config.KEYFRAME_W,
                height=config.KEYFRAME_H,
                num_inference_steps=config.IMAGE_STEPS,
                true_cfg_scale=config.IMAGE_CFG,
                generator=self._gen(seed),
            ).images[0]

        img = img.convert("RGB").resize((config.KEYFRAME_W, config.KEYFRAME_H), Image.LANCZOS)
        path = f"{OUTPUTS_DIR}/{job}/keyframes/{shot['id']}.png"
        _save(img, path)
        return path


def _save(img, path: str):
    import os

    os.makedirs(os.path.dirname(path), exist_ok=True)
    img.save(path)
    outputs_vol.commit()
