"""Shared Modal objects: the App, container images, volumes and secrets.

Every stage module imports `app` from here so the whole pipeline deploys as
one Modal app called `animgen`.
"""

from __future__ import annotations

import modal

from . import config

app = modal.App(config.APP_NAME)

# ---------------------------------------------------------------- volumes
# Model weights are cached once in a volume so containers start fast.
models_vol = modal.Volume.from_name("animgen-models", create_if_missing=True)
# Every job writes its storyboard, keyframes, clips, audio and final video here.
outputs_vol = modal.Volume.from_name("animgen-outputs", create_if_missing=True)

MODELS_DIR = "/models"
OUTPUTS_DIR = "/outputs"
VOLUMES = {MODELS_DIR: models_vol, OUTPUTS_DIR: outputs_vol}

HF_ENV = {
    "HF_HOME": f"{MODELS_DIR}/hf",
    "HF_HUB_CACHE": f"{MODELS_DIR}/hf/hub",
    "TOKENIZERS_PARALLELISM": "false",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
}

# ---------------------------------------------------------------- secrets
# `modal secret create huggingface HF_TOKEN=hf_xxx`
# Optional, only if config.DIRECTOR_BACKEND == "claude":
# `modal secret create anthropic ANTHROPIC_API_KEY=sk-ant-xxx`
hf_secret = modal.Secret.from_name("huggingface")

# ---------------------------------------------------------------- images
_base = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("ffmpeg", "git", "libgl1", "libglib2.0-0")
    .env(HF_ENV)
)

# Diffusion image: Qwen-Image (keyframes) + Wan 2.2 (animation).
diffusion_image = _base.uv_pip_install(
    "torch==2.8.0",
    "torchvision==0.23.0",
    f"diffusers=={config.DIFFUSERS_VERSION}",
    "transformers>=4.57",
    "accelerate>=1.10",
    "peft>=0.17",
    "sentencepiece",
    "protobuf",
    "ftfy",
    "numpy<2.3",
    "pillow",
    "imageio[ffmpeg]",
    "imageio-ffmpeg",
    "hf_xet",
    "huggingface_hub>=0.34",
)

# Text-to-speech image: Indic Parler-TTS speaks Hindi + English (and 19 more
# Indian languages). parler-tts pins its own transformers, so it lives apart.
tts_image = _base.uv_pip_install(
    "torch==2.8.0",
    "torchaudio==2.8.0",
    "git+https://github.com/huggingface/parler-tts.git",
    "soundfile",
    "numpy<2.3",
    "hf_xet",
)

# Lip-sync image: the official Wan 2.2 repo for speech-to-video (S2V-14B).
lipsync_image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu22.04", add_python="3.11")
    .apt_install("ffmpeg", "git", "libgl1", "libglib2.0-0", "build-essential", "ninja-build")
    .env(HF_ENV)
    .uv_pip_install("torch==2.8.0", "torchvision==0.23.0", "torchaudio==2.8.0", "packaging", "wheel", "psutil")
    .run_commands(
        f"git clone https://github.com/Wan-Video/Wan2.2.git /opt/Wan2.2 && cd /opt/Wan2.2 && git checkout {config.WAN_REPO_REF}",
        # flash_attn is optional for Wan; install a prebuilt wheel if one matches, else skip.
        "pip install flash-attn --no-build-isolation || echo 'flash-attn not installed, using sdpa'",
        "cd /opt/Wan2.2 && grep -v -i flash_attn requirements.txt > /tmp/req.txt && pip install -r /tmp/req.txt",
        "cd /opt/Wan2.2 && (test -f requirements_s2v.txt && pip install -r requirements_s2v.txt || true)",
        "pip install 'huggingface_hub[cli]>=0.34' hf_xet soundfile",
    )
)

# Open-source director LLM served with vLLM (structured JSON output).
llm_image = (
    modal.Image.debian_slim(python_version="3.12")
    .env(HF_ENV)
    .uv_pip_install(f"vllm=={config.VLLM_VERSION}", "hf_xet", "huggingface_hub")
)

# Orchestrator / optional Claude director image.
director_image = modal.Image.debian_slim(python_version="3.11").uv_pip_install(
    "anthropic>=2.20", "pydantic>=2", "soundfile"
)

# Assembly image: ffmpeg + a little Python.
assemble_image = _base.apt_install("fonts-noto-core").uv_pip_install("numpy<2.3", "soundfile", "pillow")
