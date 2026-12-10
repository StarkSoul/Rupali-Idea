"""Central settings. Change models, GPUs and quality knobs here."""

APP_NAME = "animgen"

# ------------------------------------------------------------------ GPUs
# H200 (141 GB) holds both 14B Wan 2.2 experts + text encoder in bf16 with
# no offloading. "B200" also works and is faster where available.
GPU_VIDEO = "H200"
GPU_IMAGE = "H200"
GPU_LIPSYNC = "H200"
GPU_TTS = "L40S"

# How many GPU containers may render shots at the same time. More = faster
# films, same total GPU-hours. A 3-minute film is ~35-45 shots.
MAX_PARALLEL_VIDEO = 12
MAX_PARALLEL_IMAGE = 4

# ------------------------------------------------------------------ models
DIFFUSERS_VERSION = "0.43.0"
IMAGE_MODEL = "Qwen/Qwen-Image"                  # character sheets, locations
IMAGE_EDIT_MODEL = "Qwen/Qwen-Image-Edit-2509"   # keyframes that keep characters consistent
VIDEO_MODEL = "Wan-AI/Wan2.2-I2V-A14B-Diffusers"  # image -> 5 s animated clip
LIPSYNC_MODEL = "Wan-AI/Wan2.2-S2V-14B"          # image + speech -> talking clip
WAN_REPO_REF = "main"
TTS_MODEL = "ai4bharat/indic-parler-tts"         # Hindi + English speech
# Director = the LLM that writes the storyboard.
#   "qwen"   -> open-source, runs on your Modal GPU, no extra API key (default)
#   "claude" -> Claude Opus 5.5, needs a Modal secret named "anthropic"
DIRECTOR_BACKEND = "qwen"
QWEN_DIRECTOR_MODEL = "Qwen/Qwen3-Next-80B-A3B-Instruct-FP8"
GPU_DIRECTOR = "H200"
VLLM_VERSION = "0.35.0"
CLAUDE_DIRECTOR_MODEL = "claude-opus-5-5"

# ------------------------------------------------------------------ quality
# Wan 2.2 A14B native output: 16 fps, 81 frames = ~5 s per segment.
VIDEO_FPS = 16
FRAMES_PER_SEGMENT = 81
VIDEO_STEPS = 40
VIDEO_GUIDANCE = 3.5
VIDEO_GUIDANCE_2 = 3.5
VIDEO_MAX_AREA = 1280 * 720

KEYFRAME_W, KEYFRAME_H = 1280, 720
IMAGE_STEPS = 50
IMAGE_CFG = 4.0

FINAL_FPS = 24          # motion-interpolated from 16 fps
FINAL_HEIGHT = 1080     # upscaled from 720p

STYLE_PREFIX = (
    "high-end 3D animated feature film still, stylized characters with expressive "
    "big eyes and appealing shapes, subsurface-scattering skin, soft global "
    "illumination, cinematic rim light, rich saturated colour grade, shallow depth "
    "of field, detailed textures, family-friendly animation studio quality, 8k render"
)
NEGATIVE_IMAGE = (
    "photorealistic photo, live action, 2D flat cartoon, anime, sketch, low quality, "
    "blurry, deformed hands, extra fingers, extra limbs, bad anatomy, watermark, text, "
    "logo, jpeg artifacts, duplicate characters"
)
NEGATIVE_VIDEO = (
    "static frame, frozen, flickering, jitter, morphing faces, identity change, "
    "deformed, extra limbs, bad hands, blurry, low quality, watermark, subtitles, "
    "text, overexposed, live action, photorealistic, worst quality, ugly"
)
