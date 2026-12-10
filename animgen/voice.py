"""Stage 3 - Voice cast with Indic Parler-TTS (Hindi, English, Hinglish).

Every character gets a fixed named speaker plus their voice description, and a
fixed seed, so the same character keeps the same voice across the film.
"""

from __future__ import annotations

import modal

from . import config
from .common import OUTPUTS_DIR, VOLUMES, app, hf_secret, models_vol, outputs_vol, tts_image

# Named speakers that Indic Parler-TTS was trained on (consistent timbre).
SPEAKERS = {
    ("hindi", "male"): ["Rohit", "Aman", "Karan"],
    ("hindi", "female"): ["Divya", "Rani", "Sunita"],
    ("english", "male"): ["Thoma", "Dinesh"],
    ("english", "female"): ["Mary", "Swapna"],
}


def pick_speaker(language: str, gender: str, index: int) -> str:
    lang = "english" if language == "english" else "hindi"
    g = "female" if gender == "female" else "male"
    pool = SPEAKERS[(lang, g)]
    return pool[index % len(pool)]


@app.cls(
    image=tts_image,
    gpu=config.GPU_TTS,
    volumes=VOLUMES,
    secrets=[hf_secret],
    timeout=3600,
    scaledown_window=300,
)
class VoiceCast:
    @modal.enter()
    def load(self):
        import torch
        from parler_tts import ParlerTTSForConditionalGeneration
        from transformers import AutoTokenizer

        self.torch = torch
        self.model = ParlerTTSForConditionalGeneration.from_pretrained(config.TTS_MODEL).to("cuda")
        self.tok = AutoTokenizer.from_pretrained(config.TTS_MODEL)
        self.desc_tok = AutoTokenizer.from_pretrained(self.model.config.text_encoder._name_or_path)
        self.sr = self.model.config.sampling_rate
        models_vol.commit()

    @modal.method()
    def speak_all(self, job: str, lines: list[dict]) -> dict[str, dict]:
        """lines: [{shot_id, text, speaker, voice, emotion, seed}] -> {shot_id: {path, seconds}}"""
        import os

        import numpy as np
        import soundfile as sf

        out: dict[str, dict] = {}
        for ln in lines:
            desc = (
                f"{ln['speaker']} speaks {ln['emotion'] or 'naturally'}, expressively. "
                f"{ln['voice']} The recording is very clear and close-sounding with no "
                f"background noise, studio quality."
            )
            self.torch.manual_seed(ln["seed"])
            d = self.desc_tok(desc, return_tensors="pt").to("cuda")
            p = self.tok(ln["text"], return_tensors="pt").to("cuda")
            with self.torch.inference_mode():
                audio = self.model.generate(
                    input_ids=d.input_ids,
                    attention_mask=d.attention_mask,
                    prompt_input_ids=p.input_ids,
                    prompt_attention_mask=p.attention_mask,
                )
            wav = audio.cpu().float().numpy().squeeze()
            wav = _trim_silence(wav, self.sr)
            peak = float(np.abs(wav).max()) or 1.0
            wav = (wav / peak * 0.89).astype("float32")
            path = f"{OUTPUTS_DIR}/{job}/audio/{ln['shot_id']}.wav"
            os.makedirs(os.path.dirname(path), exist_ok=True)
            sf.write(path, wav, self.sr)
            out[ln["shot_id"]] = {"path": path, "seconds": len(wav) / self.sr}
        outputs_vol.commit()
        return out


def _trim_silence(wav, sr, thresh=0.01, pad=0.08):
    import numpy as np

    idx = np.where(np.abs(wav) > thresh * (np.abs(wav).max() or 1))[0]
    if len(idx) == 0:
        return wav
    a = max(0, idx[0] - int(pad * sr))
    b = min(len(wav), idx[-1] + int(pad * sr))
    return wav[a:b]
