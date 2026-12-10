# AnimGen: 3D animated film generator (Modal.com)

Aap ek instruction dete ho (Hindi, English ya Hinglish). AnimGen usse 2-5 minute
ki 3D animated film banata hai: characters, dialogue, lip-sync, voices aur subtitles ke saath.

## Pipeline

| Stage | Model | GPU |
|---|---|---|
| 1. Director: story, characters, shot list | Claude Opus 5.5 (structured JSON) | none |
| 2. Character sheets + location plates | Qwen-Image (20B) | H200 |
| 3. Shot keyframes, characters consistent rehte hain | Qwen-Image-Edit-2509 (multi-reference) | H200 |
| 4. Voices: Hindi + English | ai4bharat Indic Parler-TTS | L40S |
| 5a. Talking shots with lip-sync | Wan 2.2 S2V-14B | H200 |
| 5b. Baaki shots ka animation | Wan 2.2 I2V-A14B (720p) | H200, up to 12 parallel |
| 6. Edit: 24 fps interpolation, 1080p, music ducking, loudness, SRT | ffmpeg | CPU |

Har stage ka output Modal volume `animgen-outputs/<job>/` mein save hota hai. Same `--job`
dobara chalane se kaam wahin se resume hota hai.

## One-time setup

```bash
pip install -r requirements.txt
modal token new                       # Modal account login
modal secret create anthropic ANTHROPIC_API_KEY=sk-ant-...
modal secret create huggingface HF_TOKEN=hf_...
```

Hugging Face par https://huggingface.co/ai4bharat/indic-parler-tts ke terms accept karo (ye model gated hai).

## Usage

```bash
# Chhota test (~30 s)
modal run -m animgen.main --prompt "Ek chhota robot jo pehli baar baarish dekhta hai" --minutes 0.5

# Full film; --detach se laptop band ho jaaye tab bhi film banti rahegi
modal run --detach -m animgen.main --minutes 3 --language hindi \
  --prompt "Gaon ki ek bahadur ladki Meera aur uska bolne wala tota Mithu ..."

# Pehle storyboard check/edit karo, phir render karo
modal run -m animgen.main --prompt "..." --minutes 3 --storyboard-only
modal run -m animgen.main --job <job> --board-file renders/<job>.board.json

# Options
#   --language hindi|english|hinglish   --music bgm.mp3   --subtitles   --no-lipsync
```

Final film `renders/<job>.mp4` mein aati hai. Subtitles volume mein `subtitles.srt` par save hote hain.

## Quality aur cost tuning

Saare knobs `animgen/config.py` mein hain: GPU type (`H200` / `B200`), parallel GPUs,
diffusion steps, resolution, style prompt. Wan 2.2 A14B ka ek 5 s 720p clip H200 par
lagbhag 10-20 minute leta hai (40 steps). 3 minute ki film mein ~35-45 shots hote hain,
yaani GPU par kaafi ghante lagte hain. Isliye shots parallel chalte hain.
