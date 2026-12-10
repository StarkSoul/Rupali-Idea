"""AnimGen web studio, served from Modal.

Deploy:   python -m modal deploy -m animgen.web
Password: modal secret create animgen-web APP_PASSWORD=<choose-a-password>

Browser login: any username, password = APP_PASSWORD.
"""

from __future__ import annotations

import json
import os
import re
import secrets as pysecrets
import time
from pathlib import Path

import modal

from .common import OUTPUTS_DIR, VOLUMES, app, outputs_vol
from .director import validate
from .main import produce, storyboard_job

web_image = (
    modal.Image.debian_slim(python_version="3.11")
    .uv_pip_install("fastapi[standard]>=0.115", "anthropic>=2.20", "pydantic>=2", "soundfile")
    .add_local_file(Path(__file__).parent / "studio.html", "/assets/studio.html")
)

JOB_RE = re.compile(r"^[a-zA-Z0-9_-]{1,80}$")


@app.function(
    image=web_image,
    volumes=VOLUMES,
    secrets=[modal.Secret.from_name("animgen-web")],
    timeout=600,
    scaledown_window=600,
)
@modal.concurrent(max_inputs=50)
@modal.asgi_app(label="animgen-studio")
def studio():
    from fastapi import Body, Depends, FastAPI, HTTPException
    from fastapi.responses import FileResponse, HTMLResponse
    from fastapi.security import HTTPBasic, HTTPBasicCredentials

    security = HTTPBasic()
    password = os.environ["APP_PASSWORD"]

    def auth(cred: HTTPBasicCredentials = Depends(security)):
        if not pysecrets.compare_digest(cred.password.encode(), password.encode()):
            raise HTTPException(401, "Wrong password", headers={"WWW-Authenticate": "Basic"})

    api = FastAPI(dependencies=[Depends(auth)], docs_url=None, redoc_url=None)

    def job_dir(job: str) -> str:
        if not JOB_RE.match(job):
            raise HTTPException(400, "bad job id")
        return f"{OUTPUTS_DIR}/{job}"

    def read_json(path: str, default=None):
        try:
            with open(path, encoding="utf-8") as f:
                return json.load(f)
        except (OSError, ValueError):
            return default

    def count(d: str, ext: str) -> int:
        try:
            return sum(1 for f in os.listdir(d) if f.endswith(ext))
        except OSError:
            return 0

    @api.get("/", response_class=HTMLResponse)
    def index():
        return Path("/assets/studio.html").read_text(encoding="utf-8")

    @api.get("/api/jobs")
    def jobs():
        outputs_vol.reload()
        out = []
        try:
            names = sorted(os.listdir(OUTPUTS_DIR), reverse=True)
        except OSError:
            names = []
        for name in names[:100]:
            base = f"{OUTPUTS_DIR}/{name}"
            if not os.path.isdir(base):
                continue
            st = read_json(f"{base}/status.json", {})
            board = read_json(f"{base}/board.json", {})
            out.append({
                "job": name,
                "title": board.get("title", ""),
                "state": st.get("state", "done" if os.path.exists(f"{base}/final.mp4") else "unknown"),
            })
        return out

    @api.post("/api/storyboard")
    def new_storyboard(prompt: str = Body(...), minutes: float = Body(1.0), language: str = Body("hindi")):
        if not prompt.strip():
            raise HTTPException(400, "prompt is empty")
        minutes = min(max(minutes, 0.25), 6.0)
        if language not in ("hindi", "english", "hinglish"):
            language = "hindi"
        job = time.strftime("film-%Y%m%d-%H%M%S")
        os.makedirs(job_dir(job), exist_ok=True)
        with open(f"{job_dir(job)}/status.json", "w", encoding="utf-8") as f:
            json.dump({"state": "writing", "log": ["Queued: writing storyboard"]}, f)
        outputs_vol.commit()
        storyboard_job.spawn(job, prompt, minutes, language)
        return {"job": job}

    @api.get("/api/jobs/{job}")
    def job_status(job: str):
        outputs_vol.reload()
        base = job_dir(job)
        if not os.path.isdir(base):
            raise HTTPException(404, "no such job")
        board = read_json(f"{base}/board.json")
        return {
            "job": job,
            "status": read_json(f"{base}/status.json", {"state": "unknown", "log": []}),
            "request": read_json(f"{base}/request.json", {}),
            "board": board,
            "progress": {
                "shots": len(board["shots"]) if board else 0,
                "characters": count(f"{base}/characters", ".png"),
                "keyframes": count(f"{base}/keyframes", ".png"),
                "audio": count(f"{base}/audio", ".wav"),
                "clips": count(f"{base}/clips", ".mp4"),
            },
            "final": os.path.exists(f"{base}/final.mp4"),
            "subtitled": os.path.exists(f"{base}/final_subtitled.mp4"),
        }

    @api.put("/api/jobs/{job}/board")
    def save_board(job: str, board: dict = Body(...)):
        base = job_dir(job)
        try:
            board = validate(board)
        except (KeyError, TypeError, ValueError) as e:
            raise HTTPException(400, f"invalid storyboard: {e}")
        with open(f"{base}/board.json", "w", encoding="utf-8") as f:
            json.dump(board, f, ensure_ascii=False, indent=2)
        outputs_vol.commit()
        return {"ok": True, "board": board}

    @api.post("/api/jobs/{job}/render")
    def render(job: str, lipsync: bool = Body(True), subtitles: bool = Body(False), redo: bool = Body(False)):
        base = job_dir(job)
        outputs_vol.reload()
        board = read_json(f"{base}/board.json")
        if not board:
            raise HTTPException(400, "storyboard not ready")
        if redo:  # storyboard was edited: drop old renders so they are made again
            import shutil
            for sub in ("keyframes", "clips", "audio", "final_shots"):
                shutil.rmtree(f"{base}/{sub}", ignore_errors=True)
            for f in ("final.mp4", "final_subtitled.mp4", "cut.mp4"):
                try:
                    os.remove(f"{base}/{f}")
                except OSError:
                    pass
        st = read_json(f"{base}/status.json", {"log": []})
        st["state"] = "rendering"
        st["log"] = st.get("log", []) + ["Queued: render"]
        with open(f"{base}/status.json", "w", encoding="utf-8") as f:
            json.dump(st, f, ensure_ascii=False)
        outputs_vol.commit()
        produce.spawn(job, board, lipsync, None, subtitles)
        return {"ok": True}

    @api.get("/api/jobs/{job}/file/{path:path}")
    def file(job: str, path: str):
        base = os.path.realpath(job_dir(job))
        full = os.path.realpath(os.path.join(base, path))
        if not full.startswith(base + os.sep) or not os.path.isfile(full):
            outputs_vol.reload()
            if not full.startswith(base + os.sep) or not os.path.isfile(full):
                raise HTTPException(404, "not found")
        return FileResponse(full, headers={"Cache-Control": "no-cache"})

    return api
