"""FastAPI server: serves the website and the analysis API."""
import base64, os, tempfile, threading, time, uuid, json
from functools import lru_cache
from pathlib import Path
import numpy as np
import cv2
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from ml.common import ROOT, MODELS, REPORTS
from ml.infer import Classifier
from ml.video import Detector, analyse_image, process_video

app = FastAPI(title="EmoCraft")
OUT = Path(tempfile.gettempdir()) / "emocraft"
OUT.mkdir(exist_ok=True)
LOCK = threading.Lock()  # OpenCV detector is not thread safe
PREFERRED = ["efficientnet.onnx", "efficientnet_int8.onnx", "efficientnet.keras", "hsemotion.onnx", "baseline.keras"]

def model_path():
    chosen = os.getenv("EMOCRAFT_MODEL")
    names = [chosen] if chosen else PREFERRED
    return next((MODELS / n for n in names if (MODELS / n).exists()), None)

@lru_cache(maxsize=1)
def engine():
    path = model_path()
    if path is None:
        raise HTTPException(503, "No model yet. Run: python -m ml.setup_assets")
    try:
        return Detector(), Classifier(path)
    except FileNotFoundError as e:
        raise HTTPException(503, str(e))

async def read(file, limit_mb):
    data = await file.read(limit_mb * 1_000_000 + 1)
    if len(data) > limit_mb * 1_000_000:
        raise HTTPException(413, f"File is larger than {limit_mb} MB.")
    return data

def cleanup():
    for f in OUT.glob("*.webm"):
        if time.time() - f.stat().st_mtime > 3600:
            f.unlink(missing_ok=True)

@app.get("/api/health")
def health():
    p = model_path()
    ready = bool(p) and (MODELS / "yunet.onnx").exists()
    return {"ready": ready, "model": p.name if p else None}

@app.get("/api/results")
def results():
    return {f.stem: json.loads(f.read_text()) for f in sorted(REPORTS.glob("comparison_*.json"))}

@app.post("/api/image")
async def image(file: UploadFile = File(...), threshold: float = Form(0.45)):
    img = cv2.imdecode(np.frombuffer(await read(file, 10), np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(400, "That file is not a readable image.")
    det, clf = engine()
    start = time.perf_counter()
    with LOCK:
        faces = analyse_image(img, det, clf, threshold)
    ms = (time.perf_counter() - start) * 1000
    png = cv2.imencode(".png", img)[1].tobytes()
    return {"faces": faces, "ms": ms, "image": "data:image/png;base64," + base64.b64encode(png).decode()}

@app.post("/api/video")
async def video(file: UploadFile = File(...), threshold: float = Form(0.45)):
    data = await read(file, 100)
    det, clf = engine()
    cleanup()
    job = uuid.uuid4().hex
    with tempfile.NamedTemporaryFile(suffix=Path(file.filename or "v.mp4").suffix, delete=False) as t:
        t.write(data)
    try:
        from starlette.concurrency import run_in_threadpool
        def work():
            with LOCK:
                return process_video(t.name, OUT / f"{job}.webm", det, clf, threshold)
        result = await run_in_threadpool(work)
    except ValueError as e:
        raise HTTPException(400, str(e))
    finally:
        os.unlink(t.name)
    return {**result, "video": f"/api/download/{job}"}

@app.get("/api/download/{job}")
def download(job: str):
    path = OUT / f"{job}.webm"
    if not job.isalnum() or not path.exists():
        raise HTTPException(404, "File expired or not found.")
    return FileResponse(path, media_type="video/webm", filename="emocraft.webm")

app.mount("/", StaticFiles(directory=ROOT / "web", html=True), name="web")
