"""HTTP API around the object detector. The frontend sends its images here.

    uvicorn app.backend:app --port 8000        # run in the project root, docs at /docs

    GET  /health       {"status": "ok", "model": "1.0-provisional"}
    POST /predict      image as form field "file", optional ?conf=0.4
    GET  /monitoring   key figures of all /predict requests, optional ?recent=50 for the last ones

Answer of /predict:

    {"model": "1.0-provisional", "image": {"width": 320, "height": 320}, "inference_ms": 21.4,
     "detections": [{"class_id": 0, "class_name": "Car", "confidence": 0.91,
                     "box": {"x1": 12.0, "y1": 40.5, "x2": 88.1, "y2": 97.3}}],
     "api_ms": 25.8}

Boxes are in pixels of the uploaded image. inference_ms is the model alone, api_ms includes reading
and decoding the upload. The model comes from models/adas-detector.json, set ADAS_MODEL_WEIGHTS to
use another checkpoint.
"""
from contextlib import asynccontextmanager
from time import perf_counter
from typing import Annotated

from fastapi import FastAPI, HTTPException, Query, Request, UploadFile
from PIL import Image

from app import monitoring
from src.detector.infer import ObjectDetector

MAX_UPLOAD_BYTES = 20 * 1024 * 1024


@asynccontextmanager
async def lifespan(app):
    """Load the model once. If the weights are missing, the server does not start."""
    detector = ObjectDetector()
    # The first prediction takes a few seconds, so run it before the first user does.
    detector.predict(Image.new("RGB", (640, 640)))
    app.state.detector = detector
    yield


app = FastAPI(title="MirrorCam Object Detection", lifespan=lifespan)


def read_upload(file):
    """Content of the uploaded file. The limit keeps a huge upload from filling the memory."""
    data = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, f"File is larger than {MAX_UPLOAD_BYTES // 1024 ** 2} MB")
    return data


@app.get("/health")
def health(request: Request):
    """Shows that the service is up and which model it uses."""
    return {"status": "ok", "model": request.app.state.detector.version}


# Not async on purpose: FastAPI then uses a worker thread and other requests don't have to wait.
@app.post("/predict")
def predict(request: Request, file: UploadFile, conf: Annotated[float | None, Query(ge=0, le=1)] = None):
    """Detect objects in the uploaded image."""
    start = perf_counter()
    detector = request.app.state.detector
    result, status = None, 500
    try:
        result = detector.predict(read_upload(file), conf=conf)
        status = 200
    except ValueError as error:
        status = 400
        raise HTTPException(status, str(error)) from error
    except HTTPException as error:
        status = error.status_code
        raise
    finally:
        # In finally, so that failed requests are counted too.
        api_ms = round((perf_counter() - start) * 1000, 2)
        monitoring.record(detector.version, status, api_ms, result)
    return {**result, "api_ms": api_ms}


@app.get("/monitoring")
def get_monitoring(recent: Annotated[int, Query(ge=0, le=500)] = 0):
    """Key figures over all recorded requests."""
    return monitoring.summary(recent)
