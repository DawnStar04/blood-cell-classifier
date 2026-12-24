"""Prediction API.   uvicorn api.main:app --reload   then open /docs"""
import io
import os
from contextlib import asynccontextmanager

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image

from bloodcells.preprocessing import CLASS_NAMES, preprocess, softmax

MAX_BYTES = 5 * 1024 * 1024
state = {}


@asynccontextmanager
async def lifespan(_app):
    # Load once at startup, not on every request.
    path = os.getenv("MODEL_PATH", "artifacts/model_int8.onnx")
    state["session"] = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    yield
    state.clear()


app = FastAPI(title="Blood Cell Classifier", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(file: UploadFile = File(...)):
    raw = file.file.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise HTTPException(413, "Image is larger than 5 MB.")
    size = state["session"].get_inputs()[0].shape[2]
    try:
        image = Image.open(io.BytesIO(raw)).convert("RGB").resize((size, size), Image.Resampling.BILINEAR)
    except (OSError, ValueError, Image.DecompressionBombError):
        raise HTTPException(400, "File is not a readable image.")
    logits = state["session"].run(None, {"image": preprocess(np.asarray(image)[None])})[0]
    probs = softmax(logits)[0]
    best = int(probs.argmax())
    return {
        "label": CLASS_NAMES[best],
        "confidence": round(float(probs[best]), 4),
        "probabilities": {n: round(float(v), 4) for n, v in zip(CLASS_NAMES, probs)},
    }
