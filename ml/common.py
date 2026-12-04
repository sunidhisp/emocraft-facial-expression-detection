"""Shared labels, paths and preprocessing."""
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA, MODELS, REPORTS = ROOT / "data", ROOT / "models", ROOT / "reports"
LABELS = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]
SIZES = {"baseline": 48, "efficientnet": 224}

def preprocess(face_bgr, kind):
    """BGR face crop -> model input (no batch axis). Training and serving both use this."""
    gray = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2GRAY)
    g = cv2.resize(gray, (SIZES[kind],) * 2).astype("float32")
    if kind == "baseline":
        return g[..., None] / 255.0
    return np.repeat(g[..., None], 3, axis=2)  # Keras EfficientNet expects 0-255
