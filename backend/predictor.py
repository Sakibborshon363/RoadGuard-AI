"""ONNX Runtime Neural Network Inference Engine for RoadGuard-AI."""

from __future__ import annotations

import io
import time
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import onnxruntime as ort
from PIL import Image

CLASS_NAMES = ["Normal", "Crack", "Pothole"]
IMAGE_SIZE = 128
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=-1, keepdims=True)


def compute_severity(label: str, confidence: float) -> tuple[str, str]:
    if label == "Pothole":
        if confidence >= 0.72:
            return "High", "Urgent asphalt patching required; high risk of tire/suspension damage."
        return "Medium", "Moderate pothole detected; schedule field inspection and cold-mix fill."
    if label == "Crack":
        if confidence >= 0.75:
            return "Medium", "Surface cracking detected; schedule crack sealing before water intrusion."
        return "Low", "Minor surface crack detected; monitor during routine corridor patrol."
    return "None", "Road surface appears normal with no critical structural distress."


class RoadDamagePredictor:
    """Lightweight ONNX neural network inference wrapper."""

    def __init__(self, model_path: Path) -> None:
        self.model_path = Path(model_path)
        self._session: Optional[ort.InferenceSession] = None
        if self.model_path.exists():
            self._load_session()

    def _load_session(self) -> None:
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        self._session = ort.InferenceSession(
            str(self.model_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self._input_name = self._session.get_inputs()[0].name

    @property
    def is_ready(self) -> bool:
        return self._session is not None

    def _preprocess(self, img: Image.Image) -> np.ndarray:
        rgb = img.convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)
        arr = np.asarray(rgb, dtype=np.float32) / 255.0
        nchw = np.transpose(arr, (2, 0, 1))[np.newaxis, ...]  # (1, 3, H, W)
        normalized = (nchw - IMAGENET_MEAN) / IMAGENET_STD
        return normalized.astype(np.float32)

    def predict_pil(self, img: Image.Image) -> Dict:
        if self._session is None:
            if not self.model_path.exists():
                raise RuntimeError(f"ONNX model not found at {self.model_path}. Run training first.")
            self._load_session()

        t0 = time.perf_counter()
        tensor = self._preprocess(img)
        logits = self._session.run(None, {self._input_name: tensor})[0][0]
        probs = _softmax(logits)
        best_idx = int(np.argmax(probs))
        label = CLASS_NAMES[best_idx]
        confidence = float(probs[best_idx])
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        severity, recommendation = compute_severity(label, confidence)

        return {
            "predicted_label": label,
            "confidence": round(confidence, 4),
            "probabilities": {name: round(float(probs[i]), 4) for i, name in enumerate(CLASS_NAMES)},
            "severity": severity,
            "recommendation": recommendation,
            "inference_ms": round(elapsed_ms, 2),
        }

    def predict_bytes(self, raw_bytes: bytes) -> Dict:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            return self.predict_pil(img)

    def predict_file(self, path: Path) -> Dict:
        with Image.open(path) as img:
            return self.predict_pil(img)
