"""Application configuration for RoadGuard-AI."""

from __future__ import annotations

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
BACKEND_DIR = BASE_DIR / "backend"
FRONTEND_DIR = BASE_DIR / "frontend"
ARTIFACTS_DIR = BASE_DIR / "ml" / "artifacts"

DATA_DIR = Path(os.getenv("DATA_DIR", str(BACKEND_DIR)))
UPLOAD_DIR = Path(os.getenv("UPLOAD_DIR", str(DATA_DIR / "uploads")))
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

DEFAULT_SQLITE_PATH = DATA_DIR / "roadguard.db"
RAW_DATABASE_URL = os.getenv("DATABASE_URL", f"sqlite:///{DEFAULT_SQLITE_PATH.as_posix()}")

# Normalize Render/Heroku postgres:// URLs for SQLAlchemy 2 + psycopg3
if RAW_DATABASE_URL.startswith("postgres://"):
    DATABASE_URL = RAW_DATABASE_URL.replace("postgres://", "postgresql+psycopg://", 1)
elif RAW_DATABASE_URL.startswith("postgresql://") and "+psycopg" not in RAW_DATABASE_URL:
    DATABASE_URL = RAW_DATABASE_URL.replace("postgresql://", "postgresql+psycopg://", 1)
else:
    DATABASE_URL = RAW_DATABASE_URL

MODEL_PATH = Path(os.getenv("MODEL_PATH", str(ARTIFACTS_DIR / "road_damage_cnn_ann.onnx")))
METRICS_PATH = Path(os.getenv("METRICS_PATH", str(ARTIFACTS_DIR / "model_metrics.json")))
ADMIN_KEY = os.getenv("ADMIN_KEY", "").strip()
SEED_DEMO_DATA = os.getenv("SEED_DEMO_DATA", "true").lower() in {"1", "true", "yes"}
