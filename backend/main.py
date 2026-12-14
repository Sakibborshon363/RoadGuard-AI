"""FastAPI application for RoadGuard-AI Smart Road Damage Reporting System."""

from __future__ import annotations

import json
import secrets
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageDraw
from sqlalchemy import func
from sqlalchemy.orm import Session, joinedload

from backend.config import ADMIN_KEY, FRONTEND_DIR, METRICS_PATH, MODEL_PATH, SEED_DEMO_DATA, UPLOAD_DIR
from backend.database import Base, SessionLocal, engine, get_db
from backend.models import DamageReport, ReportStatusHistory
from backend.predictor import RoadDamagePredictor
from backend.schemas import AnalyticsOut, PredictionOut, ReportOut, StatusUpdateIn

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
MAX_IMAGE_BYTES = 10 * 1024 * 1024  # 10 MB

predictor = RoadDamagePredictor(MODEL_PATH)


def _serialize_report(r: DamageReport) -> ReportOut:
    try:
        probs = json.loads(r.probabilities_json)
    except Exception:
        probs = {"Normal": 0.0, "Crack": 0.0, "Pothole": 0.0}
    return ReportOut(
        id=r.id,
        tracking_code=r.tracking_code,
        reporter_name=r.reporter_name,
        reporter_contact=r.reporter_contact,
        title=r.title,
        description=r.description,
        address=r.address,
        latitude=r.latitude,
        longitude=r.longitude,
        image_filename=r.image_filename,
        image_url=r.image_url,
        predicted_label=r.predicted_label,
        confidence=r.confidence,
        probabilities=probs,
        severity=r.severity,
        status=r.status,
        admin_notes=r.admin_notes,
        created_at=r.created_at,
        updated_at=r.updated_at,
        history=r.history,
    )


def _create_demo_thumbnail(path: Path, kind: str) -> None:
    """Create a lightweight illustrative road surface sample if demo seeding runs."""
    if path.exists():
        return
    img = Image.new("RGB", (320, 220), (82, 85, 90))
    draw = ImageDraw.Draw(img)
    if kind == "Pothole":
        draw.ellipse([85, 65, 235, 165], fill=(125, 122, 118))
        draw.ellipse([95, 75, 225, 155], fill=(28, 28, 32))
    elif kind == "Crack":
        draw.line([(45, 25), (120, 88), (155, 140), (255, 200)], fill=(22, 22, 24), width=5)
        draw.line([(120, 88), (195, 72), (260, 110)], fill=(24, 24, 26), width=3)
    else:
        draw.rectangle([148, 0, 172, 220], fill=(225, 215, 160))
    img.save(path, quality=90)


def _seed_initial_reports(db: Session) -> None:
    if db.query(func.count(DamageReport.id)).scalar() > 0:
        return

    samples = [
        {
            "tracking_code": "RD-2026-DEMO01",
            "reporter_name": "Arif Rahman",
            "title": "Deep pothole near Mirpur-10 intersection",
            "description": "Large waterlogged pothole causing traffic slowdown near metro pillar.",
            "address": "Mirpur-10 Circle, Dhaka",
            "latitude": 23.8069,
            "longitude": 90.3687,
            "label": "Pothole",
            "confidence": 0.94,
            "probs": {"Normal": 0.02, "Crack": 0.04, "Pothole": 0.94},
            "severity": "High",
            "status": "In Progress",
            "note": "Repair crew dispatched with hot-mix asphalt.",
        },
        {
            "tracking_code": "RD-2026-DEMO02",
            "reporter_name": "Nusrat Jahan",
            "title": "Longitudinal crack on Dhanmondi 27",
            "description": "Expanding surface fracture along the left lane beside the bus bay.",
            "address": "Road 27, Dhanmondi, Dhaka",
            "latitude": 23.7518,
            "longitude": 90.3765,
            "label": "Crack",
            "confidence": 0.89,
            "probs": {"Normal": 0.05, "Crack": 0.89, "Pothole": 0.06},
            "severity": "Medium",
            "status": "Scheduled",
            "note": "Bitumen crack-sealing scheduled for Thursday night.",
        },
        {
            "tracking_code": "RD-2026-DEMO03",
            "reporter_name": "Tanvir Ahmed",
            "title": "Routine check: Banani Kemal Ataturk Ave",
            "description": "Freshly resurfaced lane checked via citizen patrol.",
            "address": "Kemal Ataturk Avenue, Banani, Dhaka",
            "latitude": 23.7937,
            "longitude": 90.4066,
            "label": "Normal",
            "confidence": 0.96,
            "probs": {"Normal": 0.96, "Crack": 0.03, "Pothole": 0.01},
            "severity": "None",
            "status": "Resolved",
            "note": "Verified normal pavement condition; no repair needed.",
        },
    ]

    for idx, item in enumerate(samples, start=1):
        fname = f"demo_sample_{idx}.jpg"
        _create_demo_thumbnail(UPLOAD_DIR / fname, item["label"])
        report = DamageReport(
            tracking_code=item["tracking_code"],
            reporter_name=item["reporter_name"],
            reporter_contact="citizen@roadguard.local",
            title=item["title"],
            description=item["description"],
            address=item["address"],
            latitude=item["latitude"],
            longitude=item["longitude"],
            image_filename=fname,
            image_url=f"/uploads/{fname}",
            predicted_label=item["label"],
            confidence=item["confidence"],
            probabilities_json=json.dumps(item["probs"]),
            severity=item["severity"],
            status=item["status"],
            admin_notes=item["note"],
        )
        report.history.append(
            ReportStatusHistory(
                status="Submitted",
                note=f"Auto-classified by CNN+ANN as {item['label']} ({item['confidence']*100:.1f}% confidence).",
                updated_by="RoadGuard AI Engine",
            )
        )
        if item["status"] != "Submitted":
            report.history.append(
                ReportStatusHistory(
                    status=item["status"],
                    note=item["note"],
                    updated_by="Municipal Operations",
                )
            )
        db.add(report)
    db.commit()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    Base.metadata.create_all(bind=engine)
    if SEED_DEMO_DATA:
        with SessionLocal() as db:
            _seed_initial_reports(db)
    yield


app = FastAPI(
    title="RoadGuard-AI: Smart Road Damage Reporting System",
    description="Deep Learning (CNN + ANN) road surface classifier with geospatial complaint tracking.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health_check() -> Dict:
    return {
        "status": "ok",
        "model_loaded": predictor.is_ready,
        "model_path": str(MODEL_PATH.name),
    }


@app.get("/api/model-info")
def get_model_info() -> Dict:
    if METRICS_PATH.exists():
        try:
            return json.loads(METRICS_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {
        "architecture": "cnn_ann",
        "class_names": ["Normal", "Crack", "Pothole"],
        "model_loaded": predictor.is_ready,
    }


async def _read_validated_image(file: UploadFile) -> tuple[bytes, str]:
    ext = Path(file.filename or "upload.jpg").suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=400, detail="Unsupported image format. Upload JPG, PNG, WEBP, or BMP.")
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Uploaded image file is empty.")
    if len(raw) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="Image exceeds 10 MB limit.")
    return raw, ext


@app.post("/api/predict", response_model=PredictionOut)
async def predict_road_damage(image: UploadFile = File(...)) -> PredictionOut:
    raw, _ext = await _read_validated_image(image)
    try:
        result = predictor.predict_bytes(raw)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not process image: {exc}") from exc
    return PredictionOut(**result)


@app.post("/api/reports", response_model=ReportOut, status_code=201)
async def create_report(
    image: UploadFile = File(...),
    latitude: float = Form(...),
    longitude: float = Form(...),
    title: str = Form("Road Damage Report"),
    description: str = Form(""),
    address: str = Form(""),
    reporter_name: str = Form("Anonymous Citizen"),
    reporter_contact: str = Form(""),
    db: Session = Depends(get_db),
) -> ReportOut:
    if not (-90.0 <= latitude <= 90.0 and -180.0 <= longitude <= 180.0):
        raise HTTPException(status_code=400, detail="Invalid latitude or longitude coordinates.")

    raw, ext = await _read_validated_image(image)
    try:
        pred = predictor.predict_bytes(raw)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Image inference failed: {exc}") from exc

    year = datetime.now(timezone.utc).year
    token = secrets.token_hex(3).upper()
    tracking_code = f"RD-{year}-{token}"
    filename = f"{tracking_code.lower()}{ext}"
    (UPLOAD_DIR / filename).write_bytes(raw)

    clean_title = title.strip() or f"{pred['predicted_label']} reported"
    report = DamageReport(
        tracking_code=tracking_code,
        reporter_name=reporter_name.strip() or "Anonymous Citizen",
        reporter_contact=reporter_contact.strip(),
        title=clean_title,
        description=description.strip(),
        address=address.strip(),
        latitude=float(latitude),
        longitude=float(longitude),
        image_filename=filename,
        image_url=f"/uploads/{filename}",
        predicted_label=pred["predicted_label"],
        confidence=pred["confidence"],
        probabilities_json=json.dumps(pred["probabilities"]),
        severity=pred["severity"],
        status="Submitted",
        admin_notes=pred["recommendation"],
    )
    report.history.append(
        ReportStatusHistory(
            status="Submitted",
            note=(
                f"Classified by CNN+ANN model as {pred['predicted_label']} "
                f"({pred['confidence'] * 100:.1f}% confidence, Severity: {pred['severity']})."
            ),
            updated_by="RoadGuard AI Engine",
        )
    )
    db.add(report)
    db.commit()
    db.refresh(report)
    return _serialize_report(report)


@app.get("/api/reports", response_model=List[ReportOut])
def list_reports(
    label: Optional[str] = Query(default=None),
    status: Optional[str] = Query(default=None),
    severity: Optional[str] = Query(default=None),
    q: Optional[str] = Query(default=None),
    db: Session = Depends(get_db),
) -> List[ReportOut]:
    query = db.query(DamageReport).options(joinedload(DamageReport.history))
    if label and label != "All":
        query = query.filter(DamageReport.predicted_label == label)
    if status and status != "All":
        query = query.filter(DamageReport.status == status)
    if severity and severity != "All":
        query = query.filter(DamageReport.severity == severity)
    if q:
        pattern = f"%{q.strip()}%"
        query = query.filter(
            (DamageReport.title.ilike(pattern))
            | (DamageReport.address.ilike(pattern))
            | (DamageReport.tracking_code.ilike(pattern))
        )
    rows = query.order_by(DamageReport.created_at.desc()).all()
    return [_serialize_report(r) for r in rows]


@app.get("/api/reports/track/{tracking_code}", response_model=ReportOut)
def track_report(tracking_code: str, db: Session = Depends(get_db)) -> ReportOut:
    report = (
        db.query(DamageReport)
        .options(joinedload(DamageReport.history))
        .filter(func.upper(DamageReport.tracking_code) == tracking_code.strip().upper())
        .first()
    )
    if not report:
        raise HTTPException(status_code=404, detail=f"No report found with tracking code '{tracking_code}'.")
    return _serialize_report(report)


@app.get("/api/reports/{report_id}", response_model=ReportOut)
def get_report(report_id: int, db: Session = Depends(get_db)) -> ReportOut:
    report = (
        db.query(DamageReport)
        .options(joinedload(DamageReport.history))
        .filter(DamageReport.id == report_id)
        .first()
    )
    if not report:
        raise HTTPException(status_code=404, detail="Report not found.")
    return _serialize_report(report)


@app.patch("/api/reports/{report_id}/status", response_model=ReportOut)
def update_report_status(
    report_id: int,
    payload: StatusUpdateIn,
    x_admin_key: Optional[str] = Header(default=None),
    db: Session = Depends(get_db),
) -> ReportOut:
    if ADMIN_KEY and x_admin_key != ADMIN_KEY:
        raise HTTPException(status_code=403, detail="Invalid or missing X-Admin-Key.")

    report = (
        db.query(DamageReport)
        .options(joinedload(DamageReport.history))
        .filter(DamageReport.id == report_id)
        .first()
    )
    if not report:
        raise HTTPException(status_code=404, detail="Report not found.")

    report.status = payload.status
    if payload.note.strip():
        report.admin_notes = payload.note.strip()

    report.history.append(
        ReportStatusHistory(
            status=payload.status,
            note=payload.note.strip() or f"Status updated to {payload.status}.",
            updated_by=payload.updated_by.strip() or "Municipal Engineer",
        )
    )
    db.commit()
    db.refresh(report)
    return _serialize_report(report)


@app.delete("/api/reports/{report_id}")
def delete_report(
    report_id: int,
    x_admin_key: Optional[str] = Header(default=None),
    db: Session = Depends(get_db),
) -> Dict[str, str]:
    if ADMIN_KEY and x_admin_key != ADMIN_KEY:
        raise HTTPException(status_code=403, detail="Invalid or missing X-Admin-Key.")

    report = db.query(DamageReport).filter(DamageReport.id == report_id).first()
    if not report:
        raise HTTPException(status_code=404, detail="Report not found.")

    img_file = UPLOAD_DIR / report.image_filename
    db.delete(report)
    db.commit()
    if img_file.exists() and not report.image_filename.startswith("demo_sample_"):
        img_file.unlink(missing_ok=True)
    return {"deleted": str(report_id)}


@app.get("/api/analytics", response_model=AnalyticsOut)
def get_analytics(db: Session = Depends(get_db)) -> AnalyticsOut:
    reports = db.query(DamageReport).all()
    by_label = {"Pothole": 0, "Crack": 0, "Normal": 0}
    by_status: Dict[str, int] = {}
    by_severity = {"High": 0, "Medium": 0, "Low": 0, "None": 0}
    conf_sum = 0.0

    for r in reports:
        by_label[r.predicted_label] = by_label.get(r.predicted_label, 0) + 1
        by_status[r.status] = by_status.get(r.status, 0) + 1
        by_severity[r.severity] = by_severity.get(r.severity, 0) + 1
        conf_sum += float(r.confidence)

    total = len(reports)
    return AnalyticsOut(
        total_reports=total,
        by_label=by_label,
        by_status=by_status,
        by_severity=by_severity,
        avg_confidence=round(conf_sum / total, 4) if total else 0.0,
    )


app.mount("/uploads", StaticFiles(directory=str(UPLOAD_DIR)), name="uploads")
if FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")
