"""End-to-end automated tests for RoadGuard-AI model inference, API, and database."""

from __future__ import annotations

import io
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from backend.main import app


def _make_sample_image(kind: str = "Pothole") -> bytes:
    img = Image.new("RGB", (160, 160), (88, 90, 92))
    draw = ImageDraw.Draw(img)
    if kind == "Pothole":
        draw.ellipse([36, 36, 124, 124], fill=(22, 22, 26))
    elif kind == "Crack":
        draw.line([(20, 15), (75, 80), (135, 145)], fill=(18, 18, 20), width=4)
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_health_and_model_loaded(client: TestClient) -> None:
    res = client.get("/api/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True


def test_predict_endpoint_returns_valid_classes(client: TestClient) -> None:
    img_bytes = _make_sample_image("Pothole")
    res = client.post("/api/predict", files={"image": ("test_road.jpg", img_bytes, "image/jpeg")})
    assert res.status_code == 200
    data = res.json()
    assert data["predicted_label"] in {"Normal", "Crack", "Pothole"}
    assert 0.0 <= data["confidence"] <= 1.0
    assert set(data["probabilities"].keys()) == {"Normal", "Crack", "Pothole"}
    assert abs(sum(data["probabilities"].values()) - 1.0) < 0.02


def test_report_submission_tracking_and_status_update(client: TestClient) -> None:
    img_bytes = _make_sample_image("Crack")
    create_res = client.post(
        "/api/reports",
        data={
            "latitude": "23.7805",
            "longitude": "90.4071",
            "title": "Automated Test Crack Report",
            "address": "Gulshan Test Avenue",
            "description": "Longitudinal crack test case",
            "reporter_name": "Pytest Runner",
        },
        files={"image": ("crack.jpg", img_bytes, "image/jpeg")},
    )
    assert create_res.status_code == 201
    created = create_res.json()
    code = created["tracking_code"]
    report_id = created["id"]
    assert code.startswith("RD-")
    assert created["status"] == "Submitted"
    assert Path("backend/uploads", created["image_filename"]).exists()

    # Track by tracking code
    track_res = client.get(f"/api/reports/track/{code}")
    assert track_res.status_code == 200
    assert len(track_res.json()["history"]) >= 1

    # Update status
    patch_res = client.patch(
        f"/api/reports/{report_id}/status",
        json={"status": "In Progress", "note": "Crew assigned via automated test", "updated_by": "QA Engineer"},
    )
    assert patch_res.status_code == 200
    updated = patch_res.json()
    assert updated["status"] == "In Progress"
    assert len(updated["history"]) >= 2

    # Analytics reflects report
    stats_res = client.get("/api/analytics")
    assert stats_res.status_code == 200
    assert stats_res.json()["total_reports"] >= 1

    # Clean up test report
    del_res = client.delete(f"/api/reports/{report_id}")
    assert del_res.status_code == 200
