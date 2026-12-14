"""Pydantic schemas for RoadGuard-AI REST API."""

from __future__ import annotations

from datetime import datetime
from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, Field

VALID_STATUSES = ("Submitted", "Under Review", "Scheduled", "In Progress", "Resolved", "Rejected")


class PredictionOut(BaseModel):
    predicted_label: str
    confidence: float
    probabilities: Dict[str, float]
    severity: str
    recommendation: str
    inference_ms: float


class StatusHistoryOut(BaseModel):
    id: int
    status: str
    note: str
    updated_by: str
    created_at: datetime

    model_config = {"from_attributes": True}


class ReportOut(BaseModel):
    id: int
    tracking_code: str
    reporter_name: str
    reporter_contact: str
    title: str
    description: str
    address: str
    latitude: float
    longitude: float
    image_filename: str
    image_url: str
    predicted_label: str
    confidence: float
    probabilities: Dict[str, float]
    severity: str
    status: str
    admin_notes: str
    created_at: datetime
    updated_at: datetime
    history: List[StatusHistoryOut] = []


class StatusUpdateIn(BaseModel):
    status: Literal["Submitted", "Under Review", "Scheduled", "In Progress", "Resolved", "Rejected"]
    note: str = Field(default="", max_length=500)
    updated_by: str = Field(default="Municipal Engineer", max_length=80)


class AnalyticsOut(BaseModel):
    total_reports: int
    by_label: Dict[str, int]
    by_status: Dict[str, int]
    by_severity: Dict[str, int]
    avg_confidence: float
