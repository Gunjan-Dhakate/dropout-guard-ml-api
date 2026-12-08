"""FastAPI service for DropoutGuard academic-risk scoring and intervention logging."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Literal

import joblib
import pandas as pd
from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from db import PredictionLog, SessionLocal, init_db
from features import CATEGORICAL_FEATURES, NUMERIC_FEATURES, engineer_features

MODEL_PATH = ROOT / "artifacts" / "dropout_guard_model.joblib"

app = FastAPI(
    title="DropoutGuard — Academic Risk Prediction API",
    version="1.0.0",
    description="Early-intervention ML API predicting student dropout risk with SQLAlchemy persistence.",
)


class StudentFeatures(BaseModel):
    student_id: str = Field(..., examples=["STU-20269999"])
    department: Literal["ENTC", "CS", "IT", "Mechanical", "Civil"] = "ENTC"
    semester: int = Field(..., ge=1, le=8)
    attendance_pct: float = Field(..., ge=0, le=100)
    lms_weekly_clicks: float = Field(..., ge=0)
    lms_forum_posts: int = Field(..., ge=0)
    assignments_submitted: int = Field(..., ge=0, le=10)
    late_submissions: int = Field(..., ge=0, le=10)
    quiz_avg_pct: float = Field(..., ge=0, le=100)
    midterm_pct: float = Field(..., ge=0, le=100)
    prior_cgpa: float = Field(..., ge=0, le=10)
    backlogs_count: int = Field(..., ge=0)
    study_hours_weekly: float = Field(..., ge=0)
    commute_minutes: float = Field(..., ge=0)
    scholarship_status: int = Field(..., ge=0, le=1)


class PredictionResponse(BaseModel):
    student_id: str
    risk_probability: float
    at_risk_predicted: bool
    risk_tier: Literal["Low", "Moderate", "High"]
    recommended_action: str
    key_risk_drivers: list[str]


def get_db():
    init_db()
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def _load_bundle() -> dict:
    if not MODEL_PATH.exists():
        raise HTTPException(status_code=503, detail="Model artifact not found. Run src/train_pipeline.py first.")
    return joblib.load(MODEL_PATH)


def _explain_student(student: StudentFeatures) -> list[str]:
    drivers = []
    if student.attendance_pct < 75:
        drivers.append(f"Low attendance ({student.attendance_pct:.1f}% < 75%)")
    if student.backlogs_count > 0:
        drivers.append(f"Active academic backlogs ({student.backlogs_count})")
    if student.midterm_pct < 50:
        drivers.append(f"Low midterm score ({student.midterm_pct:.1f}%)")
    if student.assignments_submitted < 6:
        drivers.append(f"Low assignment completion ({student.assignments_submitted}/10)")
    if student.late_submissions >= 3:
        drivers.append(f"Frequent late submissions ({student.late_submissions})")
    if student.lms_weekly_clicks < 20:
        drivers.append(f"Low LMS engagement ({student.lms_weekly_clicks:.1f} clicks/wk)")
    return drivers[:4] or ["Balanced academic & engagement indicators"]


@app.get("/health")
def health():
    return {"status": "ok", "model_ready": MODEL_PATH.exists()}


@app.get("/model-metrics")
def model_metrics():
    bundle = _load_bundle()
    return bundle["metadata"]


@app.post("/predict", response_model=PredictionResponse)
def predict_risk(payload: StudentFeatures, db: Session = Depends(get_db)):
    bundle = _load_bundle()
    model = bundle["model"]

    row_df = pd.DataFrame([payload.model_dump()])
    engineered = engineer_features(row_df)[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    prob = float(model.predict_proba(engineered)[0, 1])

    if prob >= 0.65:
        tier = "High"
        action = "Schedule immediate faculty mentor check-in and remedial lab plan."
    elif prob >= 0.38:
        tier = "Moderate"
        action = "Send automated LMS study nudge and monitor next 2 quizzes."
    else:
        tier = "Low"
        action = "Continue standard academic progress tracking."

    drivers = _explain_student(payload)

    record = PredictionLog(
        student_id=payload.student_id,
        department=payload.department,
        attendance_pct=payload.attendance_pct,
        midterm_pct=payload.midterm_pct,
        backlogs_count=payload.backlogs_count,
        risk_probability=round(prob, 4),
        risk_tier=tier,
        top_drivers_json=json.dumps(drivers),
    )
    db.add(record)
    db.commit()

    return PredictionResponse(
        student_id=payload.student_id,
        risk_probability=round(prob, 4),
        at_risk_predicted=prob >= 0.5,
        risk_tier=tier,
        recommended_action=action,
        key_risk_drivers=drivers,
    )


@app.get("/predictions")
def list_predictions(limit: int = 20, db: Session = Depends(get_db)):
    rows = db.query(PredictionLog).order_by(PredictionLog.id.desc()).limit(limit).all()
    return [
        {
            "id": r.id,
            "student_id": r.student_id,
            "department": r.department,
            "risk_probability": r.risk_probability,
            "risk_tier": r.risk_tier,
            "drivers": json.loads(r.top_drivers_json),
            "created_at": r.created_at.isoformat(),
        }
        for r in rows
    ]
