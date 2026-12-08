"""Shared feature engineering for training and FastAPI inference (prevents train/serve skew)."""

from __future__ import annotations

import pandas as pd

NUMERIC_FEATURES = [
    "semester",
    "attendance_pct",
    "lms_weekly_clicks",
    "lms_forum_posts",
    "assignments_submitted",
    "late_submissions",
    "quiz_avg_pct",
    "midterm_pct",
    "prior_cgpa",
    "backlogs_count",
    "study_hours_weekly",
    "commute_minutes",
    "scholarship_status",
    "late_submission_ratio",
    "engagement_index",
    "assessment_momentum",
]

CATEGORICAL_FEATURES = ["department"]


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create domain-specific early-warning features without target leakage."""
    out = df.copy()
    denom = out["assignments_submitted"].clip(lower=1)
    out["late_submission_ratio"] = (out["late_submissions"] / denom).round(4)
    out["engagement_index"] = (
        0.5 * (out["attendance_pct"] / 100.0)
        + 0.3 * (out["lms_weekly_clicks"].clip(upper=100) / 100.0)
        + 0.2 * (out["assignments_submitted"] / 10.0)
    ).round(4)
    out["assessment_momentum"] = (out["midterm_pct"] - out["quiz_avg_pct"]).round(2)
    return out
