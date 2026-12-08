"""Interactive Streamlit Dashboard for DropoutGuard Academic Risk Prediction."""

import json
from pathlib import Path
import sys
import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from features import CATEGORICAL_FEATURES, NUMERIC_FEATURES, engineer_features

BUNDLE = joblib.load(ROOT / "artifacts" / "dropout_guard_model.joblib")
MODEL = BUNDLE["model"]
META = BUNDLE["metadata"]

st.set_page_config(page_title="DropoutGuard — Risk Dashboard", layout="wide")
st.title("DropoutGuard — Student Academic Risk Prediction Dashboard")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Students Modeled", META["dataset_rows"])
c2.metric("At-Risk Baseline", f"{META['at_risk_rate']*100:.1f}%")
c3.metric("Selected Model", META["winner_model"])
c4.metric("Test ROC-AUC", META["winner_metrics"]["roc_auc"])

st.subheader("Model Comparison")
st.dataframe(pd.DataFrame(META["model_comparison"]).T[["accuracy", "precision", "recall", "f1", "roc_auc"]], use_container_width=True)

diag = ROOT / "reports" / "model_diagnostics.png"
if diag.exists():
    st.image(str(diag), caption="ROC Curve, Confusion Matrix & Top Risk Drivers", use_container_width=True)

st.subheader("Live Early-Intervention Risk Predictor")
col1, col2, col3 = st.columns(3)
department = col1.selectbox("Department", ["ENTC", "CS", "IT", "Mechanical", "Civil"])
semester = col1.slider("Semester", 1, 8, 4)
attendance_pct = col1.slider("Attendance (%)", 20.0, 100.0, 68.0)
lms_weekly_clicks = col1.slider("LMS Weekly Clicks", 0.0, 120.0, 22.0)
lms_forum_posts = col1.number_input("LMS Forum Posts", 0, 20, 1)

assignments_submitted = col2.slider("Assignments Submitted (of 10)", 0, 10, 6)
late_submissions = col2.slider("Late Submissions", 0, 10, 2)
quiz_avg_pct = col2.slider("Quiz Avg (%)", 10.0, 100.0, 56.0)
midterm_pct = col2.slider("Midterm Score (%)", 10.0, 100.0, 52.0)
prior_cgpa = col2.slider("Prior CGPA", 4.0, 10.0, 6.8)

backlogs_count = col3.number_input("Active Backlogs", 0, 10, 1)
study_hours_weekly = col3.slider("Weekly Study Hours", 1.0, 35.0, 10.0)
commute_minutes = col3.slider("Daily Commute (mins)", 5.0, 130.0, 45.0)
scholarship_status = col3.selectbox("Scholarship", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")

if st.button("Predict Student Risk", type="primary"):
    row = pd.DataFrame([{
        "department": department, "semester": semester, "attendance_pct": attendance_pct,
        "lms_weekly_clicks": lms_weekly_clicks, "lms_forum_posts": lms_forum_posts,
        "assignments_submitted": assignments_submitted, "late_submissions": late_submissions,
        "quiz_avg_pct": quiz_avg_pct, "midterm_pct": midterm_pct, "prior_cgpa": prior_cgpa,
        "backlogs_count": backlogs_count, "study_hours_weekly": study_hours_weekly,
        "commute_minutes": commute_minutes, "scholarship_status": scholarship_status,
    }])
    eng = engineer_features(row)[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    prob = float(MODEL.predict_proba(eng)[0, 1])
    tier = "High Risk" if prob >= 0.65 else ("Moderate Risk" if prob >= 0.38 else "Low Risk")
    st.metric("Predicted Dropout Risk Probability", f"{prob*100:.2f}%", delta=tier)
