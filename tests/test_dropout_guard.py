from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from generate_education_data import generate_student_dataset
from train_pipeline import train_and_evaluate
from app.main import StudentFeatures, get_db, health, list_predictions, model_metrics, predict_risk


def test_dropout_guard_pipeline_and_api():
    data_path = ROOT / "data" / "student_academic_risk.csv"
    if not data_path.exists():
        generate_student_dataset(data_path, n_students=1600, seed=101)
    if not (ROOT / "artifacts" / "dropout_guard_model.joblib").exists():
        summary = train_and_evaluate(ROOT)
        assert summary["winner_metrics"]["roc_auc"] >= 0.80

    h_body = health()
    assert h_body["model_ready"] is True
    assert model_metrics()["winner_metrics"]["roc_auc"] >= 0.80

    high_risk_student = StudentFeatures(
        student_id="STU-TEST-HIGH",
        department="ENTC",
        semester=4,
        attendance_pct=48.0,
        lms_weekly_clicks=8.0,
        lms_forum_posts=0,
        assignments_submitted=3,
        late_submissions=3,
        quiz_avg_pct=35.0,
        midterm_pct=32.0,
        prior_cgpa=5.4,
        backlogs_count=3,
        study_hours_weekly=4.0,
        commute_minutes=75.0,
        scholarship_status=0,
    )
    db_gen = get_db()
    db = next(db_gen)
    try:
        p_body = predict_risk(high_risk_student, db=db)
        assert p_body.risk_tier == "High"
        assert p_body.at_risk_predicted is True
        assert p_body.risk_probability >= 0.65

        logs = list_predictions(limit=5, db=db)
        assert any(item["student_id"] == "STU-TEST-HIGH" for item in logs)
    finally:
        db_gen.close()
