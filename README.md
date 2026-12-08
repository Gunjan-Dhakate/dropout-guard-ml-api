# DropoutGuard — Student Academic Risk Prediction & FastAPI Service

**Target Roles:** ML Engineer, Data Scientist, Python / API Developer  
**Problem Statement:** Early-intervention academic-risk prediction enabling colleges to identify students at risk of dropping out or failing *before* mid-semester lock-in, served via a production-ready FastAPI + PostgreSQL/SQLite backend.

## End-to-End Pipeline
1. **Dataset (`src/generate_education_data.py`):** Open education-analytics schema (aligned with OULAD / UCI Student Performance): LMS clicks, attendance %, assignment submission delay, quiz averages, backlogs, commute/study hours.
2. **ML Training & Explainability (`src/train_pipeline.py`):**
   - Cleaning & leakage-safe stratified split
   - Domain feature engineering (`engagement_score`, `assessment_drop`, `late_submission_ratio`)
   - Model comparison: Logistic Regression (baseline), Random Forest, Gradient Boosting, HistGradientBoosting
   - Cross-validated hyperparameter tuning (`GridSearchCV` on F1/ROC-AUC)
   - Permutation feature importance explainability + EDA & ROC/confusion matrix plots
3. **FastAPI + SQLAlchemy (`app/main.py`, `app/db.py`):**
   - `GET /health`
   - `POST /predict` (returns risk probability, risk tier, and student-level risk factors; logs prediction to DB)
   - `GET /predictions` (retrieves logged predictions from PostgreSQL/SQLite)
   - `GET /model-metrics`

## Run End-to-End
```bash
pip install -r requirements.txt
python src/generate_education_data.py
python src/train_pipeline.py
uvicorn app.main:app --reload
pytest
```
