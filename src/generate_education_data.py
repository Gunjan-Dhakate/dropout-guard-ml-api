"""Generate OULAD/UCI-aligned student academic-risk dataset for early intervention modeling."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd


def generate_student_dataset(output_path: Path, n_students: int = 1600, seed: int = 101) -> Path:
    rng = np.random.default_rng(seed)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    departments = ["ENTC", "CS", "IT", "Mechanical", "Civil"]
    dept = rng.choice(departments, size=n_students, p=[0.24, 0.28, 0.20, 0.16, 0.12])
    semester = rng.integers(1, 9, size=n_students)
    attendance_pct = np.clip(rng.normal(77.0, 14.0, size=n_students), 25.0, 100.0)
    lms_weekly_clicks = np.clip(rng.gamma(shape=3.2, scale=11.0, size=n_students), 1.0, 140.0)
    assignments_submitted = np.clip(rng.binomial(10, p=np.clip(attendance_pct / 110.0, 0.25, 0.96)), 0, 10)
    late_submissions = np.clip(rng.binomial(assignments_submitted, p=0.22), 0, assignments_submitted)
    quiz_avg_pct = np.clip(0.45 * attendance_pct + 0.35 * (assignments_submitted * 8.5) + rng.normal(12.0, 10.0, size=n_students), 15.0, 99.0)
    midterm_pct = np.clip(0.75 * quiz_avg_pct + rng.normal(6.0, 9.0, size=n_students), 10.0, 99.0)
    prior_cgpa = np.clip(4.2 + 0.048 * midterm_pct + rng.normal(0, 0.55, size=n_students), 4.0, 9.8)
    backlogs_count = rng.poisson(lam=np.where(prior_cgpa < 6.2, 1.8, 0.25))
    study_hours_weekly = np.clip(rng.normal(13.0, 5.5, size=n_students), 1.0, 35.0)
    commute_minutes = np.clip(rng.normal(42.0, 22.0, size=n_students), 5.0, 130.0)
    scholarship_status = rng.choice([0, 1], size=n_students, p=[0.68, 0.32])
    lms_forum_posts = rng.poisson(lam=np.clip(lms_weekly_clicks / 18.0, 0.2, 6.0))

    # Realistic latent log-odds for academic dropout / severe risk
    logit = (
        -0.065 * (attendance_pct - 72.0)
        - 0.055 * (midterm_pct - 55.0)
        - 0.22 * (assignments_submitted - 6.0)
        + 0.30 * late_submissions
        + 0.65 * backlogs_count
        - 0.028 * (lms_weekly_clicks - 28.0)
        + 0.012 * (commute_minutes - 45.0)
        - 0.06 * (study_hours_weekly - 11.0)
        - 0.35 * scholarship_status
        + rng.normal(0, 0.55, size=n_students)
        - 0.55
    )
    prob = 1.0 / (1.0 + np.exp(-logit))
    at_risk = (rng.random(n_students) < prob).astype(int)

    df = pd.DataFrame(
        {
            "student_id": [f"STU-{20260000 + i}" for i in range(1, n_students + 1)],
            "department": dept,
            "semester": semester,
            "attendance_pct": np.round(attendance_pct, 2),
            "lms_weekly_clicks": np.round(lms_weekly_clicks, 1),
            "lms_forum_posts": lms_forum_posts,
            "assignments_submitted": assignments_submitted,
            "late_submissions": late_submissions,
            "quiz_avg_pct": np.round(quiz_avg_pct, 2),
            "midterm_pct": np.round(midterm_pct, 2),
            "prior_cgpa": np.round(prior_cgpa, 2),
            "backlogs_count": backlogs_count,
            "study_hours_weekly": np.round(study_hours_weekly, 1),
            "commute_minutes": np.round(commute_minutes, 1),
            "scholarship_status": scholarship_status,
            "at_risk": at_risk,
        }
    )

    # Inject small realistic missingness (<2%) to demonstrate cleaning pipeline
    miss_idx = rng.choice(n_students, size=int(0.015 * n_students), replace=False)
    df.loc[miss_idx[: len(miss_idx) // 2], "study_hours_weekly"] = np.nan
    df.loc[miss_idx[len(miss_idx) // 2 :], "commute_minutes"] = np.nan

    df.to_csv(output_path, index=False)
    return output_path


if __name__ == "__main__":
    out = Path(__file__).resolve().parents[1] / "data" / "student_academic_risk.csv"
    generate_student_dataset(out)
    print(f"Generated dataset at {out}")
