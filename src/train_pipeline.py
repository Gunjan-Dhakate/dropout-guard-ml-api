"""End-to-end ML training, tuning, evaluation, and explainability pipeline for DropoutGuard."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import CATEGORICAL_FEATURES, NUMERIC_FEATURES, engineer_features


def build_preprocessor() -> ColumnTransformer:
    num_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        [
            ("num", num_pipe, NUMERIC_FEATURES),
            ("cat", cat_pipe, CATEGORICAL_FEATURES),
        ]
    )


def evaluate_model(model, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    preds = model.predict(X_test)
    probs = model.predict_proba(X_test)[:, 1]
    cm = confusion_matrix(y_test, preds).tolist()
    return {
        "accuracy": round(float(accuracy_score(y_test, preds)), 4),
        "precision": round(float(precision_score(y_test, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, preds, zero_division=0)), 4),
        "f1": round(float(f1_score(y_test, preds, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, probs)), 4),
        "confusion_matrix": cm,
    }


def train_and_evaluate(project_root: Path) -> dict:
    data_path = project_root / "data" / "student_academic_risk.csv"
    artifacts_dir = project_root / "artifacts"
    reports_dir = project_root / "reports"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    raw_df = pd.read_csv(data_path)
    df = engineer_features(raw_df.drop_duplicates(subset=["student_id"]))

    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df["at_risk"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )

    candidates = {
        "logistic_regression": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42),
        "random_forest": RandomForestClassifier(n_estimators=220, class_weight="balanced", random_state=42),
        "gradient_boosting": GradientBoostingClassifier(random_state=42),
        "hist_gradient_boosting": HistGradientBoostingClassifier(random_state=42),
    }

    comparison: dict[str, dict] = {}
    for name, clf in candidates.items():
        pipe = Pipeline([("prep", build_preprocessor()), ("clf", clf)])
        pipe.fit(X_train, y_train)
        comparison[name] = evaluate_model(pipe, X_test, y_test)

    # Hyperparameter tuning for top tree/boosting model (GradientBoosting + LogisticRegression comparison)
    gb_pipe = Pipeline([("prep", build_preprocessor()), ("clf", GradientBoostingClassifier(random_state=42))])
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    grid = GridSearchCV(
        gb_pipe,
        param_grid={
            "clf__n_estimators": [120, 200],
            "clf__learning_rate": [0.05, 0.1],
            "clf__max_depth": [2, 3],
        },
        scoring="roc_auc",
        cv=cv,
        n_jobs=1,
    )
    grid.fit(X_train, y_train)
    best_model = grid.best_estimator_
    tuned_metrics = evaluate_model(best_model, X_test, y_test)
    tuned_metrics["best_params"] = grid.best_params_
    tuned_metrics["cv_best_roc_auc"] = round(float(grid.best_score_), 4)
    comparison["tuned_gradient_boosting"] = tuned_metrics

    # Select highest ROC-AUC overall
    winner_name = max(comparison, key=lambda k: comparison[k]["roc_auc"])
    if winner_name != "tuned_gradient_boosting":
        final_pipe = Pipeline([("prep", build_preprocessor()), ("clf", candidates[winner_name])])
        final_pipe.fit(X_train, y_train)
    else:
        final_pipe = best_model

    # Permutation importance on raw input columns (leakage-free, model-agnostic)
    perm = permutation_importance(final_pipe, X_test, y_test, n_repeats=8, random_state=42, scoring="roc_auc")
    feat_names = list(X_test.columns)
    importances = sorted(
        [
            {"feature": feat_names[i], "importance_mean": round(float(perm.importances_mean[i]), 4)}
            for i in range(len(feat_names))
        ],
        key=lambda x: x["importance_mean"],
        reverse=True,
    )

    # Plots: ROC Curve, Confusion Matrix, Permutation Importance
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), dpi=130)
    RocCurveDisplay.from_estimator(final_pipe, X_test, y_test, ax=axes[0], name=winner_name)
    axes[0].set_title("ROC Curve")
    ConfusionMatrixDisplay.from_estimator(final_pipe, X_test, y_test, ax=axes[1], cmap="Blues")
    axes[1].set_title("Confusion Matrix")

    top_imp = importances[:10][::-1]
    axes[2].barh([x["feature"] for x in top_imp], [x["importance_mean"] for x in top_imp], color="#0284c7")
    axes[2].set_title("Top 10 Risk Drivers (Permutation Importance)")
    axes[2].set_xlabel("ROC-AUC Drop")
    plt.tight_layout()
    fig.savefig(reports_dir / "model_diagnostics.png")
    plt.close(fig)

    summary = {
        "dataset_rows": int(len(df)),
        "at_risk_rate": round(float(y.mean()), 4),
        "winner_model": winner_name,
        "winner_metrics": comparison[winner_name],
        "model_comparison": comparison,
        "top_risk_drivers": importances[:10],
    }

    joblib.dump({"model": final_pipe, "metadata": summary}, artifacts_dir / "dropout_guard_model.joblib")
    (reports_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    res = train_and_evaluate(root)
    print(json.dumps(res, indent=2))
