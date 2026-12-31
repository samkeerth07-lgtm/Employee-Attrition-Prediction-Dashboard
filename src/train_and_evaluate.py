"""Train and evaluate Employee Attrition models without preprocessing leakage.

Compares:
1. Leak-free One-Hot Encoded Logistic Regression (unweighted)
2. Leak-free One-Hot Encoded Logistic Regression (class_weight='balanced')
3. Leak-free Label-Encoded Logistic Regression (for comparison)

Also evaluates:
- Class imbalance baseline
- Stratified 5-fold CV metrics on training set and held-out test set metrics
- Precision, Recall, F1-score, ROC-AUC, PR-AUC (Average Precision), Confusion Matrix
- Probability calibration (Brier score, calibration curve bins)
- Risk threshold validation (0.50, 0.75, and F1-optimal threshold)

Saves the selected leak-free pipeline to `models/attrition_pipeline.pkl` and
evaluation results to `reports/evaluation_metrics.json`.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, OrdinalEncoder, StandardScaler

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "Palo Alto Networks.csv"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"

CATEGORICAL_COLUMNS = [
    "BusinessTravel",
    "Department",
    "EducationField",
    "Gender",
    "JobRole",
    "MaritalStatus",
    "OverTime",
]


def load_data() -> tuple[pd.DataFrame, pd.Series, list[str]]:
    df = pd.read_csv(DATA_PATH)
    X = df.drop(["EmployeeID", "Attrition"], axis=1)
    y = df["Attrition"]
    numerical_cols = [c for c in X.columns if c not in CATEGORICAL_COLUMNS]
    return X, y, numerical_cols


ENGINEERED_COLUMNS = [
    "IncomeExperienceRatio",
    "PromotionDelay",
    "EngagementScore",
]


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Deterministic row-wise domain features (zero data leakage)."""
    out = df.copy()
    out["IncomeExperienceRatio"] = out["MonthlyIncome"] / (out["TotalWorkingYears"].fillna(0) + 1.0)
    out["PromotionDelay"] = out["YearsSinceLastPromotion"] / (out["YearsAtCompany"].fillna(0) + 1.0)
    out["EngagementScore"] = (
        out["JobSatisfaction"]
        + out["EnvironmentSatisfaction"]
        + out["WorkLifeBalance"]
        + out["JobInvolvement"]
    ) / 4.0
    return out


def build_ohe_pipeline(
    numerical_cols: list[str],
    class_weight: str | None = None,
    use_engineered: bool = False,
) -> Pipeline:
    num_cols = numerical_cols + (ENGINEERED_COLUMNS if use_engineered else [])
    num_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(handle_unknown="ignore", drop="if_binary", sparse_output=False)),
    ])
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", num_transformer, num_cols),
            ("cat", cat_transformer, CATEGORICAL_COLUMNS),
        ],
        remainder="drop",
    )
    clf = LogisticRegression(
        max_iter=1000,
        random_state=42,
        class_weight=class_weight,
    )
    steps = []
    if use_engineered:
        steps.append(("feature_eng", FunctionTransformer(add_engineered_features, validate=False)))
    steps.extend([("preprocessor", preprocessor), ("classifier", clf)])
    return Pipeline(steps)


def build_ordinal_pipeline(
    numerical_cols: list[str],
    class_weight: str | None = None,
) -> Pipeline:
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                ]),
                numerical_cols,
            ),
            (
                "cat",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("enc", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
                    ("scale", StandardScaler()),
                ]),
                CATEGORICAL_COLUMNS,
            ),
        ],
        remainder="drop",
    )
    clf = LogisticRegression(
        max_iter=1000,
        random_state=42,
        class_weight=class_weight,
    )
    return Pipeline([("preprocessor", preprocessor), ("classifier", clf)])


def evaluate_predictions(y_true: pd.Series, y_prob: np.ndarray, threshold: float = 0.50) -> dict:
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    return {
        "threshold": round(float(threshold), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "brier_score": round(float(brier_score_loss(y_true, y_prob)), 4),
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
        "classification_report": classification_report(
            y_true, y_pred, target_names=["Stayed (0)", "Left (1)"], output_dict=True, zero_division=0
        ),
    }


def evaluate_risk_bands(y_true: pd.Series, y_prob: np.ndarray) -> list[dict]:
    bands = [
        ("Low Risk (< 0.50)", (y_prob < 0.50)),
        ("Moderate Risk (0.50 - 0.74)", (y_prob >= 0.50) & (y_prob < 0.75)),
        ("Very High Risk (>= 0.75)", (y_prob >= 0.75)),
    ]
    results = []
    for label, mask in bands:
        count = int(mask.sum())
        actual_attrition = int(y_true[mask].sum()) if count > 0 else 0
        observed_rate = round(float(actual_attrition / count), 4) if count > 0 else 0.0
        mean_pred_prob = round(float(y_prob[mask].mean()), 4) if count > 0 else 0.0
        results.append({
            "band": label,
            "count": count,
            "actual_attrition": actual_attrition,
            "observed_attrition_rate": observed_rate,
            "mean_predicted_probability": mean_pred_prob,
        })
    return results


def find_optimal_f1_threshold(y_true: pd.Series, y_prob: np.ndarray) -> float:
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_prob)
    f1s = 2 * (precisions[:-1] * recalls[:-1]) / np.maximum(precisions[:-1] + recalls[:-1], 1e-12)
    best_idx = int(np.argmax(f1s))
    return float(thresholds[best_idx])


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    X, y, numerical_cols = load_data()

    # Stratified train/test split BEFORE any preprocessing
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scoring = ["accuracy", "precision", "recall", "f1", "roc_auc", "average_precision"]

    candidates = {
        "ohe_unweighted": build_ohe_pipeline(numerical_cols, class_weight=None, use_engineered=False),
        "ohe_engineered": build_ohe_pipeline(numerical_cols, class_weight=None, use_engineered=True),
        "ohe_balanced": build_ohe_pipeline(numerical_cols, class_weight="balanced", use_engineered=False),
        "ordinal_unweighted": build_ordinal_pipeline(numerical_cols, class_weight=None),
    }

    comparison = {}
    fitted_pipelines = {}

    for name, pipe in candidates.items():
        cv_res = cross_validate(pipe, X_train, y_train, cv=cv, scoring=scoring)
        pipe.fit(X_train, y_train)
        y_prob_test = pipe.predict_proba(X_test)[:, 1]
        test_metrics = evaluate_predictions(y_test, y_prob_test, threshold=0.50)

        comparison[name] = {
            "cv_5fold": {
                metric: {
                    "mean": round(float(cv_res[f"test_{metric}"].mean()), 4),
                    "std": round(float(cv_res[f"test_{metric}"].std()), 4),
                }
                for metric in scoring
            },
            "test_default_0.50": test_metrics,
        }
        fitted_pipelines[name] = (pipe, y_prob_test)

    # Primary model: OHE unweighted Logistic Regression (best calibrated probabilities)
    # Also evaluate optimal threshold and balanced model for recall-focused HR screening
    primary_pipe, primary_prob_test = fitted_pipelines["ohe_unweighted"]
    balanced_pipe, balanced_prob_test = fitted_pipelines["ohe_balanced"]

    # Find F1-optimal threshold on out-of-fold training predictions (no test leakage)
    oof_prob_train = cross_val_predict(
        build_ohe_pipeline(numerical_cols, class_weight=None),
        X_train,
        y_train,
        cv=cv,
        method="predict_proba",
    )[:, 1]
    opt_thresh = find_optimal_f1_threshold(y_train, oof_prob_train)
    prob_true_cal, prob_pred_cal = calibration_curve(y_test, primary_prob_test, n_bins=5, strategy="quantile")

    # Feature importance from primary OHE pipeline
    ohe = primary_pipe.named_steps["preprocessor"].named_transformers_["cat"].named_steps["ohe"]
    cat_feature_names = list(ohe.get_feature_names_out(CATEGORICAL_COLUMNS))
    all_feature_names = numerical_cols + cat_feature_names
    coefs = primary_pipe.named_steps["classifier"].coef_[0]

    feature_importance = sorted(
        [
            {
                "feature": feat,
                "coefficient": round(float(coef), 4),
                "abs_coefficient": round(float(abs(coef)), 4),
                "odds_ratio": round(float(np.exp(coef)), 4),
                "feature_type": "numeric (per 1 SD)" if feat in numerical_cols else "categorical (vs reference / binary)",
            }
            for feat, coef in zip(all_feature_names, coefs)
        ],
        key=lambda x: x["abs_coefficient"],
        reverse=True,
    )

    class_counts = y.value_counts().to_dict()
    total_rows = len(y)
    majority_acc = round(float(max(class_counts.values()) / total_rows), 4)

    report_payload = {
        "dataset": {
            "total_records": int(total_rows),
            "train_records": int(len(X_train)),
            "test_records": int(len(X_test)),
            "stayed_count": int(class_counts.get(0, 0)),
            "left_count": int(class_counts.get(1, 0)),
            "attrition_rate_pct": round(float(class_counts.get(1, 0) / total_rows * 100), 2),
            "majority_class_baseline_accuracy": majority_acc,
        },
        "primary_model": "ohe_unweighted",
        "model_comparison": comparison,
        "threshold_analysis_primary": {
            "at_0.50": evaluate_predictions(y_test, primary_prob_test, threshold=0.50),
            "at_0.75": evaluate_predictions(y_test, primary_prob_test, threshold=0.75),
            "at_f1_optimal": evaluate_predictions(y_test, primary_prob_test, threshold=opt_thresh),
        },
        "risk_band_validation_primary": evaluate_risk_bands(y_test, primary_prob_test),
        "risk_band_validation_balanced": evaluate_risk_bands(y_test, balanced_prob_test),
        "calibration_primary_5bin_quantile": {
            "mean_predicted_probability": [round(float(x), 4) for x in prob_pred_cal],
            "fraction_of_positives": [round(float(x), 4) for x in prob_true_cal],
            "brier_score": round(float(brier_score_loss(y_test, primary_prob_test)), 4),
            "brier_score_balanced": round(float(brier_score_loss(y_test, balanced_prob_test)), 4),
        },
        "feature_importance": feature_importance,
    }

    # Save primary pipeline and metrics
    joblib.dump(primary_pipe, MODELS_DIR / "attrition_pipeline.pkl")
    with open(REPORTS_DIR / "evaluation_metrics.json", "w", encoding="utf-8") as f:
        json.dump(report_payload, f, indent=2)

    # Print concise summary to stdout
    print("=== DATASET IMBALANCE ===")
    print(json.dumps(report_payload["dataset"], indent=2))
    print("\n=== MODEL COMPARISON (TEST SET @ 0.50) ===")
    for name, data in comparison.items():
        m = data["test_default_0.50"]
        print(
            f"{name:20s} | Acc={m['accuracy']:.4f} | Prec={m['precision']:.4f} | "
            f"Rec={m['recall']:.4f} | F1={m['f1_score']:.4f} | ROC-AUC={m['roc_auc']:.4f} | "
            f"PR-AUC={m['pr_auc']:.4f} | Brier={m['brier_score']:.4f} | CM={m['confusion_matrix']}"
        )
    print("\n=== RISK BAND VALIDATION (PRIMARY OHE UNWEIGHTED) ===")
    for band in report_payload["risk_band_validation_primary"]:
        print(band)
    print("\n=== CALIBRATION (5-BIN QUANTILE, PRIMARY) ===")
    print(report_payload["calibration_primary_5bin_quantile"])


if __name__ == "__main__":
    main()
