import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "Palo Alto Networks.csv"
PIPELINE_PATH = BASE_DIR / "models" / "attrition_pipeline.pkl"
METRICS_PATH = BASE_DIR / "reports" / "evaluation_metrics.json"


def test_dataset_schema_and_imbalance():
    df = pd.read_csv(DATA_PATH)
    assert df.shape == (1470, 32)
    assert df.isna().sum().sum() == 0
    assert df["Attrition"].isin([0, 1]).all()
    attrition_rate = df["Attrition"].mean()
    assert 0.15 < attrition_rate < 0.18


def test_pipeline_inference_and_missing_values():
    pipeline = joblib.load(PIPELINE_PATH)
    df = pd.read_csv(DATA_PATH).drop(columns=["EmployeeID", "Attrition"]).head(5).copy()

    probs = pipeline.predict_proba(df)[:, 1]
    assert probs.shape == (5,)
    assert np.all((probs >= 0.0) & (probs <= 1.0))

    # Verify SimpleImputer handles missing numeric and categorical values
    df.loc[0, "MonthlyIncome"] = np.nan
    df.loc[1, "OverTime"] = np.nan
    probs_with_nan = pipeline.predict_proba(df)[:, 1]
    assert np.all(np.isfinite(probs_with_nan))


def test_evaluation_metrics_present_and_consistent():
    with open(METRICS_PATH, "r", encoding="utf-8") as f:
        metrics = json.load(f)

    assert "ohe_unweighted" in metrics["model_comparison"]
    primary = metrics["model_comparison"]["ohe_unweighted"]["test_default_0.50"]
    for key in ["accuracy", "precision", "recall", "f1_score", "roc_auc", "pr_auc", "brier_score", "confusion_matrix"]:
        assert key in primary

    cm = primary["confusion_matrix"]
    assert cm["tn"] + cm["fp"] + cm["fn"] + cm["tp"] == metrics["dataset"]["test_records"]
