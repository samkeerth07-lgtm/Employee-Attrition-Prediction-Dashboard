import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st


def show_report():
    st.title("📄 Model Performance & Reliability Report")

    BASE_DIR = Path(__file__).resolve().parent.parent
    data_path = BASE_DIR / "data" / "Palo Alto Networks.csv"
    metrics_path = BASE_DIR / "reports" / "evaluation_metrics.json"

    dataset = pd.read_csv(data_path)
    with open(metrics_path, "r", encoding="utf-8") as f:
        metrics = json.load(f)

    ds_info = metrics["dataset"]
    primary_test = metrics["model_comparison"]["ohe_unweighted"]["test_default_0.50"]
    primary_cv = metrics["model_comparison"]["ohe_unweighted"]["cv_5fold"]

    st.divider()
    st.subheader("1. Dataset & Class Imbalance")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Employees", ds_info["total_records"])
    col2.metric("Stayed (0)", f"{ds_info['stayed_count']} ({100 - ds_info['attrition_rate_pct']:.2f}%)")
    col3.metric("Left (1)", f"{ds_info['left_count']} ({ds_info['attrition_rate_pct']:.2f}%)")
    col4.metric("Majority-Class Baseline Acc", f"{ds_info['majority_class_baseline_accuracy'] * 100:.2f}%")

    st.warning(
        f"Because only **{ds_info['attrition_rate_pct']:.2f}%** of employees left, "
        f"a naive model predicting 'Stayed' for everyone achieves "
        f"**{ds_info['majority_class_baseline_accuracy'] * 100:.2f}%** accuracy with 0% recall. "
        "Precision, Recall, F1-Score, ROC-AUC, and PR-AUC are therefore essential."
    )

    st.divider()
    st.subheader("2. Held-Out Test Set Performance (Leak-Free OHE Logistic Regression)")

    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric("Accuracy (@0.50)", f"{primary_test['accuracy'] * 100:.2f}%")
    m2.metric("Precision (@0.50)", f"{primary_test['precision'] * 100:.2f}%")
    m3.metric("Recall (@0.50)", f"{primary_test['recall'] * 100:.2f}%")
    m4.metric("F1-Score (@0.50)", f"{primary_test['f1_score'] * 100:.2f}%")
    m5.metric("ROC-AUC", f"{primary_test['roc_auc']:.4f}")
    m6.metric("PR-AUC", f"{primary_test['pr_auc']:.4f}")

    cv_df = pd.DataFrame([
        {
            "Metric": k.upper(),
            "5-Fold CV Mean": v["mean"],
            "5-Fold CV Std": v["std"],
        }
        for k, v in primary_cv.items()
    ])
    st.write("**5-Fold Stratified Cross-Validation (Training Set, n=1,176):**")
    st.dataframe(cv_df, use_container_width=True)

    cm = primary_test["confusion_matrix"]
    cm_matrix = [[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]]
    cm_fig = px.imshow(
        cm_matrix,
        x=["Predicted Stayed (0)", "Predicted Left (1)"],
        y=["Actual Stayed (0)", "Actual Left (1)"],
        text_auto=True,
        color_continuous_scale="Blues",
        title="Held-Out Test Set Confusion Matrix (n=294, Threshold = 0.50)",
    )
    st.plotly_chart(cm_fig, use_container_width=True)

    st.divider()
    st.subheader("3. Encoding & Class-Weighting Comparison (Test Set @ 0.50)")

    comp_rows = []
    labels = {
        "ohe_unweighted": "One-Hot + StandardScaler (Primary)",
        "ohe_balanced": "One-Hot + StandardScaler (class_weight='balanced')",
        "ordinal_unweighted": "Ordinal/Label + StandardScaler (Comparison)",
    }
    for key, label in labels.items():
        m = metrics["model_comparison"][key]["test_default_0.50"]
        comp_rows.append({
            "Pipeline": label,
            "Accuracy": m["accuracy"],
            "Precision": m["precision"],
            "Recall": m["recall"],
            "F1-Score": m["f1_score"],
            "ROC-AUC": m["roc_auc"],
            "PR-AUC": m["pr_auc"],
            "Brier Score (lower=better)": m["brier_score"],
        })
    st.dataframe(pd.DataFrame(comp_rows), use_container_width=True)

    st.divider()
    st.subheader("4. Probability Calibration & Risk Band Validation")

    thresh_rows = []
    for name, m in metrics["threshold_analysis_primary"].items():
        thresh_rows.append({
            "Threshold Setting": name,
            "Threshold": m["threshold"],
            "Accuracy": m["accuracy"],
            "Precision": m["precision"],
            "Recall": m["recall"],
            "F1-Score": m["f1_score"],
        })
    st.write("**Threshold Sensitivity (Held-Out Test Set):**")
    st.dataframe(pd.DataFrame(thresh_rows), use_container_width=True)

    st.write("**Risk Band Validation (Held-Out Test Set, n=294):**")
    band_df = pd.DataFrame(metrics["risk_band_validation_primary"])
    st.dataframe(band_df, use_container_width=True)

    cal = metrics["calibration_primary_5bin_quantile"]
    cal_df = pd.DataFrame({
        "Mean Predicted Probability": cal["mean_predicted_probability"],
        "Observed Attrition Fraction": cal["fraction_of_positives"],
    })
    cal_fig = px.line(
        cal_df,
        x="Mean Predicted Probability",
        y="Observed Attrition Fraction",
        markers=True,
        title=f"Calibration Curve (5-Bin Quantile, Brier Score = {cal['brier_score']:.4f})",
    )
    cal_fig.add_shape(type="line", x0=0, y0=0, x1=1, y1=1, line=dict(dash="dash", color="gray"))
    st.plotly_chart(cal_fig, use_container_width=True)

    st.divider()
    st.subheader("5. Download Dataset")
    csv = dataset.to_csv(index=False)
    st.download_button(
        "📥 Download CSV",
        csv,
        file_name="employee_dataset.csv",
        mime="text/csv",
    )
