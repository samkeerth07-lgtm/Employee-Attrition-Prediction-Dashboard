import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


def show_report():
    st.title("📄 Model Performance & Reliability Report")
    st.caption("Leak-Free Evaluation, Imbalance Analysis, Probability Calibration & Threshold Trade-offs")

    BASE_DIR = Path(__file__).resolve().parent.parent
    data_path = BASE_DIR / "data" / "Palo Alto Networks.csv"
    metrics_path = BASE_DIR / "reports" / "evaluation_metrics.json"

    dataset = pd.read_csv(data_path)
    with open(metrics_path, "r", encoding="utf-8") as f:
        metrics = json.load(f)

    ds_info = metrics["dataset"]
    primary_test = metrics["model_comparison"]["ohe_unweighted"]["test_default_0.50"]
    primary_cv = metrics["model_comparison"]["ohe_unweighted"]["cv_5fold"]

    # ============================================
    # Executive KPI Summary
    # ============================================
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("🎯 Held-Out ROC-AUC", f"{primary_test['roc_auc']:.4f}")
    k2.metric("📊 Held-Out PR-AUC", f"{primary_test['pr_auc']:.4f}")
    k3.metric("⚖️ Brier Score (Calibration)", f"{primary_test['brier_score']:.4f}")
    k4.metric("📉 Attrition Base Rate", f"{ds_info['attrition_rate_pct']:.2f}%")

    st.info(
        f"**Class Imbalance Context:** Out of **{ds_info['total_records']:,}** employees, "
        f"**{ds_info['stayed_count']:,} ({100 - ds_info['attrition_rate_pct']:.2f}%)** stayed and "
        f"**{ds_info['left_count']:,} ({ds_info['attrition_rate_pct']:.2f}%)** left. "
        f"A naive majority-class baseline achieves **{ds_info['majority_class_baseline_accuracy'] * 100:.2f}%** accuracy with **0% recall**, "
        f"which is why Precision, Recall, F1, ROC-AUC, PR-AUC, and Calibration are tracked below."
    )

    tab_eval, tab_comp, tab_cal, tab_data = st.tabs([
        "📊 Confusion Matrix & CV",
        "🔬 Pipeline Comparison",
        "🎯 Calibration & Risk Bands",
        "📥 Dataset & Export",
    ])

    # ============================================
    # Tab 1: Interactive Threshold + Confusion Matrix + 5-Fold CV
    # ============================================
    with tab_eval:
        thresh_map = {
            "Screening Threshold (36.5% — OOF CV F1-Optimal)": "at_f1_optimal",
            "Default Threshold (50.0%)": "at_0.50",
            "High-Confidence Threshold (75.0%)": "at_0.75",
        }
        selected_label = st.selectbox(
            "Inspect Held-Out Test Performance at Threshold (n = 294):",
            list(thresh_map.keys()),
        )
        m = metrics["threshold_analysis_primary"][thresh_map[selected_label]]

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Accuracy", f"{m['accuracy'] * 100:.2f}%")
        c2.metric("Precision", f"{m['precision'] * 100:.2f}%")
        c3.metric("Recall", f"{m['recall'] * 100:.2f}%")
        c4.metric("F1-Score", f"{m['f1_score'] * 100:.2f}%")

        left_col, right_col = st.columns(2)
        with left_col:
            cm = m["confusion_matrix"]
            cm_matrix = [[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]]
            cm_fig = px.imshow(
                cm_matrix,
                x=["Predicted Stayed (0)", "Predicted Left (1)"],
                y=["Actual Stayed (0)", "Actual Left (1)"],
                text_auto=True,
                color_continuous_scale="Blues",
                title=f"Confusion Matrix (Threshold = {m['threshold']:.2%})",
            )
            cm_fig.update_layout(coloraxis_showscale=False)
            st.plotly_chart(cm_fig, use_container_width=True)

        with right_col:
            cv_rows = [
                {
                    "Metric": k.replace("_", " ").upper(),
                    "Mean": v["mean"],
                    "Std": v["std"],
                }
                for k, v in primary_cv.items()
            ]
            cv_df = pd.DataFrame(cv_rows)
            cv_fig = px.bar(
                cv_df,
                x="Metric",
                y="Mean",
                error_y="Std",
                text=cv_df["Mean"].map(lambda x: f"{x:.3f}"),
                title="5-Fold Stratified CV (Training Set, n = 1,176)",
                color="Metric",
            )
            cv_fig.update_traces(textposition="outside")
            cv_fig.update_layout(showlegend=False, yaxis_range=[0, 1.05])
            st.plotly_chart(cv_fig, use_container_width=True)

    # ============================================
    # Tab 2: Pipeline Comparison
    # ============================================
    with tab_comp:
        labels = {
            "ohe_unweighted": "OHE + StandardScaler (Primary)",
            "ohe_engineered": "OHE + Engineered Features",
            "ohe_balanced": "OHE + class_weight='balanced'",
            "ordinal_unweighted": "Ordinal/Label + StandardScaler",
        }
        comp_rows = []
        for key, label in labels.items():
            if key not in metrics["model_comparison"]:
                continue
            tm = metrics["model_comparison"][key]["test_default_0.50"]
            comp_rows.append({
                "Pipeline": label,
                "Accuracy": tm["accuracy"],
                "Precision": tm["precision"],
                "Recall": tm["recall"],
                "F1-Score": tm["f1_score"],
                "ROC-AUC": tm["roc_auc"],
                "PR-AUC": tm["pr_auc"],
                "Brier Score": tm["brier_score"],
            })
        comp_df = pd.DataFrame(comp_rows)

        melted = comp_df.melt(
            id_vars="Pipeline",
            value_vars=["Precision", "Recall", "F1-Score", "ROC-AUC", "PR-AUC"],
            var_name="Metric",
            value_name="Score",
        )
        comp_fig = px.bar(
            melted,
            x="Metric",
            y="Score",
            color="Pipeline",
            barmode="group",
            title="Test Set Comparison Across Candidate Pipelines (@ 0.50)",
        )
        comp_fig.update_layout(yaxis_range=[0, 1.0])
        st.plotly_chart(comp_fig, use_container_width=True)

        display_df = comp_df.copy()
        for col in ["Accuracy", "Precision", "Recall", "F1-Score"]:
            display_df[col] = display_df[col].map(lambda x: f"{x * 100:.2f}%")
        for col in ["ROC-AUC", "PR-AUC", "Brier Score"]:
            display_df[col] = display_df[col].map(lambda x: f"{x:.4f}")
        st.dataframe(display_df, use_container_width=True, hide_index=True)

    # ============================================
    # Tab 3: Calibration & Risk Bands
    # ============================================
    with tab_cal:
        cal_col, band_col = st.columns(2)

        with cal_col:
            cal = metrics["calibration_primary_5bin_quantile"]
            cal_fig = go.Figure()
            cal_fig.add_trace(go.Scatter(
                x=[0, 1],
                y=[0, 1],
                mode="lines",
                name="Perfect Calibration",
                line=dict(dash="dash", color="gray"),
            ))
            cal_fig.add_trace(go.Scatter(
                x=cal["mean_predicted_probability"],
                y=cal["fraction_of_positives"],
                mode="lines+markers",
                name="Primary OHE Model",
                line=dict(color="#2563eb", width=3),
                marker=dict(size=9),
            ))
            cal_fig.update_layout(
                title=f"Reliability / Calibration Curve (Brier = {cal['brier_score']:.4f})",
                xaxis_title="Mean Predicted Probability",
                yaxis_title="Observed Attrition Fraction",
                xaxis_range=[0, 1],
                yaxis_range=[0, 1],
            )
            st.plotly_chart(cal_fig, use_container_width=True)

        with band_col:
            band_df = pd.DataFrame(metrics["risk_band_validation_primary"])
            band_melted = band_df.melt(
                id_vars=["band", "count", "actual_attrition"],
                value_vars=["mean_predicted_probability", "observed_attrition_rate"],
                var_name="Type",
                value_name="Rate",
            )
            band_melted["Type"] = band_melted["Type"].map({
                "mean_predicted_probability": "Mean Predicted Prob",
                "observed_attrition_rate": "Observed Attrition Rate",
            })
            band_fig = px.bar(
                band_melted,
                x="band",
                y="Rate",
                color="Type",
                barmode="group",
                hover_data=["count", "actual_attrition"],
                title="Risk Band Validation (Predicted vs. Observed)",
            )
            band_fig.update_layout(yaxis_range=[0, 1.05], xaxis_title="Risk Band")
            st.plotly_chart(band_fig, use_container_width=True)

        band_display = band_df.rename(columns={
            "band": "Risk Band",
            "count": "Test Employees",
            "actual_attrition": "Actual Left",
            "observed_attrition_rate": "Observed Rate",
            "mean_predicted_probability": "Mean Predicted Prob",
        }).copy()
        band_display["Observed Rate"] = band_display["Observed Rate"].map(lambda x: f"{x * 100:.2f}%")
        band_display["Mean Predicted Prob"] = band_display["Mean Predicted Prob"].map(lambda x: f"{x * 100:.2f}%")
        st.dataframe(band_display, use_container_width=True, hide_index=True)

    # ============================================
    # Tab 4: Dataset & Export
    # ============================================
    with tab_data:
        d1, d2, d3 = st.columns(3)
        d1.metric("Total Records", f"{ds_info['total_records']:,}")
        d2.metric("Train / Test Split", f"{ds_info['train_records']:,} / {ds_info['test_records']:,}")
        d3.metric("Input Features", dataset.shape[1] - 2)

        dl1, dl2 = st.columns(2)
        with dl1:
            st.download_button(
                "📥 Download Employee Dataset (CSV)",
                dataset.to_csv(index=False),
                file_name="Palo_Alto_Networks_Attrition.csv",
                mime="text/csv",
                use_container_width=True,
            )
        with dl2:
            st.download_button(
                "📥 Download Evaluation Metrics (JSON)",
                json.dumps(metrics, indent=2),
                file_name="evaluation_metrics.json",
                mime="application/json",
                use_container_width=True,
            )
