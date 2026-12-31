import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from pathlib import Path

CATEGORICAL_COLUMNS = [
    "BusinessTravel",
    "Department",
    "EducationField",
    "Gender",
    "JobRole",
    "MaritalStatus",
    "OverTime",
]


def show_explainability():
    st.title("📈 Model Explainability")

    BASE_DIR = Path(__file__).resolve().parent.parent
    pipeline = joblib.load(BASE_DIR / "models" / "attrition_pipeline.pkl")

    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]

    num_features = list(preprocessor.transformers_[0][2])
    cat_transformer = preprocessor.named_transformers_["cat"]
    ohe = cat_transformer.named_steps["ohe"] if hasattr(cat_transformer, "named_steps") else cat_transformer
    cat_features = list(ohe.get_feature_names_out(CATEGORICAL_COLUMNS))
    all_features = num_features + cat_features

    coefs = classifier.coef_[0]

    importance_df = pd.DataFrame({
        "Feature": all_features,
        "Coefficient (Log-Odds)": coefs,
        "Abs Coefficient": np.abs(coefs),
        "Odds Ratio": np.exp(coefs),
        "Type": [
            "Numeric (per 1 SD)" if f in num_features else "Categorical (One-Hot)"
            for f in all_features
        ],
    }).sort_values(by="Abs Coefficient", ascending=False)

    st.success("Leak-Free Pipeline Loaded Successfully")

    st.subheader("Feature Coefficients (Standardized Numeric & One-Hot Categorical)")
    st.dataframe(
        importance_df.round(4),
        use_container_width=True,
    )

    top_features = importance_df.head(15).sort_values(by="Coefficient (Log-Odds)")
    fig = px.bar(
        top_features,
        x="Coefficient (Log-Odds)",
        y="Feature",
        color="Type",
        orientation="h",
        title="Top 15 Features by Absolute Logistic Regression Coefficient",
    )
    st.plotly_chart(fig, use_container_width=True)

    st.divider()
    st.subheader("How to Interpret Safely")
    st.info(
        """
        • **Numeric features** are standardized (`StandardScaler` fitted on training data only):
          each coefficient represents the change in log-odds of attrition for a **1 standard deviation** increase.
        • **Categorical features** are one-hot encoded (`OneHotEncoder`):
          each coefficient reflects the log-odds difference for that category indicator (relative to the reference category for binary features, or L2-regularized category effect).
        • **Positive coefficient (Odds Ratio > 1)** → associated with higher predicted attrition risk.
        • **Negative coefficient (Odds Ratio < 1)** → associated with lower predicted attrition risk.
        • **Association ≠ Causation**: These coefficients describe historical statistical associations
          in the dataset and do not establish causal relationships.
        """
    )
