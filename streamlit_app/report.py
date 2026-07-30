import streamlit as st
import pandas as pd
import joblib

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

from pathlib import Path

def show_report():

    st.title("📄 Model Performance Report")

    dataset = pd.read_csv(
        Path(__file__).resolve().parent.parent /
        "data" /
        "Palo Alto Networks.csv"
    )

    model = joblib.load(
        Path(__file__).resolve().parent.parent /
        "models" /
        "employee_attrition_model.pkl"
    )

    st.success("Dataset and Model Loaded Successfully")
    st.divider()

    st.subheader("Dataset Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Employees",
        len(dataset)
    )

    col2.metric(
        "Features",
        dataset.shape[1]-1
    )

    col3.metric(
        "Records",
        dataset.shape[0]
    )
    st.divider()

    st.subheader("Download Dataset")

    csv = dataset.to_csv(index=False)

    st.download_button(

        "📥 Download CSV",

        csv,

        file_name="employee_dataset.csv",

        mime="text/csv"
    )
    st.divider()

    st.subheader("Model Information")

    st.info("""

    Algorithm Used:
    • Logistic Regression

    Preprocessing:
    • Label Encoding
    • StandardScaler

    Prediction:
    Employee Attrition (Yes/No)

    """)
    st.divider()

st.success(
    "Employee Attrition Dashboard Successfully Developed"
)