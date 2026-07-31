import streamlit as st
import pandas as pd
import joblib
from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

def show_report():

    st.title("📄 Model Performance Report")

    # ============================================
    # Base Directory
    # ============================================

    BASE_DIR = Path(__file__).resolve().parent.parent

    # ============================================
    # Load Dataset
    # ============================================

    data_path = BASE_DIR / "data" / "Palo Alto Networks.csv"

    dataset = pd.read_csv(data_path)

    # ============================================
    # Load Model
    # ============================================

    model_path = BASE_DIR / "models" / "employee_attrition_model.pkl"

    model = joblib.load(model_path)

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