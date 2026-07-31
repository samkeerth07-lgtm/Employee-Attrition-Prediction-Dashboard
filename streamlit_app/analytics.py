import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.figure_factory as ff
from pathlib import Path

def show_analytics():

    st.title("📊 Analytics Dashboard")

    # ============================================
    # Base Directory
    # ============================================

    BASE_DIR = Path(__file__).resolve().parent.parent

    # ============================================
    # Load Dataset
    # ============================================

    data_path = BASE_DIR / "data" / "Palo Alto Networks.csv"

    df = pd.read_csv(data_path)

    st.success("Dataset Loaded Successfully!")

    st.write("Dataset Shape:", df.shape)

    st.dataframe(df.head())
    # -----------------------------
# KPI Cards
# -----------------------------

    total_employees = len(df)

    employees_left = df["Attrition"].sum()

    attrition_rate = (employees_left / total_employees) * 100

    average_income = df["MonthlyIncome"].mean()

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            "👥 Total Employees",
            total_employees
        )

    with col2:
        st.metric(
            "🚪 Employees Left",
            employees_left
        )

    with col3:
        st.metric(
            "📈 Attrition Rate",
            f"{attrition_rate:.2f}%"
        )

    with col4:
        st.metric(
            "💰 Avg Monthly Income",
            f"₹{average_income:,.0f}"
        )

    st.divider()
    st.subheader("🏢 Employees by Department")

    department = (
        df["Department"]
        .value_counts()
        .reset_index()
    )

    department.columns = [
        "Department",
        "Employees"
    ]

    fig = px.bar(
        department,
        x="Department",
        y="Employees",
        text="Employees",
        title="Department-wise Employee Count"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )
    st.subheader("📌 Attrition Distribution")

    pie = px.pie(
        df,
    names="Attrition",
    title="Employee Attrition",
    color="Attrition"
)

    st.plotly_chart(
        pie,
        use_container_width=True
    )
    st.divider()

    st.subheader("🏢 Attrition by Department")

    dept_attrition = (
        df.groupby("Department")["Attrition"]
    .sum()
    .reset_index()
    )

    dept_chart = px.bar(
        dept_attrition,
        x="Department",
        y="Attrition",
        text="Attrition",
        color="Department",
        title="Employees Left by Department"
    )

    st.plotly_chart(
        dept_chart,
        use_container_width=True
    )
    st.divider()

    st.subheader("👨‍💼 Attrition by Job Role")

    job_attrition = (
        df.groupby("JobRole")["Attrition"]
        .sum()
        .reset_index()
    )

    job_chart = px.bar(
        job_attrition,
        x="JobRole",
        y="Attrition",
        color="JobRole",
        text="Attrition",
        title="Attrition by Job Role"
    )

    st.plotly_chart(
        job_chart,
        use_container_width=True
    )
    st.divider()

    st.subheader("👥 Employee Age Distribution")

    age_chart = px.histogram(
        df,
        x="Age",
        nbins=20,
        title="Age Distribution"
    )

    st.plotly_chart(
        age_chart,
        use_container_width=True
    )
    st.divider()

    st.subheader("💰 Monthly Income Distribution")

    income_chart = px.histogram(
        df,
        x="MonthlyIncome",
        nbins=25,
        title="Monthly Income Distribution"
    )

    st.plotly_chart(
        income_chart,
        use_container_width=True
    )
    st.divider()

    st.subheader("🔥 Feature Correlation Heatmap")

    numeric_df = df.select_dtypes(include=["int64", "float64"])

    corr = numeric_df.corr().round(2)

    heatmap = ff.create_annotated_heatmap(
        z=corr.values,
        x=list(corr.columns),
        y=list(corr.index),
        annotation_text=corr.values,
        showscale=True
    )

    st.plotly_chart(
        heatmap,
        use_container_width=True
    ) 