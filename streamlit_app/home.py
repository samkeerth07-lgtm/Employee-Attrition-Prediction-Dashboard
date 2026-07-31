import streamlit as st
import pandas as pd
import joblib
import plotly.express as px
from pathlib import Path

# ----------------------------
# Home Page Function
# ----------------------------
def show_home():

    # Base directory
    BASE_DIR = Path(__file__).resolve().parent.parent

    # Load Dataset
    data_path = BASE_DIR / "data" / "Palo Alto Networks.csv"
    df = pd.read_csv(data_path)

    # Load Model
    model_path = BASE_DIR / "models" / "employee_attrition_model.pkl"
    model = joblib.load(model_path)

    # Your remaining code starts here...
    st.title("🏠 HR Attrition Dashboard")

    # ----------------------------
    # Page Title
    # ----------------------------
    st.title("🏠 HR Attrition Dashboard")
    st.caption(
    "AI-Powered Employee Attrition Prediction & Workforce Analytics"
)

    st.markdown("""
    Welcome to the **Employee Attrition Prediction Dashboard**.

    This dashboard provides HR teams with insights into employee attrition,
    workforce statistics, and department-level analytics.
    """)

    st.markdown("---")

    # ----------------------------
    # KPI Cards
    # ----------------------------
    total_employees = len(df)

    employees_left = df["Attrition"].sum()

    attrition_rate = (employees_left / total_employees) * 100

    avg_salary = df["MonthlyIncome"].mean()

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "👥 Total Employees",
        total_employees
    )

    col2.metric(
        "🚪 Employees Left",
        employees_left
    )

    col3.metric(
        "📈 Attrition Rate",
        f"{attrition_rate:.2f}%"
    )

    col4.metric(
        "💰 Avg Monthly Income",
        f"₹{avg_salary:,.0f}"
    )

    st.markdown("---")

    # ----------------------------
    # Charts
    # ----------------------------
    left_col, right_col = st.columns(2)

    with left_col:

        st.subheader("Employee Attrition")

        pie = px.pie(
            df,
            names="Attrition",
            title="Attrition Distribution",
            color="Attrition",
            color_discrete_sequence=["green", "red"]
        )

        st.plotly_chart(
            pie,
            use_container_width=True
        )

    with right_col:

        st.subheader("Department-wise Employees")

        dept = (
            df["Department"]
            .value_counts()
            .reset_index()
        )

        dept.columns = [
            "Department",
            "Employees"
        ]

        fig = px.bar(
            dept,
            x="Department",
            y="Employees",
            text="Employees",
            title="Employees by Department"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    st.markdown("---")

    # ----------------------------
    # Dataset Preview
    # ----------------------------
    st.subheader("Employee Dataset")

    st.dataframe(
        df,
        use_container_width=True
    )

    st.markdown("---")

    # ----------------------------
    # Summary
    # ----------------------------
    st.subheader("Dashboard Summary")

    st.info(
        """
        This dashboard provides a high-level overview of the employee dataset.

        Use the navigation panel on the left to:

        • Predict employee attrition

        • Explore workforce analytics

        • Understand model explainability

        • Download reports
        """
    )
    st.divider()

st.subheader("📌 About This Dashboard")

st.write("""
This Employee Attrition Dashboard uses Machine Learning to predict
whether an employee is likely to leave the organization.

The dashboard helps HR professionals:

- 👥 Monitor workforce statistics
- 📈 Predict employee attrition
- 📊 Analyze employee trends
- 📉 Understand factors influencing attrition
- 📄 Generate insights for decision making
""")