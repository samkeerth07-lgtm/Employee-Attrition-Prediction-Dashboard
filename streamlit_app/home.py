from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st


def show_home():
    BASE_DIR = Path(__file__).resolve().parent.parent
    data_path = BASE_DIR / "data" / "Palo Alto Networks.csv"

    df = pd.read_csv(data_path)
    df_display = df.copy()
    df_display["AttritionLabel"] = df_display["Attrition"].map({0: "Stayed", 1: "Left"})

    st.title("🏠 HR Attrition Dashboard")
    st.caption("Workforce Overview, Calibrated Attrition Risk & Model Transparency")

    total_employees = len(df)
    employees_left = int(df["Attrition"].sum())
    attrition_rate = (employees_left / total_employees) * 100
    avg_salary = df["MonthlyIncome"].mean()

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("👥 Total Employees", f"{total_employees:,}")
    col2.metric("🚪 Employees Left", f"{employees_left:,}")
    col3.metric("📈 Attrition Rate", f"{attrition_rate:.2f}%")
    col4.metric("💰 Avg Monthly Income", f"₹{avg_salary:,.0f}")

    st.divider()

    left_col, right_col = st.columns(2)

    with left_col:
        st.subheader("Attrition Distribution")
        pie = px.pie(
            df_display,
            names="AttritionLabel",
            title="Stayed vs. Left (Class Imbalance)",
            color="AttritionLabel",
            color_discrete_map={"Stayed": "#10b981", "Left": "#ef4444"},
            hole=0.45,
        )
        pie.update_traces(textposition="inside", textinfo="percent+label")
        st.plotly_chart(pie, use_container_width=True)

    with right_col:
        st.subheader("Workforce by Department")
        dept = (
            df_display.groupby(["Department", "AttritionLabel"])
            .size()
            .reset_index(name="Employees")
        )
        fig = px.bar(
            dept,
            x="Department",
            y="Employees",
            color="AttritionLabel",
            barmode="stack",
            color_discrete_map={"Stayed": "#10b981", "Left": "#ef4444"},
            title="Department Headcount & Attrition",
        )
        st.plotly_chart(fig, use_container_width=True)

    st.divider()
    st.subheader("Employee Dataset Preview")

    filter_col1, filter_col2 = st.columns(2)
    with filter_col1:
        dept_filter = st.multiselect(
            "Filter by Department",
            options=sorted(df["Department"].unique()),
            default=sorted(df["Department"].unique()),
        )
    with filter_col2:
        attr_filter = st.multiselect(
            "Filter by Attrition",
            options=["Stayed", "Left"],
            default=["Stayed", "Left"],
        )

    filtered_df = df_display[
        df_display["Department"].isin(dept_filter)
        & df_display["AttritionLabel"].isin(attr_filter)
    ].drop(columns=["AttritionLabel"])

    st.caption(f"Showing {len(filtered_df):,} of {total_employees:,} employee records")
    st.dataframe(filtered_df, use_container_width=True, height=340)
