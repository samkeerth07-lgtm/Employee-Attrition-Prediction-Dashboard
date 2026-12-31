from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.figure_factory as ff
import streamlit as st


def show_analytics():
    st.title("📊 Workforce Analytics")
    st.caption("Attrition Rates, Role Breakdowns, Distributions & Feature Correlations")

    BASE_DIR = Path(__file__).resolve().parent.parent
    data_path = BASE_DIR / "data" / "Palo Alto Networks.csv"
    df = pd.read_csv(data_path)
    df_plot = df.copy()
    df_plot["AttritionLabel"] = df_plot["Attrition"].map({0: "Stayed", 1: "Left"})

    total_employees = len(df)
    employees_left = int(df["Attrition"].sum())
    attrition_rate = (employees_left / total_employees) * 100
    overtime_attrition = df[df["OverTime"] == "Yes"]["Attrition"].mean() * 100

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("👥 Total Employees", f"{total_employees:,}")
    col2.metric("🚪 Employees Left", f"{employees_left:,}")
    col3.metric("📈 Overall Attrition Rate", f"{attrition_rate:.2f}%")
    col4.metric("⏱ OverTime Attrition Rate", f"{overtime_attrition:.2f}%")

    st.divider()

    c1, c2 = st.columns(2)
    with c1:
        dept_stats = (
            df.groupby("Department")
            .agg(Total=("Attrition", "count"), Left=("Attrition", "sum"))
            .reset_index()
        )
        dept_stats["Attrition Rate (%)"] = (dept_stats["Left"] / dept_stats["Total"] * 100).round(2)
        fig_dept = px.bar(
            dept_stats.sort_values("Attrition Rate (%)", ascending=False),
            x="Department",
            y="Attrition Rate (%)",
            text="Attrition Rate (%)",
            hover_data=["Total", "Left"],
            color="Department",
            title="Attrition Rate (%) by Department",
        )
        fig_dept.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        st.plotly_chart(fig_dept, use_container_width=True)

    with c2:
        ot_stats = (
            df.groupby("OverTime")
            .agg(Total=("Attrition", "count"), Left=("Attrition", "sum"))
            .reset_index()
        )
        ot_stats["Attrition Rate (%)"] = (ot_stats["Left"] / ot_stats["Total"] * 100).round(2)
        fig_ot = px.bar(
            ot_stats,
            x="OverTime",
            y="Attrition Rate (%)",
            text="Attrition Rate (%)",
            hover_data=["Total", "Left"],
            color="OverTime",
            color_discrete_map={"No": "#10b981", "Yes": "#ef4444"},
            title="Attrition Rate (%) by OverTime",
        )
        fig_ot.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        st.plotly_chart(fig_ot, use_container_width=True)

    st.subheader("👨‍💼 Attrition Rate & Headcount by Job Role")
    role_stats = (
        df.groupby("JobRole")
        .agg(Total=("Attrition", "count"), Left=("Attrition", "sum"))
        .reset_index()
    )
    role_stats["Attrition Rate (%)"] = (role_stats["Left"] / role_stats["Total"] * 100).round(2)
    role_chart = px.bar(
        role_stats.sort_values("Attrition Rate (%)", ascending=True),
        x="Attrition Rate (%)",
        y="JobRole",
        orientation="h",
        text="Attrition Rate (%)",
        hover_data=["Total", "Left"],
        color="Attrition Rate (%)",
        color_continuous_scale="Reds",
        title="Attrition Rate (%) by Job Role",
    )
    role_chart.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
    st.plotly_chart(role_chart, use_container_width=True)

    st.divider()

    d1, d2 = st.columns(2)
    with d1:
        age_chart = px.histogram(
            df_plot,
            x="Age",
            color="AttritionLabel",
            barmode="overlay",
            nbins=20,
            color_discrete_map={"Stayed": "#10b981", "Left": "#ef4444"},
            title="Age Distribution by Attrition",
        )
        st.plotly_chart(age_chart, use_container_width=True)

    with d2:
        income_chart = px.histogram(
            df_plot,
            x="MonthlyIncome",
            color="AttritionLabel",
            barmode="overlay",
            nbins=25,
            color_discrete_map={"Stayed": "#10b981", "Left": "#ef4444"},
            title="Monthly Income Distribution by Attrition",
        )
        st.plotly_chart(income_chart, use_container_width=True)

    st.divider()
    with st.expander("🔥 Numeric Feature Correlation Heatmap", expanded=False):
        numeric_df = df.drop(columns=["EmployeeID"]).select_dtypes(include=["int64", "float64"])
        corr = numeric_df.corr().round(2)
        heatmap = ff.create_annotated_heatmap(
            z=corr.values,
            x=list(corr.columns),
            y=list(corr.index),
            annotation_text=corr.values,
            colorscale="RdBu",
            showscale=True,
        )
        heatmap.update_layout(height=750)
        st.plotly_chart(heatmap, use_container_width=True)
