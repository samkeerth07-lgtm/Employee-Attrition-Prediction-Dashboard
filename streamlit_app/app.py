import streamlit as st
from analytics import show_analytics
from home import show_home
from prediction import show_prediction
from explainability import show_explainability
from report import show_report

st.set_page_config(
    page_title="Employee Attrition Dashboard",
    page_icon="📊",
    layout="wide"
)

st.sidebar.title("Employee Attrition Dashboard")

page = st.sidebar.radio(
    "Navigation",
    [
        "🏠 Home",
        "👤 Employee Prediction",
        "📊 Analytics",
        "📈 Explainability",
        "📄 Report"
    ]
)

if page == "🏠 Home":
    show_home()

elif page == "👤 Employee Prediction":
    show_prediction()

elif page == "📊 Analytics":
    show_analytics()

elif page == "📈 Explainability":
    show_explainability()

elif page == "📄 Report":
    show_report()