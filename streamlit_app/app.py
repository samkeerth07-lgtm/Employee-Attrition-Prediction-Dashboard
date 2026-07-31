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

st.sidebar.image(
    "https://img.icons8.com/color/96/conference-call.png",
    width=90
)

st.sidebar.title("HR Analytics Dashboard")

st.sidebar.markdown("---")

st.sidebar.write("### Navigation")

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
st.sidebar.markdown("---")

st.sidebar.success(
    """
    **Employee Attrition Dashboard**

    Version : 1.0

    Developed By

    **M. Sai Samkeerth Reddy**
    """
)