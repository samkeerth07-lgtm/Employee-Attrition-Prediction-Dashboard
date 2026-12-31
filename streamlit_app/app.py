import streamlit as st
from analytics import show_analytics
from explainability import show_explainability
from home import show_home
from prediction import show_prediction
from report import show_report

st.set_page_config(
    page_title="Employee Attrition Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
    }
    [data-testid="stMetric"] {
        background-color: rgba(128, 128, 128, 0.08);
        border: 1px solid rgba(128, 128, 128, 0.2);
        padding: 0.9rem 1rem;
        border-radius: 0.65rem;
        min-height: 108px;
        height: 100%;
    }
    .sidebar-brand {
        padding: 0.75rem 0.9rem;
        border-radius: 0.65rem;
        background: linear-gradient(135deg, rgba(37, 99, 235, 0.14), rgba(16, 185, 129, 0.10));
        border: 1px solid rgba(37, 99, 235, 0.25);
        margin-bottom: 1rem;
    }
    .sidebar-brand h3 {
        margin: 0 0 0.25rem 0;
        font-size: 1.05rem;
    }
    .sidebar-brand p {
        margin: 0;
        font-size: 0.82rem;
        opacity: 0.85;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.sidebar.markdown(
    """
    <div class="sidebar-brand">
        <h3>📊 HR Attrition Analytics</h3>
        <p>Leak-Free Logistic Regression &amp; Workforce Insights</p>
    </div>
    """,
    unsafe_allow_html=True,
)

page = st.sidebar.radio(
    "Navigation",
    [
        "🏠 Home",
        "👤 Employee Prediction",
        "📊 Analytics",
        "📈 Explainability",
        "📄 Model Report",
    ],
)

if page == "🏠 Home":
    show_home()
elif page == "👤 Employee Prediction":
    show_prediction()
elif page == "📊 Analytics":
    show_analytics()
elif page == "📈 Explainability":
    show_explainability()
elif page == "📄 Model Report":
    show_report()

st.sidebar.markdown("---")
st.sidebar.caption(
    "**Model:** OHE + StandardScaler Logistic Regression\n\n"
    "**Screening Threshold:** 36.5% (OOF CV F1-tuned)\n\n"
    "**Developed By:** M. Sai Samkeerth Reddy"
)
