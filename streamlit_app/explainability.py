import streamlit as st
import pandas as pd
import plotly.express as px
import joblib
from pathlib import Path

def show_explainability():

    st.title("📈 Model Explainability")

    # ============================================
    # Base Directory
    # ============================================

    BASE_DIR = Path(__file__).resolve().parent.parent

    # ============================================
    # Load Model
    # ============================================

    model = joblib.load(
        BASE_DIR / "models" / "employee_attrition_model.pkl"
    )

    # ============================================
    # Load Feature Columns
    # ============================================

    feature_columns = joblib.load(
        BASE_DIR / "models" / "feature_columns.pkl"
    )

    st.success("Model Loaded Successfully!")
    feature_path = (
    Path(__file__).resolve().parent.parent
    / "models"
    / "feature_columns.pkl"
)

    feature_columns = joblib.load(feature_path)

    importance = model.coef_[0]
    import pandas as pd

    importance_df = pd.DataFrame({

    "Feature": feature_columns,

    "Importance": importance

})

    importance_df["Absolute"] = importance_df["Importance"].abs()

    importance_df = importance_df.sort_values(

    by="Absolute",

    ascending=False
    )
    st.subheader("Feature Importance")

    st.dataframe(
        importance_df,
        use_container_width=True
    )
    fig = px.bar(

    importance_df.head(10),

    x="Importance",

    y="Feature",

    orientation="h",

    title="Top 10 Most Important Features"

)

    st.plotly_chart(

        fig,

        use_container_width=True

    )
    st.divider()

st.subheader("How to Interpret")

st.info("""

The model predicts whether an employee is likely to leave the organization.

• Positive importance → increases attrition risk.

• Negative importance → decreases attrition risk.

The larger the absolute value, the greater the influence on the prediction.

HR teams can use these insights to identify key factors affecting employee retention.

""")