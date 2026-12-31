import streamlit as st
import numpy as np
import pandas as pd
import plotly.express as px
import joblib
from pathlib import Path

CATEGORICAL_COLUMNS = [
    "BusinessTravel",
    "Department",
    "EducationField",
    "Gender",
    "JobRole",
    "MaritalStatus",
    "OverTime",
]
SCREENING_THRESHOLD = 0.3646


def _classify_risk(prob: float) -> str:
    if prob >= 0.75:
        return "Very High Risk"
    if prob >= SCREENING_THRESHOLD:
        return "Moderate Risk"
    return "Low Risk"


def _compute_local_drivers(pipeline, input_df: pd.DataFrame, top_n: int = 8) -> pd.DataFrame:
    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]

    num_features = list(preprocessor.transformers_[0][2])
    cat_transformer = preprocessor.named_transformers_["cat"]
    ohe = cat_transformer.named_steps["ohe"] if hasattr(cat_transformer, "named_steps") else cat_transformer
    cat_features = list(ohe.get_feature_names_out(CATEGORICAL_COLUMNS))
    all_features = num_features + cat_features

    transformed = preprocessor.transform(input_df)[0]
    contributions = transformed * classifier.coef_[0]

    contrib_df = pd.DataFrame({
        "Feature": all_features,
        "Contribution (Log-Odds)": contributions,
        "Abs Contribution": np.abs(contributions),
    })
    # Filter to active/non-zero contributions so one-hot 0s don't clutter the chart
    contrib_df = contrib_df[contrib_df["Abs Contribution"] > 1e-6]
    return contrib_df.sort_values("Abs Contribution", ascending=False).head(top_n)


def show_prediction():

    st.title("👤 Employee Attrition Prediction")

    st.markdown("""
    Estimate attrition risk for an individual employee (with local risk drivers) or upload a CSV for batch HR screening.
    """)

    # ============================================
    # Load Leak-Free Pipeline
    # ============================================

    BASE_DIR = Path(__file__).resolve().parent.parent

    pipeline = joblib.load(
        BASE_DIR / "models" / "attrition_pipeline.pkl"
    )

    tab_single, tab_batch = st.tabs(["👤 Single Employee Prediction", "📂 Batch CSV Screening"])

    with tab_batch:
        st.subheader("Batch Attrition Risk Screening")
        st.caption(
            "Upload a CSV with employee records (matching the dataset schema; `EmployeeID` and `Attrition` are optional). "
            "Missing values are handled automatically by the pipeline's median/mode imputers."
        )
        uploaded = st.file_uploader("Upload Employee CSV", type=["csv"])
        if uploaded is not None:
            batch_df = pd.read_csv(uploaded)
            feature_df = batch_df.drop(columns=[c for c in ["EmployeeID", "Attrition"] if c in batch_df.columns])
            probs = pipeline.predict_proba(feature_df)[:, 1]
            result_df = batch_df.copy()
            result_df["Attrition_Probability"] = np.round(probs, 4)
            result_df["Risk_Category"] = [_classify_risk(p) for p in probs]
            result_df["Above_Screening_Threshold"] = probs >= SCREENING_THRESHOLD

            c1, c2, c3 = st.columns(3)
            c1.metric("Records Scored", len(result_df))
            c2.metric("Elevated Risk (>= 36.5%)", int((probs >= SCREENING_THRESHOLD).sum()))
            c3.metric("Very High Risk (>= 75%)", int((probs >= 0.75).sum()))

            st.dataframe(result_df.sort_values("Attrition_Probability", ascending=False), use_container_width=True)
            st.download_button(
                "📥 Download Scored CSV",
                result_df.to_csv(index=False),
                file_name="attrition_risk_scores.csv",
                mime="text/csv",
            )

    with tab_single:

        # Continue with the rest of your Streamlit widgets...

        st.divider()

        st.subheader("Employee Information")

        col1, col2 = st.columns(2)

        with col1:

            age = st.number_input(
                "Age",
                min_value=18,
                max_value=65,
                value=30
            )

            gender = st.selectbox(
                "Gender",
                ["Male", "Female"]
            )

            department = st.selectbox(
                "Department",
                ["Sales", "Research & Development", "Human Resources"]
            )

            job_role = st.selectbox(
                "Job Role",
                [
                    "Sales Executive",
                    "Research Scientist",
                    "Laboratory Technician",
                    "Manufacturing Director",
                    "Healthcare Representative",
                    "Manager",
                    "Sales Representative",
                    "Research Director",
                    "Human Resources"
                ]
            )

            education = st.slider(
                "Education",
                1,
                5,
                3
            )

            education_field = st.selectbox(
                "Education Field",
                [
                    "Life Sciences",
                    "Medical",
                    "Marketing",
                    "Technical Degree",
                    "Human Resources",
                    "Other"
                ]
            )

            business_travel = st.selectbox(
                "Business Travel",
                [
                    "Non-Travel",
                    "Travel_Rarely",
                    "Travel_Frequently"
                ]
            )

            marital_status = st.selectbox(
                "Marital Status",
                [
                    "Single",
                    "Married",
                    "Divorced"
                ]
            )

            overtime = st.selectbox(
                "OverTime",
                [
                    "Yes",
                    "No"
                ]
            )

        with col2:

            monthly_income = st.number_input(
                "Monthly Income",
                min_value=1000,
                max_value=50000,
                value=12000
            )

            daily_rate = st.number_input(
                "Daily Rate",
                value=800
            )

            distance = st.number_input(
                "Distance From Home",
                value=5
            )

            environment = st.slider(
                "Environment Satisfaction",
                1,
                4,
                3
            )

            hourly_rate = st.number_input(
                "Hourly Rate",
                value=60
            )

            job_involvement = st.slider(
                "Job Involvement",
                1,
                4,
                3
            )

            job_level = st.slider(
                "Job Level",
                1,
                5,
                2
            )

            job_satisfaction = st.slider(
                "Job Satisfaction",
                1,
                4,
                3
            )

            monthly_rate = st.number_input(
                "Monthly Rate",
                value=15000
            )

        st.divider()

        st.subheader("Work Experience")

        col3, col4 = st.columns(2)

        with col3:

            num_companies = st.number_input(
                "Number of Companies Worked",
                value=2
            )

            salary_hike = st.number_input(
                "Percent Salary Hike",
                value=15
            )

            performance = st.slider(
                "Performance Rating",
                1,
                4,
                3
            )

            relationship = st.slider(
                "Relationship Satisfaction",
                1,
                4,
                3
            )

            stock_option = st.slider(
                "Stock Option Level",
                0,
                3,
                1
            )

            total_working = st.number_input(
                "Total Working Years",
                value=8
            )

        with col4:

            training = st.number_input(
                "Training Times Last Year",
                value=2
            )

            work_life = st.slider(
                "Work Life Balance",
                1,
                4,
                3
            )

            years_company = st.number_input(
                "Years At Company",
                value=5
            )

            years_role = st.number_input(
                "Years In Current Role",
                value=3
            )

            years_promotion = st.number_input(
                "Years Since Last Promotion",
                value=1
            )

            years_manager = st.number_input(
                "Years With Current Manager",
                value=3
            )

        st.divider()

        predict = st.button(
            "🔍 Predict Attrition"
        )
            # ============================================
        # Prediction
        # ============================================

        if predict:

            input_df = pd.DataFrame({
                "Age": [age],
                "BusinessTravel": [business_travel],
                "DailyRate": [daily_rate],
                "Department": [department],
                "DistanceFromHome": [distance],
                "Education": [education],
                "EducationField": [education_field],
                "EnvironmentSatisfaction": [environment],
                "Gender": [gender],
                "HourlyRate": [hourly_rate],
                "JobInvolvement": [job_involvement],
                "JobLevel": [job_level],
                "JobRole": [job_role],
                "JobSatisfaction": [job_satisfaction],
                "MaritalStatus": [marital_status],
                "MonthlyIncome": [monthly_income],
                "MonthlyRate": [monthly_rate],
                "NumCompaniesWorked": [num_companies],
                "OverTime": [overtime],
                "PercentSalaryHike": [salary_hike],
                "PerformanceRating": [performance],
                "RelationshipSatisfaction": [relationship],
                "StockOptionLevel": [stock_option],
                "TotalWorkingYears": [total_working],
                "TrainingTimesLastYear": [training],
                "WorkLifeBalance": [work_life],
                "YearsAtCompany": [years_company],
                "YearsInCurrentRole": [years_role],
                "YearsSinceLastPromotion": [years_promotion],
                "YearsWithCurrManager": [years_manager]
            })

            probability = float(pipeline.predict_proba(input_df)[0][1])
            # Screening threshold (0.3646) selected via out-of-fold CV F1 optimization
            # on the imbalanced training set (16.12% attrition base rate).
            screening_threshold = 0.3646
            prediction = int(probability >= screening_threshold)

            st.divider()

            st.subheader("Prediction Result")

            if prediction == 1:
                st.error("⚠ Elevated Attrition Risk (Above Screening Threshold)")
            else:
                st.success("✅ Low Attrition Risk (Below Screening Threshold)")

            st.metric(
                "Calibrated Attrition Probability",
                f"{probability * 100:.2f}%"
            )
            st.progress(min(max(probability, 0.0), 1.0))

            if probability >= 0.75:
                st.error("🔴 Very High Risk (>= 75%)")
            elif probability >= screening_threshold:
                st.warning(f"🟠 Moderate Risk ({screening_threshold * 100:.1f}% – 74.9%)")
            else:
                st.success(f"🟢 Low Risk (< {screening_threshold * 100:.1f}%)")

            st.caption(
                "Probabilities come from a leak-free One-Hot + StandardScaler Logistic Regression "
                "pipeline (test Brier score: 0.0995). Screening threshold (36.5%) is tuned via "
                "5-fold CV on training data to account for the 16.1% attrition base rate."
            )

            st.subheader("Top Local Risk Drivers for This Employee")
            local_df = _compute_local_drivers(pipeline, input_df, top_n=8).sort_values("Contribution (Log-Odds)")
            local_df["Direction"] = np.where(
                local_df["Contribution (Log-Odds)"] >= 0,
                "Increases Risk",
                "Decreases Risk",
            )
            fig_local = px.bar(
                local_df,
                x="Contribution (Log-Odds)",
                y="Feature",
                color="Direction",
                color_discrete_map={"Increases Risk": "#ef4444", "Decreases Risk": "#10b981"},
                orientation="h",
                title="Individual Prediction Drivers (Log-Odds Contribution)",
            )
            st.plotly_chart(fig_local, use_container_width=True)
            st.caption("Note: Local contributions reflect statistical associations in historical data, not causation.")

    