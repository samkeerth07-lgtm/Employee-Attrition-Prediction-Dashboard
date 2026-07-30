import streamlit as st
import pandas as pd
import joblib

# ============================================
# Employee Attrition Prediction Page
# ============================================

def show_prediction():

    st.title("👤 Employee Attrition Prediction")

    st.markdown("""
    Fill in the employee details below and click **Predict Attrition** to estimate
    the likelihood of the employee leaving the organization.
    """)

    # ============================================
    # Load Model Files
    # ============================================

    model = joblib.load(
        r"C:\Users\DELL\Desktop\Employee_Attrition_Project\models\employee_attrition_model.pkl"
    )

    scaler = joblib.load(
        r"C:\Users\DELL\Desktop\Employee_Attrition_Project\models\scaler.pkl"
    )

    label_encoders = joblib.load(
        r"C:\Users\DELL\Desktop\Employee_Attrition_Project\models\label_encoders.pkl"
    )

    feature_columns = joblib.load(
        r"C:\Users\DELL\Desktop\Employee_Attrition_Project\models\feature_columns.pkl"
    )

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

        categorical_columns = [
            "BusinessTravel",
            "Department",
            "EducationField",
            "Gender",
            "JobRole",
            "MaritalStatus",
            "OverTime"
        ]

        for col in categorical_columns:
            input_df[col] = label_encoders[col].transform(input_df[col])

        # Ensure the same feature order as training
        input_df = input_df[feature_columns].copy()

        # Transform the full feature set the scaler saw during fit
        input_df = pd.DataFrame(
            scaler.transform(input_df),
            columns=feature_columns
        )

        prediction = model.predict(input_df)[0]
        probability = model.predict_proba(input_df)[0][1]
        st.divider()

        st.subheader("Prediction Result")

        if prediction == 1:
            st.error("⚠ High Attrition Risk")
        else:
            st.success("✅ Low Attrition Risk")

        st.metric(
            "Attrition Probability",
            f"{probability * 100:.2f}%"
        )
        if probability >= 0.75:
            st.error("🔴 Very High Risk")

        elif probability >= 0.50:
            st.warning("🟠 Moderate Risk")

        else:
            st.success("🟢 Low Risk")

    