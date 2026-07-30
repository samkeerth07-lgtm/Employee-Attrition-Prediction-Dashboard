# 🚀 Employee Attrition Prediction Dashboard

An AI-powered **Employee Attrition Prediction Dashboard** built using **Machine Learning** and **Streamlit** to help HR professionals identify employees who are at risk of leaving an organization. The application combines predictive analytics, interactive visualizations, and explainable AI to support data-driven workforce management.

---

## 📌 Project Overview

Employee attrition is one of the biggest challenges faced by organizations. Losing experienced employees increases recruitment costs, training expenses, and impacts productivity.

This project leverages a **Logistic Regression Machine Learning model** to predict employee attrition based on employee demographics, job-related information, and workplace satisfaction metrics. The dashboard provides an intuitive interface for HR teams to analyze workforce data, understand prediction factors, and make informed retention decisions.

---

## ✨ Features

* 🏠 Interactive Home Dashboard
* 👤 Employee Attrition Prediction
* 📊 Workforce Analytics
* 📈 Feature Importance (Model Explainability)
* 📄 Model Report & Dataset Summary
* 📉 Interactive Charts and Visualizations
* ⚠ Risk Level Classification
* 📋 Employee Dataset Preview
* 🎯 User-friendly Streamlit Interface

---

## 🖥️ Dashboard Pages

### 🏠 Home

* Employee Overview
* KPI Cards
* Department-wise Employee Distribution
* Attrition Overview
* Employee Dataset Preview

### 👤 Employee Prediction

* Manual Employee Data Entry
* Attrition Prediction
* Attrition Probability
* Risk Classification (Low / Moderate / High)

### 📊 Analytics

* Department-wise Employee Count
* Attrition Distribution
* Attrition by Department
* Attrition by Job Role
* Age Distribution
* Monthly Income Distribution
* Correlation Heatmap

### 📈 Explainability

* Logistic Regression Feature Importance
* Top Features Affecting Attrition
* Human-readable Model Explanation

### 📄 Report

* Dataset Summary
* Model Information
* Dataset Download
* Project Overview

---

## 🤖 Machine Learning Workflow

1. Data Preprocessing
2. Label Encoding
3. Feature Scaling (StandardScaler)
4. Logistic Regression Model Training
5. Model Evaluation
6. Model Serialization using Joblib
7. Streamlit Deployment

---

## 🛠️ Tech Stack

### Programming Language

* Python

### Machine Learning

* Scikit-learn

### Data Processing

* Pandas
* NumPy

### Visualization

* Plotly
* Matplotlib

### Web Framework

* Streamlit

### Model Serialization

* Joblib

---

## 📂 Project Structure

```text
Employee_Attrition_Project/
│
├── data/
│   └── Palo Alto Networks.csv
│
├── models/
│   ├── employee_attrition_model.pkl
│   ├── scaler.pkl
│   ├── label_encoders.pkl
│   └── feature_columns.pkl
│
├── notebooks/
│   └── Employee_Attrition_Model.ipynb
│
├── streamlit_app/
│   ├── app.py
│   ├── home.py
│   ├── prediction.py
│   ├── analytics.py
│   ├── explainability.py
│   └── report.py
│
├── requirements.txt
└── README.md
```

---

## ⚙️ Installation

Clone the repository:

```bash
git clone https://github.com/samkeerth07-lgtm/Employee-Attrition-Prediction-Dashboard.git
```

Navigate to the project directory:

```bash
cd Employee-Attrition-Prediction-Dashboard
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

---

## ▶️ Run the Application

```bash
streamlit run streamlit_app/app.py
```

The application will launch in your default web browser.

---

## 📊 Dataset

The project uses an employee attrition dataset containing employee demographic, organizational, and performance-related information.

Key attributes include:

* Age
* Business Travel
* Department
* Job Role
* Monthly Income
* Job Satisfaction
* Work Life Balance
* OverTime
* Years at Company
* Performance Rating
* Attrition

---

## 🎯 Business Impact

This dashboard enables HR professionals to:

* Predict employee attrition risk.
* Identify key factors influencing employee turnover.
* Analyze workforce trends.
* Improve employee retention strategies.
* Support evidence-based HR decision-making.

---

## 🚀 Future Enhancements

* User Authentication
* Database Integration
* Real-time Employee Records
* SHAP-Based Explainability
* Email Notifications
* Cloud Deployment
* Multiple Machine Learning Models
* Employee Recommendation System

---

## 👨‍💻 Author

**M. Sai Samkeerth Reddy**

B.Tech – Artificial Intelligence & Data Science

GitHub: https://github.com/samkeerth07-lgtm

---

## ⭐ Support

If you found this project useful, consider giving the repository a ⭐ on GitHub.
