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

* Single Employee Prediction & Calibrated Probability
* Local Risk Drivers (Per-Employee Log-Odds Contributions)
* Batch CSV Screening & Downloadable Risk Scores
* Validated Risk Classification (Low / Moderate / Very High)

### 📊 Analytics

* Attrition Rate (%) by Department, OverTime, and Job Role
* Age & Monthly Income Distributions by Attrition
* Numeric Feature Correlation Heatmap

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

1. **Stratified Train/Test Split (`80/20`, `random_state=42`)** *before* any preprocessing to prevent data leakage.
2. **One-Hot Encoding** (`OneHotEncoder(handle_unknown="ignore", drop="if_binary")`) for nominal categorical variables (`BusinessTravel`, `Department`, `EducationField`, `Gender`, `JobRole`, `MaritalStatus`, `OverTime`), avoiding artificial ordinality.
3. **Feature Scaling** (`StandardScaler`) fitted on training numerical features only inside a `ColumnTransformer` + `Pipeline`.
4. **Logistic Regression Training** (`max_iter=1000, random_state=42`) and 5-fold Stratified Cross-Validation on the training set.
5. **Imbalance, Calibration & Threshold Evaluation** (Precision, Recall, F1, ROC-AUC, PR-AUC, Confusion Matrix, Brier Score, and Risk Band validation).
6. **Pipeline Serialization** (`models/attrition_pipeline.pkl`) using Joblib and Streamlit Deployment.

---

## 📊 Model Evaluation & Reliability

### 1. Class Imbalance
* **Total Records:** 1,470 employees (`1,176` train / `294` held-out test)
* **Stayed (`0`):** 1,233 (**83.88%**)
* **Left (`1`):** 237 (**16.12%**)
* **Majority-Class Baseline Accuracy:** **83.88%** (0.00 recall on attrition)

Because of this ~5.2:1 class imbalance, accuracy alone is misleading; precision, recall, F1-score, ROC-AUC, and PR-AUC are reported below.

### 2. Held-Out Test Set Performance (`n = 294`, Threshold = `0.50`)

| Pipeline | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC | Brier Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **One-Hot + StandardScaler (Primary)** | 86.05% | 61.54% | 34.04% | 43.84% | **0.8109** | 0.5827 | **0.0995** |
| **One-Hot + StandardScaler (`class_weight='balanced'`)** | 75.17% | 34.88% | **63.83%** | 45.11% | 0.8019 | 0.5570 | 0.1563 |
| **Ordinal/Label + StandardScaler (Comparison)** | 87.41% | 69.23% | 38.30% | 49.32% | 0.8057 | 0.6094 | 0.0971 |

* **5-Fold Stratified CV (Primary OHE Pipeline, Training Set `n = 1,176`):**
  * Accuracy: `0.8895 ± 0.0178` | Precision: `0.7822 ± 0.0756` | Recall: `0.4316 ± 0.0921` | F1: `0.5534 ± 0.0934` | ROC-AUC: `0.8387 ± 0.0289` | PR-AUC: `0.6490 ± 0.0627`

* **Held-Out Test Confusion Matrix (Primary OHE Pipeline @ `0.50`):**
  * True Negatives (Stayed predicted Stayed): **237**
  * False Positives (Stayed predicted Left): **10**
  * False Negatives (Left predicted Stayed): **31**
  * True Positives (Left predicted Left): **16**

### 3. Probability Calibration & Risk Threshold Validation
* **Calibration (Primary OHE Pipeline):** Brier score = **0.0995** (vs. `0.1563` for `class_weight='balanced'`, which shifts predicted probabilities upward).
* **Threshold Sensitivity (Held-Out Test Set):**
  * `@ 0.3646` *(OOF CV F1-optimal screening threshold)*: Accuracy **85.37%**, Precision **55.26%**, Recall **44.68%**, F1 **49.41%** (`TN=230, FP=17, FN=26, TP=21`)
  * `@ 0.50`: Accuracy **86.05%**, Precision **61.54%**, Recall **34.04%**, F1 **43.84%** (`TN=237, FP=10, FN=31, TP=16`)
  * `@ 0.75`: Accuracy **86.73%**, Precision **100.00%**, Recall **17.02%**, F1 **29.09%** (`TN=247, FP=0, FN=39, TP=8`)
* **Observed Attrition by Risk Band (Test Set, `n = 294`):**
  * **Low Risk (`< 0.50`):** 268 employees, 31 left (**11.57%** observed vs **9.77%** mean predicted)
  * **Moderate Risk (`0.50 – 0.74`):** 18 employees, 8 left (**44.44%** observed vs **60.85%** mean predicted)
  * **Very High Risk (`>= 0.75`):** 8 employees, 8 left (**100.00%** observed vs **86.46%** mean predicted)

### 4. Explainability & Limitations
* Numeric coefficients reflect log-odds change per **1 standard deviation** increase; categorical coefficients reflect **one-hot indicator** effects.
* Top positive associations include `OverTime_Yes` (`+1.81`, OR `6.09x`), `JobRole_Laboratory Technician` (`+1.02`, OR `2.78x`), `JobRole_Sales Representative` (`+0.89`, OR `2.44x`), and `BusinessTravel_Travel_Frequently` (`+0.88`, OR `2.41x`).
* **Association ≠ Causation:** Model coefficients capture historical statistical associations and do not establish causal effects.

Reproduce training and evaluation locally:

```bash
python src/train_and_evaluate.py
```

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
│   └── attrition_pipeline.pkl
│
├── notebooks/
│   ├── EDA.ipynb
│   ├── EDA_final.ipynb
│   └── Employee_Attrition_Feature_Engineered.csv
│
├── reports/
│   └── evaluation_metrics.json
│
├── src/
│   └── train_and_evaluate.py
│
├── streamlit_app/
│   ├── app.py
│   ├── home.py
│   ├── prediction.py
│   ├── analytics.py
│   ├── explainability.py
│   └── report.py
│
├── tests/
│   └── test_pipeline.py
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

## ▶️ Run the Application & Tests

Run the Streamlit dashboard:

```bash
streamlit run streamlit_app/app.py
```

Run the automated test suite:

```bash
pytest -v
```

---

## 📊 Dataset

The project uses the **Palo Alto Networks** employee attrition dataset ([`data/Palo Alto Networks.csv`](data/Palo%20Alto%20Networks.csv)), containing **1,470 employee records** and **32 columns** covering demographic, organizational, compensation, and satisfaction attributes.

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
