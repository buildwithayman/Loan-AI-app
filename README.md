# 💳 LoanIQ – AI Smart Loan Approval Predictor

<p align="center">
  <h2 align="center">🚀 AI-Powered Loan Approval Prediction System</h2>
  <p align="center">
    An end-to-end Machine Learning application that predicts loan approval using Logistic Regression with an interactive Streamlit dashboard.
  </p>
</p>

---

## 📌 Overview

LoanIQ is a Machine Learning-based web application that predicts whether a loan application is likely to be **Approved** or **Rejected** based on applicant details.

The project combines data preprocessing, feature scaling, machine learning, and deployment into a clean and interactive user interface.

Unlike traditional prediction systems, LoanIQ provides probability-based insights including approval confidence, rejection risk, and household income summary.

---

## ✨ Features

- 🤖 AI-Powered Loan Approval Prediction
- 📊 Approval Confidence Score
- ⚠️ Rejection Risk Analysis
- 💰 Household Income Calculation
- 🎯 Modern Glassmorphism User Interface
- ⚡ Real-Time Predictions
- 📈 Probability-Based Results
- 📦 Pre-trained Logistic Regression Model
- 🧠 Feature Scaling using StandardScaler
- 💻 Interactive Streamlit Application

---

# 🖥️ Application Preview

> ### Home Screen

<p align="center">
<img src="images/home.png" width="900">
</p>

> ### Prediction Result

<p align="center">
<img src="images/result.png" width="900">
</p>

*(Replace these images with your own screenshots.)*

---

# 🛠 Tech Stack

| Category | Technologies |
|-----------|-------------|
| Programming Language | Python |
| Machine Learning | Scikit-learn |
| Model | Logistic Regression |
| Data Analysis | Pandas, NumPy |
| Feature Scaling | StandardScaler |
| Model Serialization | Pickle |
| Frontend | Streamlit |
| Deployment | Streamlit Cloud |

---

# 📊 Machine Learning Workflow

```
Dataset
     │
     ▼
Data Cleaning
     │
     ▼
Feature Encoding
     │
     ▼
Feature Scaling
(StandardScaler)
     │
     ▼
Train Logistic Regression
     │
     ▼
Evaluate Model
     │
     ▼
Save Model (.pkl)
     │
     ▼
Deploy with Streamlit
```

---

# 📥 Input Features

The model predicts loan approval using the following applicant information:

| Feature |
|----------|
| Gender |
| Marital Status |
| Dependents |
| Education |
| Self Employed |
| Applicant Income |
| Coapplicant Income |
| Loan Amount |
| Loan Amount Term |
| Credit History |
| Property Area |

---

# 📤 Prediction Output

The application provides:

- ✅ Loan Approval Status
- 📈 Approval Confidence
- 📉 Rejection Risk
- 💰 Household Income Summary

---

# 📈 Model Performance

| Metric | Value |
|---------|-------|
| Algorithm | Logistic Regression |
| Training Accuracy | **82.08%** |
| Testing Accuracy | **78.86%** |

---

# 📂 Project Structure

```
LoanIQ/
│
├── app.py
├── logistic_model.pkl
├── scaler.pkl
├── requirements.txt
├── README.md
│
├── images/
│   ├── home.png
│   └── result.png
│
└── assets/
```

---

# 🚀 Installation

### Clone Repository

```bash
git clone https://github.com/yourusername/LoanIQ.git
```

### Navigate to Project

```bash
cd LoanIQ
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Run Application

```bash
streamlit run app.py
```

---

# 🎯 Business Problem

Financial institutions receive thousands of loan applications every day.

Manual loan evaluation is:

- Time-consuming
- Prone to human bias
- Difficult to scale

LoanIQ automates the preliminary loan approval process using Machine Learning, helping reduce manual effort while providing fast and consistent predictions.

---

# 📚 What I Learned

Through this project, I gained hands-on experience in:

- Machine Learning Classification
- Logistic Regression
- Data Preprocessing
- Feature Scaling
- Model Serialization
- Probability Prediction
- Streamlit Deployment
- UI Design for ML Applications

---

# 🔮 Future Improvements

- Random Forest Implementation
- XGBoost Comparison
- Hyperparameter Tuning
- SHAP Explainability
- Loan Approval Report (PDF)
- FastAPI Backend
- Database Integration
- Docker Deployment
- Cloud Deployment
- User Authentication

---

# 📦 Requirements

```
streamlit
numpy
pandas
scikit-learn
joblib
```

---

# 🤝 Connect With Me

### 👨‍💻 Ayman Khan

📧 Email: your-aymankhan3496@gmail.com

💼 LinkedIn:
https://www.linkedin.com/in/mohdaymankhan/

💻 GitHub:
https://github.com/buildwithayman

---

# ⭐ Support

If you found this project helpful, consider giving it a ⭐ on GitHub.

It motivates me to build more real-world Machine Learning and AI projects.

---

<p align="center">

### 🚀 Turning Data into Intelligent Decisions with Machine Learning

</p>
