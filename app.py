import streamlit as st
import joblib
import numpy as np
import pandas as pd

# ---------------------------------------------------------
# PAGE CONFIG
# ---------------------------------------------------------
st.set_page_config(
    page_title="LoanIQ | Smart Loan Approval Predictor",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ---------------------------------------------------------
# LOAD MODEL & SCALER
# ---------------------------------------------------------
@st.cache_resource
def load_artifacts():
    model = joblib.load("logistic_model.pkl")
    scaler = joblib.load("scaler.pkl")
    return model, scaler

model, scaler = load_artifacts()

FEATURE_ORDER = [
    'Dependents', 'ApplicantIncome', 'CoapplicantIncome', 'LoanAmount',
    'Loan_Amount_Term', 'Credit_History', 'Total_income',
    'Gender_Female', 'Gender_Male', 'Married_No', 'Married_Yes',
    'Education_Graduate', 'Education_Not Graduate',
    'Self_Employed_No', 'Self_Employed_Yes',
    'Property_Area_Rural', 'Property_Area_Semiurban', 'Property_Area_Urban'
]

# ---------------------------------------------------------
# GLOBAL CSS — GLASSMORPHISM / PROFESSIONAL THEME
# ---------------------------------------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700&family=Inter:wght@300;400;500;600;700&display=swap');

/* ---------- reset streamlit chrome ---------- */
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
header {visibility: hidden;}
div[data-testid="stToolbar"] {visibility: hidden;}
div[data-testid="stDecoration"] {visibility: hidden;}
div.block-container {
    padding-top: 1.2rem;
    padding-bottom: 1.5rem;
    max-width: 1180px;
}
[data-testid="stAppViewContainer"] {
    background: radial-gradient(circle at 15% 15%, #1b2a4a 0%, #0d1526 38%, #05070f 100%);
    background-attachment: fixed;
}
[data-testid="stHeader"] { background: transparent; }

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
    color: #e9edf5;
}

/* floating gradient orbs for depth */
[data-testid="stAppViewContainer"]::before {
    content: "";
    position: fixed;
    top: -120px; right: -120px;
    width: 420px; height: 420px;
    background: radial-gradient(circle, rgba(99,102,241,0.35) 0%, rgba(99,102,241,0) 70%);
    filter: blur(10px);
    pointer-events: none;
    z-index: 0;
}
[data-testid="stAppViewContainer"]::after {
    content: "";
    position: fixed;
    bottom: -150px; left: -100px;
    width: 480px; height: 480px;
    background: radial-gradient(circle, rgba(56,189,248,0.25) 0%, rgba(56,189,248,0) 70%);
    filter: blur(10px);
    pointer-events: none;
    z-index: 0;
}

/* ---------- HERO ---------- */
.hero-wrap {
    position: relative;
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 30px 36px;
    border-radius: 22px;
    margin-bottom: 24px;
    background: linear-gradient(135deg, rgba(99,102,241,0.16), rgba(56,189,248,0.05) 60%, rgba(255,255,255,0.02));
    border: 1px solid rgba(255,255,255,0.14);
    backdrop-filter: blur(18px);
    -webkit-backdrop-filter: blur(18px);
    box-shadow: 0 10px 40px rgba(0,0,0,0.4), inset 0 1px 0 rgba(255,255,255,0.08);
    overflow: hidden;
}
.hero-wrap::before {
    content: "";
    position: absolute;
    top: -60%; left: -10%;
    width: 60%; height: 220%;
    background: linear-gradient(120deg, rgba(255,255,255,0.10), transparent 60%);
    transform: rotate(12deg);
    pointer-events: none;
}
.hero-left { display:flex; align-items:center; gap:20px; position: relative; z-index: 1; }
.hero-icon {
    width: 64px; height: 64px;
    border-radius: 16px;
    background: linear-gradient(135deg,#6366f1,#38bdf8);
    display:flex; align-items:center; justify-content:center;
    font-size: 30px;
    box-shadow: 0 8px 24px rgba(99,102,241,0.55), 0 0 0 4px rgba(99,102,241,0.10);
    flex-shrink: 0;
}
.hero-eyebrow {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 2px;
    text-transform: uppercase;
    color: #7dd3fc;
    margin: 0 0 4px 0;
}
.hero-title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 38px;
    font-weight: 700;
    margin: 0;
    line-height: 1.08;
    letter-spacing: -0.8px;
    background: linear-gradient(90deg, #ffffff 15%, #c3ccff 55%, #7dd3fc 100%);
    -webkit-background-clip: text;
    background-clip: text;
    -webkit-text-fill-color: transparent;
    filter: drop-shadow(0 2px 18px rgba(99,102,241,0.35));
}
.hero-sub {
    font-size: 14px;
    color: #a6b0cc;
    margin-top: 6px;
    font-weight: 400;
}
.hero-badge {
    position: relative;
    z-index: 1;
    padding: 8px 18px;
    border-radius: 999px;
    background: rgba(56,189,248,0.14);
    border: 1px solid rgba(56,189,248,0.4);
    color: #7dd3fc;
    font-size: 12.5px;
    font-weight: 700;
    letter-spacing: 0.4px;
    white-space: nowrap;
    box-shadow: 0 0 16px rgba(56,189,248,0.15);
}

/* ---------- GLASS CARD ---------- */
.glass-card {
    background: linear-gradient(135deg, rgba(255,255,255,0.075), rgba(255,255,255,0.02));
    border: 1px solid rgba(255,255,255,0.10);
    border-radius: 18px;
    padding: 22px 24px 8px 24px;
    backdrop-filter: blur(16px);
    -webkit-backdrop-filter: blur(16px);
    box-shadow: 0 8px 28px rgba(0,0,0,0.30);
    margin-bottom: 18px;
    position: relative;
    z-index: 1;
}
.section-label {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 14.5px;
    font-weight: 600;
    color: #b7c3ff;
    text-transform: uppercase;
    letter-spacing: 0.9px;
    margin-bottom: 10px;
    display: flex;
    align-items: center;
    gap: 8px;
}

/* ---------- INPUT WIDGETS ---------- */
div[data-baseweb="select"] > div, .stTextInput input {
    background: rgba(255,255,255,0.06) !important;
    border: 1px solid rgba(255,255,255,0.14) !important;
    border-radius: 10px !important;
    color: #eef1f8 !important;
}

/* Number input — nuke every nested background first, then rebuild */
div[data-testid="stNumberInput"] * {
    background-color: transparent !important;
    background-image: none !important;
    color-scheme: dark !important;
}
/* Number input — outer wrapper (the actual visible box) */
div[data-testid="stNumberInput"] > div {
    background: rgba(255,255,255,0.06) !important;
    border: 1px solid rgba(255,255,255,0.14) !important;
    border-radius: 10px !important;
    overflow: hidden;
}
/* Number input — actual text field */
div[data-testid="stNumberInput"] input {
    background: transparent !important;
    color: #f5f7fc !important;
    -webkit-text-fill-color: #f5f7fc !important;
    caret-color: #f5f7fc !important;
    font-weight: 600 !important;
    font-size: 15px !important;
}
div[data-testid="stNumberInput"] input::placeholder {
    color: #7d87a6 !important;
    -webkit-text-fill-color: #7d87a6 !important;
}
/* Number input — the +/- step buttons */
div[data-testid="stNumberInput"] button {
    background: rgba(255,255,255,0.10) !important;
    border-left: 1px solid rgba(255,255,255,0.14) !important;
    border-radius: 0 !important;
}
div[data-testid="stNumberInput"] button svg {
    fill: #eef1f8 !important;
    color: #eef1f8 !important;
}
div[data-testid="stNumberInput"] button:hover {
    background: rgba(99,102,241,0.30) !important;
}
div[data-testid="stNumberInput"]:focus-within > div {
    border-color: #6366f1 !important;
    box-shadow: 0 0 0 2px rgba(99,102,241,0.28) !important;
}

.stTextInput input:focus {
    border-color: #6366f1 !important;
    box-shadow: 0 0 0 2px rgba(99,102,241,0.28) !important;
}
label, .stMarkdown p, .stRadio label, .stSelectbox label, .stNumberInput label {
    color: #cfd6e8 !important;
    font-size: 13.3px !important;
    font-weight: 500 !important;
}
.stSlider label { color: #cfd6e8 !important; font-weight: 500 !important; }

div[role="radiogroup"] label {
    background: rgba(255,255,255,0.05);
    border: 1px solid rgba(255,255,255,0.10);
    padding: 6px 14px;
    border-radius: 9px;
    margin-right: 6px;
    transition: all 0.15s ease;
}
div[role="radiogroup"] label:hover { border-color: rgba(99,102,241,0.5); }

/* Slider track/thumb */
div[data-testid="stSlider"] > div > div > div > div { background: linear-gradient(90deg,#6366f1,#38bdf8) !important; }

/* ---------- BUTTON ---------- */
.stButton > button {
    width: 100%;
    background: linear-gradient(135deg, #6366f1, #38bdf8);
    color: white;
    border: none;
    padding: 13px 0;
    border-radius: 12px;
    font-family: 'Space Grotesk', sans-serif;
    font-weight: 700;
    font-size: 16px;
    letter-spacing: 0.4px;
    box-shadow: 0 8px 24px rgba(99,102,241,0.40);
    transition: transform 0.15s ease, box-shadow 0.15s ease;
}
.stButton > button:hover {
    transform: translateY(-2px);
    box-shadow: 0 12px 30px rgba(99,102,241,0.55);
    color: white;
    border: none;
}
.stButton > button:active { transform: translateY(0px); }

/* ---------- RESULT CARDS ---------- */
.result-approved {
    background: linear-gradient(135deg, rgba(34,197,94,0.16), rgba(34,197,94,0.03));
    border: 1px solid rgba(34,197,94,0.4);
    border-radius: 18px;
    padding: 26px 28px;
    backdrop-filter: blur(16px);
    box-shadow: 0 8px 28px rgba(0,0,0,0.3);
    animation: fadeUp 0.5s ease;
}
.result-rejected {
    background: linear-gradient(135deg, rgba(244,63,94,0.16), rgba(244,63,94,0.03));
    border: 1px solid rgba(244,63,94,0.4);
    border-radius: 18px;
    padding: 26px 28px;
    backdrop-filter: blur(16px);
    box-shadow: 0 8px 28px rgba(0,0,0,0.3);
    animation: fadeUp 0.5s ease;
}
@keyframes fadeUp {
    from { opacity: 0; transform: translateY(14px); }
    to { opacity: 1; transform: translateY(0); }
}
.result-title { font-family:'Space Grotesk',sans-serif; font-size:22px; font-weight:700; margin-bottom:4px; }
.result-sub { font-size: 13.5px; color:#b8c1d9; margin-bottom:14px; }

.metric-row { display:flex; gap:14px; margin-top:6px; flex-wrap:wrap; }
.metric-chip {
    flex:1; min-width:140px;
    background: rgba(255,255,255,0.05);
    border: 1px solid rgba(255,255,255,0.10);
    border-radius: 12px;
    padding: 12px 16px;
}
.metric-chip .label { font-size:11px; color:#c3cae0; text-transform:uppercase; letter-spacing:0.6px; font-weight:600; }
.metric-chip .value { font-family:'Space Grotesk',sans-serif; font-size:19px; font-weight:800; margin-top:3px; color:#ffffff; text-shadow: 0 1px 3px rgba(0,0,0,0.4); }

/* progress bar */
.prob-bar-bg {
    width: 100%; height: 10px; border-radius: 999px;
    background: rgba(255,255,255,0.08);
    overflow: hidden;
    margin-top: 10px;
}
.prob-bar-fill {
    height: 100%; border-radius: 999px;
    transition: width 0.6s ease;
}

/* footer note */
.footnote {
    text-align:center;
    font-size: 11.5px;
    color: #6b7593;
    margin-top: 6px;
    padding-bottom: 4px;
}

/* ---------- RESULT PANEL (side column) ---------- */
.result-sticky { position: sticky; top: 18px; }

.result-placeholder {
    background: linear-gradient(135deg, rgba(255,255,255,0.06), rgba(255,255,255,0.015));
    border: 1px dashed rgba(255,255,255,0.18);
    border-radius: 18px;
    padding: 38px 22px;
    text-align: center;
    backdrop-filter: blur(16px);
}
.result-placeholder .icon {
    font-size: 34px;
    margin-bottom: 10px;
    opacity: 0.7;
}
.result-placeholder .title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 16px;
    font-weight: 600;
    color: #cfd6e8;
    margin-bottom: 6px;
}
.result-placeholder .sub {
    font-size: 12.5px;
    color: #7d87a6;
    line-height: 1.5;
}

.panel-heading {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 14.5px;
    font-weight: 600;
    color: #b7c3ff;
    text-transform: uppercase;
    letter-spacing: 0.9px;
    margin-bottom: 12px;
    display: flex;
    align-items: center;
    gap: 8px;
}
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# HERO HEADER
# ---------------------------------------------------------
st.markdown("""
<div class="hero-wrap">
    <div class="hero-left">
        <div class="hero-icon">💳</div>
        <div>
            <p class="hero-eyebrow">AI Credit Intelligence</p>
            <p class="hero-title">LoanIQ — Smart Approval Predictor</p>
            <p class="hero-sub">AI-driven credit risk assessment powered by Logistic Regression</p>
        </div>
    </div>
    <div class="hero-badge">● Model Live</div>
</div>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# MAIN LAYOUT — FORM (LEFT) + RESULT PANEL (RIGHT, STICKY)
# ---------------------------------------------------------
form_col, result_col = st.columns([2, 1.05], gap="medium")

with form_col:
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.markdown('<div class="section-label">👤 Applicant Profile</div>', unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        gender = st.selectbox("Gender", ["Male", "Female"])
    with c2:
        married = st.selectbox("Marital Status", ["Yes", "No"])
    with c3:
        dependents = st.selectbox("Dependents", ["0", "1", "2", "3+"])
    with c4:
        education = st.selectbox("Education", ["Graduate", "Not Graduate"])

    c5, c6 = st.columns(2)
    with c5:
        self_employed = st.selectbox("Self Employed", ["No", "Yes"])
    with c6:
        property_area = st.selectbox("Property Area", ["Urban", "Semiurban", "Rural"])
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.markdown('<div class="section-label">💰 Financial Details</div>', unsafe_allow_html=True)
    c7, c8 = st.columns(2)
    with c7:
        applicant_income = st.number_input("Applicant Monthly Income (₹)", min_value=0, value=5000, step=500)
    with c8:
        coapplicant_income = st.number_input("Coapplicant Monthly Income (₹)", min_value=0, value=0, step=500)

    c9, c10, c11 = st.columns(3)
    with c9:
        loan_amount = st.number_input("Loan Amount (in thousands ₹)", min_value=0, value=120, step=5)
    with c10:
        loan_term = st.selectbox("Loan Amount Term (days)", [360, 180, 120, 240, 60, 300, 84, 36, 12], index=0)
    with c11:
        credit_history = st.selectbox("Credit History Meets Guidelines?", ["Yes", "No"])
    st.markdown('</div>', unsafe_allow_html=True)

    predict_clicked = st.button("🔍  PREDICT LOAN APPROVAL")

# ---------------------------------------------------------
# PREDICTION LOGIC + RESULT PANEL
# ---------------------------------------------------------
with result_col:
    st.markdown('<div class="result-sticky">', unsafe_allow_html=True)
    st.markdown('<div class="panel-heading">📊 Prediction Result</div>', unsafe_allow_html=True)

    if predict_clicked:
        dep_val = 3 if dependents == "3+" else int(dependents)
        total_income = applicant_income + coapplicant_income
        credit_val = 1.0 if credit_history == "Yes" else 0.0

        row = {
            'Dependents': dep_val,
            'ApplicantIncome': applicant_income,
            'CoapplicantIncome': coapplicant_income,
            'LoanAmount': loan_amount,
            'Loan_Amount_Term': loan_term,
            'Credit_History': credit_val,
            'Total_income': total_income,
            'Gender_Female': 1 if gender == "Female" else 0,
            'Gender_Male': 1 if gender == "Male" else 0,
            'Married_No': 1 if married == "No" else 0,
            'Married_Yes': 1 if married == "Yes" else 0,
            'Education_Graduate': 1 if education == "Graduate" else 0,
            'Education_Not Graduate': 1 if education == "Not Graduate" else 0,
            'Self_Employed_No': 1 if self_employed == "No" else 0,
            'Self_Employed_Yes': 1 if self_employed == "Yes" else 0,
            'Property_Area_Rural': 1 if property_area == "Rural" else 0,
            'Property_Area_Semiurban': 1 if property_area == "Semiurban" else 0,
            'Property_Area_Urban': 1 if property_area == "Urban" else 0,
        }

        X = pd.DataFrame([row])[FEATURE_ORDER]
        X_scaled = scaler.transform(X)
        pred = model.predict(X_scaled)[0]
        proba = model.predict_proba(X_scaled)[0]
        approve_prob = proba[1] * 100
        reject_prob = proba[0] * 100

        if pred == 1:
            st.markdown(f"""
            <div class="result-approved">
                <p class="result-title">✅ Approved</p>
                <p class="result-sub">Model predicts a favorable approval outcome for this applicant.</p>
                <div class="prob-bar-bg">
                    <div class="prob-bar-fill" style="width:{approve_prob:.1f}%; background:linear-gradient(90deg,#22c55e,#4ade80);"></div>
                </div>
                <div class="metric-row">
                    <div class="metric-chip"><div class="label">Approval Confidence</div><div class="value" style="color:#4ade80;">{approve_prob:.1f}%</div></div>
                    <div class="metric-chip"><div class="label">Rejection Risk</div><div class="value" style="color:#f87171;">{reject_prob:.1f}%</div></div>
                    <div class="metric-chip"><div class="label">Household Income</div><div class="value">₹{total_income:,.0f}</div></div>
                </div>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="result-rejected">
                <p class="result-title">❌ Rejected</p>
                <p class="result-sub">Model predicts an unfavorable approval outcome for this applicant.</p>
                <div class="prob-bar-bg">
                    <div class="prob-bar-fill" style="width:{reject_prob:.1f}%; background:linear-gradient(90deg,#f43f5e,#fb7185);"></div>
                </div>
                <div class="metric-row">
                    <div class="metric-chip"><div class="label">Rejection Risk</div><div class="value" style="color:#f87171;">{reject_prob:.1f}%</div></div>
                    <div class="metric-chip"><div class="label">Approval Confidence</div><div class="value" style="color:#4ade80;">{approve_prob:.1f}%</div></div>
                    <div class="metric-chip"><div class="label">Household Income</div><div class="value">₹{total_income:,.0f}</div></div>
                </div>
            </div>
            """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class="result-placeholder">
            <div class="icon">🧾</div>
            <div class="title">Awaiting Applicant Data</div>
            <div class="sub">Fill in the profile and financial details on the left, then hit<br><b>Predict Loan Approval</b> to see the result here.</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown('</div>', unsafe_allow_html=True)

st.markdown('<p class="footnote">LoanIQ · Logistic Regression Model · For educational/demo purposes only</p>', unsafe_allow_html=True)