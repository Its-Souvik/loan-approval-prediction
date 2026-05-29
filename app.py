import streamlit as st
import pandas as pd
import pickle as pk

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Loan Approval Predictor",
    page_icon="🏦",
    layout="wide"
)

# ---------------- LOAD MODEL ----------------
model = pk.load(open("model.pkl", "rb"))
scaler = pk.load(open("scaler.pkl", "rb"))

# ---------------- CUSTOM CSS ----------------
st.markdown("""
<style>
.main-title{
    font-size:40px;
    font-weight:bold;
    color:#1f4e79;
}
.sub-text{
    font-size:18px;
    color:gray;
}
.result-box{
    padding:20px;
    border-radius:12px;
    font-size:24px;
    font-weight:bold;
    text-align:center;
}
</style>
""", unsafe_allow_html=True)

# ---------------- HEADER ----------------
st.markdown('<p class="main-title">🏦 Loan Approval Prediction Dashboard</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-text">Check whether a loan is likely to be approved based on applicant details.</p>', unsafe_allow_html=True)

# ---------------- SIDEBAR INPUT ----------------
st.sidebar.header("Applicant Details")

no_of_dep = st.sidebar.slider("No. of Dependents", 0, 5, 0)

grad = st.sidebar.selectbox(
    "Education",
    ["Graduated", "Not Graduated"]
)

self_emp = st.sidebar.selectbox(
    "Self Employed",
    ["No", "Yes"]
)

Annual_Income = st.sidebar.slider(
    "Annual Income ₹",
    0, 10000000, 250000, step=1000
)

Loan_ammount = st.sidebar.slider(
    "Loan Amount ₹",
    0, 10000000, 5000, step=1000
)

Loan_Dur = st.sidebar.slider(
    "Loan Duration (Years)",
    0, 20, 5
)

cibil_score = st.sidebar.slider(
    "CIBIL Score",
    300, 900, 650
)

Assets = st.sidebar.slider(
    "Total Assets ₹",
    0, 10000000, 10000, step=1000
)

# ---------------- ENCODING ----------------
grad_s = 0 if grad == "Graduated" else 1
emp_s = 0 if self_emp == "No" else 1

# ---------------- MAIN LAYOUT ----------------
col1, col2 = st.columns(2)

with col1:
    st.subheader("Applicant Summary")
    st.metric("Income", f"₹{Annual_Income:,}")
    st.metric("Loan Amount", f"₹{Loan_ammount:,}")
    st.metric("CIBIL Score", cibil_score)
    st.metric("Assets", f"₹{Assets:,}")

with col2:
    st.subheader("Prediction Panel")

# ---------------- PREDICT BUTTON ----------------
if st.button("Predict Loan Status"):

    pred_data = pd.DataFrame(
        [[
            no_of_dep,
            grad_s,
            emp_s,
            Annual_Income,
            Loan_ammount,
            Loan_Dur,
            cibil_score,
            Assets
        ]],
        columns=[
            'no_of_dependents',
            'education',
            'self_employed',
            'income_annum',
            'loan_amount',
            'loan_term',
            'cibil_score',
            'Assets'
        ]
    )

    pred_scaled = scaler.transform(pred_data)

    prediction = model.predict(pred_scaled)

    st.divider()

    # Result
    if prediction[0] == 1:
        st.success("✅ Loan is Approved")
    else:
        st.error("❌ Loan is Rejected")

    # Probability (if available)
    try:
        prob = model.predict_proba(pred_scaled)[0][1]
        st.info(f"Approval Chance: {prob*100:.2f}%")
    except:
        pass

    # Suggestions
    st.subheader("Suggestions")

    if cibil_score < 650:
        st.warning("Improve your CIBIL score for better approval chances.")

    if Loan_ammount > Annual_Income * 0.6:
        st.warning("Loan amount is high compared to income.")

    if Assets < Loan_ammount:
        st.warning("Higher assets may improve approval probability.")

    if cibil_score >= 750:
        st.success("Strong credit profile detected.")

# ---------------- FOOTER ----------------
st.markdown("---")
st.caption("Built with Streamlit | Machine Learning Loan Prediction App")