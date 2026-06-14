import streamlit as st
import pandas as pd
import pickle
st.set_page_config(
    page_title="CreditWise Loan Approval",
    page_icon="🏦",
    layout="wide"
)

model = pickle.load(open("model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))
columns = pickle.load(open("columns.pkl", "rb"))

st.title("🏦 CreditWise Loan Approval Prediction System")

st.write(
    "This machine learning application predicts whether a loan "
    "application is likely to be approved based on applicant details."
)
Applicant_Income = st.number_input("Applicant Income", min_value=0)

Coapplicant_Income = st.number_input("Coapplicant Income", min_value=0)

Age = st.number_input("Age", min_value=18, max_value=100)

Dependents = st.number_input("Dependents", min_value=0)

Credit_Score = st.number_input(
    "Credit Score",
    min_value=300,
    max_value=900
)

Existing_Loans = st.number_input(
    "Existing Loans",
    min_value=0
)

DTI_Ratio = st.number_input(
    "DTI Ratio",
    min_value=0.0
)

Savings = st.number_input(
    "Savings",
    min_value=0.0
)

Collateral_Value = st.number_input(
    "Collateral Value",
    min_value=0.0
)

Loan_Amount = st.number_input(
    "Loan Amount",
    min_value=0.0
)

Loan_Term = st.number_input(
    "Loan Term",
    min_value=1
)

Education_Level = st.selectbox(
    "Education Level",
    [0,1,2]
)

Employment_Status = st.selectbox(
    "Employment Status",
    ["Business","Salaried","Self-employed","Unemployed"]
)

Marital_Status = st.selectbox(
    "Marital Status",
    ["Married","Single"]
)

Loan_Purpose = st.selectbox(
    "Loan Purpose",
    ["Business","Car","Education","Home","Personal"]
)

Property_Area = st.selectbox(
    "Property Area",
    ["Rural","Semiurban","Urban"]
)

Gender = st.selectbox(
    "Gender",
    ["Female","Male"]
)

Employer_Category = st.selectbox(
    "Employer Category",
    ["Business","Government","MNC","Private","Unemployed"]
)

if st.button("Predict"):

    input_dict = {
        "Applicant_Income":[Applicant_Income],
        "Coapplicant_Income":[Coapplicant_Income],
        "Age":[Age],
        "Dependents":[Dependents],
        "Credit_Score":[Credit_Score],
        "Existing_Loans":[Existing_Loans],
        "DTI_Ratio":[DTI_Ratio],
        "Savings":[Savings],
        "Collateral_Value":[Collateral_Value],
        "Loan_Amount":[Loan_Amount],
        "Loan_Term":[Loan_Term],
        "Education_Level":[Education_Level]
    }

    df = pd.DataFrame(input_dict)

    for col in columns:
        if col not in df.columns:
            df[col] = 0

    if Employment_Status == "Salaried":
        df["Employment_Status_Salaried"] = 1
    elif Employment_Status == "Self-employed":
        df["Employment_Status_Self-employed"] = 1
    elif Employment_Status == "Unemployed":
        df["Employment_Status_Unemployed"] = 1

    if Marital_Status == "Single":
        df["Marital_Status_Single"] = 1

    if Loan_Purpose == "Car":
        df["Loan_Purpose_Car"] = 1
    elif Loan_Purpose == "Education":
        df["Loan_Purpose_Education"] = 1
    elif Loan_Purpose == "Home":
        df["Loan_Purpose_Home"] = 1
    elif Loan_Purpose == "Personal":
        df["Loan_Purpose_Personal"] = 1

    if Property_Area == "Semiurban":
        df["Property_Area_Semiurban"] = 1
    elif Property_Area == "Urban":
        df["Property_Area_Urban"] = 1

    if Gender == "Male":
        df["Gender_Male"] = 1

    if Employer_Category == "Government":
        df["Employer_Category_Government"] = 1
    elif Employer_Category == "MNC":
        df["Employer_Category_MNC"] = 1
    elif Employer_Category == "Private":
        df["Employer_Category_Private"] = 1
    elif Employer_Category == "Unemployed":
        df["Employer_Category_Unemployed"] = 1

    df = df[columns]

    scaled_data = scaler.transform(df)

    prediction = model.predict(scaled_data)
    probability = model.predict_proba(scaled_data)
    approval_prob = probability[0][1] * 100

    st.subheader("Prediction Result")
    if prediction[0] == 1:
        st.success("✅ Loan Approved")
    else:
        st.error("❌ Loan Rejected")

    st.write(f"Approval Probability: {approval_prob:.2f}%")


st.markdown("---")
st.caption(
    "Built by Ayush Kumar | B.Tech AI & Data Science | NIT Patna"
)