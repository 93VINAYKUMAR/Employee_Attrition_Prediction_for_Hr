# ==========================================
# Employee Attrition Prediction App
# Streamlit App (app.py)
# ==========================================

import streamlit as st
import pandas as pd
import joblib

# ========= LOAD MODEL =========

model = joblib.load("attrition_model.pkl")

model_columns = joblib.load("model_columns.pkl")

# ========= PAGE TITLE =========

st.set_page_config(
    page_title="Employee Attrition Prediction",
    layout="centered"
)

st.title("Employee Attrition Prediction")

st.write(
    "Enter employee details to predict whether the employee is likely to leave the company."
)

# ========= USER INPUTS =========

age = st.number_input(
    "Age",
    min_value=18,
    max_value=60,
    value=30
)

daily_rate = st.number_input(
    "Daily Rate",
    min_value=100,
    max_value=2000,
    value=800
)

distance_from_home = st.number_input(
    "Distance From Home",
    min_value=1,
    max_value=50,
    value=10
)

monthly_income = st.number_input(
    "Monthly Income",
    min_value=1000,
    max_value=50000,
    value=10000
)

education = st.selectbox(
    "Education",
    [1, 2, 3, 4, 5]
)

environment_satisfaction = st.selectbox(
    "Environment Satisfaction",
    [1, 2, 3, 4]
)

job_satisfaction = st.selectbox(
    "Job Satisfaction",
    [1, 2, 3, 4]
)

work_life_balance = st.selectbox(
    "Work Life Balance",
    [1, 2, 3, 4]
)

years_at_company = st.number_input(
    "Years At Company",
    min_value=0,
    max_value=40,
    value=5
)

# ========= CATEGORICAL INPUTS =========

business_travel = st.selectbox(
    "Business Travel",
    [
        "Travel_Rarely",
        "Travel_Frequently",
        "Non-Travel"
    ]
)

department = st.selectbox(
    "Department",
    [
        "Sales",
        "Research & Development",
        "Human Resources"
    ]
)

gender = st.selectbox(
    "Gender",
    [
        "Male",
        "Female"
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

# ========= CREATE EMPTY INPUT DATAFRAME =========

input_data = pd.DataFrame(
    columns=model_columns
)

input_data.loc[0] = 0

# ========= FILL NUMERIC COLUMNS =========

input_data["Age"] = age

input_data["DailyRate"] = daily_rate

input_data["DistanceFromHome"] = distance_from_home

input_data["MonthlyIncome"] = monthly_income

input_data["Education"] = education

input_data["EnvironmentSatisfaction"] = environment_satisfaction

input_data["JobSatisfaction"] = job_satisfaction

input_data["WorkLifeBalance"] = work_life_balance

input_data["YearsAtCompany"] = years_at_company

# ========= HANDLE DUMMY COLUMNS =========

# Business Travel
travel_col = f"BusinessTravel_{business_travel}"

if travel_col in input_data.columns:
    input_data[travel_col] = 1

# Department
dept_col = f"Department_{department}"

if dept_col in input_data.columns:
    input_data[dept_col] = 1

# Gender
gender_col = f"Gender_{gender}"

if gender_col in input_data.columns:
    input_data[gender_col] = 1

# Marital Status
marital_col = f"MaritalStatus_{marital_status}"

if marital_col in input_data.columns:
    input_data[marital_col] = 1

# OverTime
overtime_col = f"OverTime_{overtime}"

if overtime_col in input_data.columns:
    input_data[overtime_col] = 1

# ========= PREDICT BUTTON =========

if st.button("Predict Attrition"):

    prediction = model.predict(input_data)[0]

    probability = model.predict_proba(input_data)[0][1]

    st.subheader("Prediction Result")

    if prediction == 1:

        st.error(
            f"Employee is likely to leave the company.\n\nProbability: {probability:.2f}"
        )

    else:

        st.success(
            f"Employee is likely to stay in the company.\n\nProbability: {probability:.2f}"
        )

    # ========= SHOW INPUT DATA =========

    with st.expander("Show Input Data"):

        st.dataframe(input_data)