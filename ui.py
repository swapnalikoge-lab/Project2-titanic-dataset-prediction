
import os

import requests
import streamlit as st


# API connection
API = os.getenv("API_URL", "http://127.0.0.1:8000")


# Page title
st.title("Titanic Survival Prediction")

st.write(
    "Enter passenger details to predict "
    "whether the passenger survived or not."
)


# Passenger input form
with st.form("predict"):

    st.subheader("Passenger Information")

    age = st.number_input(
        "Age",
        min_value=0.0,
        max_value=120.0,
        value=25.0
    )

    missing_age = st.checkbox("Age unavailable")

    pclass = st.selectbox(
        "Passenger Class",
        [1, 2, 3]
    )

    sex = st.selectbox(
        "Gender",
        ["male", "female"]
    )

    sibsp = st.number_input(
        "Number of Siblings / Spouses",
        min_value=0,
        value=0
    )

    parch = st.number_input(
        "Number of Parents / Children",
        min_value=0,
        value=0
    )

    fare = st.number_input(
        "Ticket Fare",
        min_value=0.0,
        value=50.0
    )

    embarked = st.selectbox(
        "Embarkation Port",
        ["S", "C", "Q", "Unavailable"]
    )

    submitted = st.form_submit_button("Predict Survival")


# Prediction process
if submitted:

    st.session_state.pop("prediction", None)

    try:

        with st.spinner("Predicting passenger survival..."):

            response = requests.post(
                API + "/predict",

                json={
                    "Age": None if missing_age else age,
                    "Pclass": pclass,
                    "Sex": sex,
                    "SibSp": sibsp,
                    "Parch": parch,
                    "Fare": fare,
                    "Embarked": (
                        None if embarked == "Unavailable"
                        else embarked
                    )
                },

                timeout=15
            )

            response.raise_for_status()

            st.session_state["prediction"] = response.json()

    except requests.RequestException:

        st.error(
            "Prediction unavailable. "
            "Check the input and API connection."
        )


# Display prediction
if "prediction" in st.session_state:

    result = st.session_state["prediction"]

    st.subheader("Prediction Result")

    st.metric(
        "Estimated Survival Probability",
        f"{result['survival_probability']:.1%}"
    )

    if result["prediction"] == "Survived":

        st.success("Predicted Result: Survived")

    else:

        st.error("Predicted Result: Not Survived")

    st.caption(
        "Classroom Machine Learning model. "
        "Actual survival outcomes may differ."
    )
