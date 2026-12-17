"""Diabetes Risk Check: the Streamlit page.

Only layout lives here. Checking answers and predicting happen in diabetes_risk/.
Run locally with:  streamlit run app.py
"""

import json
from pathlib import Path

import streamlit as st

from diabetes_risk.features import (
    MAX_AGE,
    MIN_AGE,
    FormAnswers,
    InvalidAnswer,
    feet_inches_to_cm,
    pounds_to_kg,
)
from diabetes_risk.predict import RiskResult, predict

METADATA = json.loads((Path(__file__).parent / "models" / "metadata.json").read_text())
BAND_COLOURS = {"Low": "green", "Medium": "orange", "High": "red"}
YES_NO = ["Yes", "No"]
YES_NO_UNSURE = ["Yes", "No", "Not sure"]
GENERAL_HEALTH = ["Excellent", "Very good", "Good", "Fair", "Poor"]

st.set_page_config(page_title="Diabetes Risk Check", page_icon="🩺", layout="centered")


def show_form() -> dict | None:
    """Draw the questions. Returns the raw answers when the button is pressed."""
    units = st.radio("Units", ["Metric (cm, kg)", "US (ft/in, lb)"], horizontal=True)

    with st.form("questions"):
        st.subheader("About you")
        col1, col2 = st.columns(2)
        age = col1.number_input("Age (years)", min_value=MIN_AGE, max_value=MAX_AGE,
                                value=None, step=1, placeholder="e.g. 45")
        sex = col2.radio("Sex", ["Female", "Male"], index=None, horizontal=True)

        if units.startswith("Metric"):
            col1, col2 = st.columns(2)
            height_cm = col1.number_input("Height (cm)", min_value=100.0, max_value=250.0,
                                          value=None, step=1.0, format="%.0f", placeholder="e.g. 165")
            weight_kg = col2.number_input("Weight (kg)", min_value=25.0, max_value=300.0,
                                          value=None, step=0.5, format="%.1f", placeholder="e.g. 70")
        else:
            col1, col2, col3 = st.columns(3)
            feet = col1.number_input("Height (ft)", min_value=3, max_value=8,
                                     value=None, step=1, placeholder="e.g. 5")
            inches = col2.number_input("Inches", min_value=0.0, max_value=11.9,
                                       value=None, step=1.0, format="%.0f", placeholder="e.g. 6")
            pounds = col3.number_input("Weight (lb)", min_value=55.0, max_value=660.0,
                                       value=None, step=1.0, format="%.0f", placeholder="e.g. 160")
            height_cm = None if feet is None else feet_inches_to_cm(feet, inches or 0)
            weight_kg = None if pounds is None else pounds_to_kg(pounds)

        st.subheader("Your health")
        high_bp = st.radio("Has a doctor or nurse ever told you that you have **high blood pressure**?",
                           YES_NO_UNSURE, index=None, horizontal=True)
        high_chol = st.radio("Has a doctor or nurse ever told you that you have **high cholesterol**?",
                             YES_NO_UNSURE, index=None, horizontal=True)
        heart = st.radio("Have you ever had **heart disease or a heart attack**?",
                         YES_NO, index=None, horizontal=True)
        stroke = st.radio("Have you ever had a **stroke**?", YES_NO, index=None, horizontal=True)
        walking = st.radio("Do you have serious **difficulty walking or climbing stairs**?",
                           YES_NO, index=None, horizontal=True)
        active = st.radio("In the past 30 days, did you do any **physical activity or exercise** "
                          "outside of your job?", YES_NO, index=None, horizontal=True)
        health = st.radio("In general, how would you rate your **health**?",
                          GENERAL_HEALTH, index=None, horizontal=True)

        submitted = st.form_submit_button("See my estimate", type="primary", width="stretch")

    if not submitted:
        return None
    return {
        "Age": age, "Sex": sex, "Height": height_cm, "Weight": weight_kg,
        "High blood pressure": high_bp, "High cholesterol": high_chol,
        "Heart disease": heart, "Stroke": stroke, "Difficulty walking": walking,
        "Physical activity": active, "General health": health,
    }


def to_answers(raw: dict) -> FormAnswers:
    def unsure(choice: str) -> str:
        return {"Yes": "yes", "No": "no", "Not sure": "not_sure"}[choice]

    return FormAnswers(
        age=int(raw["Age"]),
        sex=raw["Sex"].lower(),
        height_cm=float(raw["Height"]),
        weight_kg=float(raw["Weight"]),
        high_blood_pressure=unsure(raw["High blood pressure"]),
        high_cholesterol=unsure(raw["High cholesterol"]),
        had_stroke=raw["Stroke"] == "Yes",
        heart_disease=raw["Heart disease"] == "Yes",
        physically_active=raw["Physical activity"] == "Yes",
        general_health=GENERAL_HEALTH.index(raw["General health"]) + 1,
        difficulty_walking=raw["Difficulty walking"] == "Yes",
    )


def show_result(result: RiskResult) -> None:
    st.divider()
    colour = BAND_COLOURS[result.band]
    col1, col2 = st.columns([3, 2])
    col1.metric("Your estimated risk", f"{result.probability:.0%}" if result.probability >= 0.01 else "Under 1%")
    col2.markdown(f"#### :{colour}[{result.band.upper()}]")
    col2.caption(f"Low: under {METADATA['risk_bands']['low_below']:.0%} · "
                 f"High: {METADATA['risk_bands']['high_from']:.0%} or more")

    st.progress(min(result.probability, 1.0))
    ratio = result.probability / result.survey_average
    if ratio >= 1.15:
        comparison = f"about **{ratio:.1f} times** the survey average of {result.survey_average:.0%}"
    elif ratio <= 0.85:
        comparison = f"**below** the survey average of {result.survey_average:.0%}"
    else:
        comparison = f"close to the survey average of {result.survey_average:.0%}"
    st.markdown(f"Out of 100 people who answered like you, about **{result.probability * 100:.0f}** "
                f"had prediabetes or diabetes. That is {comparison}.")
    st.caption(f"Your BMI: {result.bmi:.1f}")

    st.markdown("##### What made the biggest difference")
    st.caption("Compared with the average person in the survey.")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Raised your estimate**")
        lines = [f":red[▲] {f.description}" for f in result.raised_by[:4]] or ["Nothing stood out"]
        st.markdown("  \n".join(lines))
    with col2:
        st.markdown("**Lowered your estimate**")
        lines = [f":green[▼] {f.description}" for f in result.lowered_by[:4]] or ["Nothing stood out"]
        st.markdown("  \n".join(lines))

    for note in result.notes:
        st.info(note)

    if result.band != "Low":
        st.warning("A simple blood test (HbA1c or fasting glucose) can check for prediabetes and "
                   "diabetes. Consider asking a doctor about one.")


def show_about() -> None:
    scores = METADATA["test_scores"]
    with st.expander("What this means and its limits"):
        st.markdown(
            "- This is an **educational estimate, not a diagnosis**. Only a blood test can tell "
            "you whether you have prediabetes or diabetes.\n"
            "- It estimates the chance that you **have** prediabetes or diabetes now, based on "
            "people with similar answers. It does not predict whether you will develop it later.\n"
            "- It is based on 253,680 answers to the US CDC's 2015 BRFSS health survey. "
            "Answers were self-reported, and results may fit people outside the US less well.\n"
            "- Things the survey did not ask about, such as family history, diet or ethnicity, "
            "are not included.\n"
            "- If you are worried about your health, talk to a doctor."
        )
    with st.expander("How the estimate is made"):
        st.markdown(
            f"A logistic regression model trained on 10 survey answers. On {METADATA['split']['test']:,} "
            f"people it never saw, it scored **{scores['roc_auc']:.2f} ROC-AUC**, and its average "
            f"estimate ({scores['mean_predicted']:.1%}) matched the actual rate. "
            "Each reason above is that answer's exact share of the difference between your "
            "estimate and the average person's."
        )
    st.caption("Your answers are not stored. They are used only to calculate this estimate "
               "and disappear when you close the page.")


def main() -> None:
    st.title("Diabetes Risk Check")
    st.markdown("Answer 11 quick questions to estimate your chance of having **prediabetes or "
                "diabetes**. Educational estimate, not a diagnosis.")

    raw = show_form()
    if raw is not None:
        missing = [name for name, value in raw.items() if value is None]
        if missing:
            st.error("Please answer: " + ", ".join(missing) + ".")
        else:
            try:
                show_result(predict(to_answers(raw)))
            except InvalidAnswer as error:
                st.error(str(error))

    show_about()


main()
