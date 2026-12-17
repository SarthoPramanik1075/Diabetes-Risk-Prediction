"""Diabetes Risk Check: the Streamlit page.

Only layout lives here. Checking answers and predicting happen in diabetes_risk/.
Run locally with:  streamlit run app.py
"""

import json
from html import escape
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
from diabetes_risk.predict import Factor, RiskResult, predict

METADATA = json.loads((Path(__file__).parent / "models" / "metadata.json").read_text())
LOW_BELOW = METADATA["risk_bands"]["low_below"]
HIGH_FROM = METADATA["risk_bands"]["high_from"]
SOURCE_URL = "https://github.com/SarthoPramanik1075/Diabetes-Risk-Prediction"

YES_NO = ["Yes", "No"]
YES_NO_UNSURE = ["Yes", "No", "Not sure"]
GENERAL_HEALTH = ["Excellent", "Very good", "Good", "Fair", "Poor"]

# Colours for each band: (badge colour name, strong colour, light background).
BANDS = {
    "Low": ("green", "#047857", "#D1FAE5"),
    "Medium": ("orange", "#B45309", "#FEF3C7"),
    "High": ("red", "#B91C1C", "#FEE2E2"),
}
RAISE_COLOUR, LOWER_COLOUR = "#B91C1C", "#047857"
SCALE_MAX = 0.5  # the risk scale runs from 0% to 50%+

st.set_page_config(page_title="Diabetes Risk Check", page_icon="🩺", layout="centered")


def show_header() -> None:
    st.title("Diabetes Risk Check")
    st.markdown("Answer a few everyday questions to estimate your chance of having "
                "**prediabetes or diabetes**, and see which answers matter most.")
    st.caption(":material/schedule: About 1 minute  ·  :material/lock: Nothing is stored  ·  "
               ":material/groups: Based on 253,680 survey answers")


def choice(label: str, options: list[str]) -> str | None:
    """A row of tappable buttons; returns None until one is chosen."""
    return st.segmented_control(label, options, default=None, width="stretch")


def show_form() -> dict | None:
    """Draw the questions. Returns the raw answers when the button is pressed."""
    units = st.segmented_control("Units", ["Metric (cm, kg)", "US (ft, in, lb)"],
                                 default="Metric (cm, kg)", required=True)

    with st.form("questions", border=True):
        st.subheader("1 · About you", divider="gray")
        col1, col2 = st.columns(2)
        age = col1.number_input("Age (years)", min_value=MIN_AGE, max_value=MAX_AGE,
                                value=None, step=1, placeholder="e.g. 45")
        with col2:
            sex = choice("Sex", ["Female", "Male"])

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

        st.subheader("2 · Your health", divider="gray")
        high_bp = choice("Has a doctor or nurse ever told you that you have **high blood pressure**?",
                         YES_NO_UNSURE)
        high_chol = choice("Has a doctor or nurse ever told you that you have **high cholesterol**?",
                           YES_NO_UNSURE)
        col1, col2 = st.columns(2)
        with col1:
            heart = choice("Ever had **heart disease or a heart attack**?", YES_NO)
        with col2:
            stroke = choice("Ever had a **stroke**?", YES_NO)
        col1, col2 = st.columns(2)
        with col1:
            walking = choice("Serious **difficulty walking or climbing stairs**?", YES_NO)
        with col2:
            active = choice("Any **exercise** in the past 30 days, outside of work?", YES_NO)
        health = choice("In general, how would you rate your **health**?", GENERAL_HEALTH)

        st.space("small")
        submitted = st.form_submit_button("See my estimate", type="primary", width="stretch",
                                          icon=":material/arrow_downward:")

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


def scale_position(probability: float) -> float:
    """Where a probability sits on the 0-50%+ scale, as a percentage of its width."""
    return min(probability, SCALE_MAX) / SCALE_MAX * 100


def risk_scale_html(probability: float, average: float) -> str:
    """A Low / Medium / High bar with pointers for the visitor (above) and the survey average (below)."""
    low_w = scale_position(LOW_BELOW)
    med_w = scale_position(HIGH_FROM) - low_w
    high_w = 100 - low_w - med_w
    you = scale_position(probability)
    avg = scale_position(average)
    you_text = f"{probability:.0%}" if probability >= 0.01 else "under 1%"

    def label_left(pos: float) -> float:  # keep labels inside the bar
        return min(max(pos, 9), 91)

    ranges = {"Low": f"under {LOW_BELOW:.0%}", "Medium": f"{LOW_BELOW:.0%}–{HIGH_FROM:.0%}",
              "High": f"{HIGH_FROM:.0%}+"}
    zones = "".join(
        f'<div style="width:{w}%;background:{BANDS[name][2]};color:{BANDS[name][1]};'
        f'display:flex;flex-direction:column;align-items:center;justify-content:center;line-height:1.15;">'
        f'<span style="font-size:0.74rem;font-weight:700;">{name}</span>'
        f'<span style="font-size:0.64rem;opacity:0.85;">{ranges[name]}</span></div>'
        for name, w in (("Low", low_w), ("Medium", med_w), ("High", high_w))
    )
    return f"""
<div role="img" aria-label="Your estimate {you_text} on a scale from low to high; survey average {average:.0%}"
     style="position:relative;padding:30px 0 26px;font-family:inherit;">
  <div style="position:absolute;top:0;left:{label_left(you)}%;transform:translateX(-50%);
              font-size:0.8rem;font-weight:700;color:#1F2933;white-space:nowrap;">You · {you_text}</div>
  <div style="position:absolute;top:19px;left:{you}%;transform:translateX(-50%);width:0;height:0;
              border-left:7px solid transparent;border-right:7px solid transparent;border-top:9px solid #1F2933;"></div>
  <div style="display:flex;height:38px;border-radius:8px;overflow:hidden;">{zones}</div>
  <div style="position:absolute;top:71px;left:{avg}%;transform:translateX(-50%);width:0;height:0;
              border-left:5px solid transparent;border-right:5px solid transparent;border-bottom:7px solid #6B7280;"></div>
  <div style="position:absolute;top:79px;left:{label_left(avg)}%;transform:translateX(-50%);
              font-size:0.72rem;color:#6B7280;white-space:nowrap;">Survey average · {average:.0%}</div>
</div>"""


def reasons_html(title: str, factors: list[Factor], colour: str, arrow: str, biggest: float) -> str:
    rows = "".join(
        f'<div style="margin:0 0 10px;">'
        f'<div style="font-size:0.92rem;"><span style="color:{colour}">{arrow}</span> {escape(f.description)}</div>'
        f'<div style="height:6px;background:#EEF2F1;border-radius:3px;margin-top:4px;">'
        f'<div style="height:6px;width:{max(abs(f.effect) / biggest * 100, 6):.0f}%;background:{colour};'
        f'border-radius:3px;"></div></div></div>'
        for f in factors
    ) or '<div style="font-size:0.92rem;color:#6B7280;">Nothing stood out</div>'
    return (f'<div style="flex:1 1 230px;min-width:0;"><div style="font-weight:600;margin-bottom:8px;">'
            f"{title}</div>{rows}</div>")


def show_result(result: RiskResult) -> None:
    badge_colour, strong, _ = BANDS[result.band]
    with st.container(border=True):
        st.caption("YOUR ESTIMATE")
        percent = f"{result.probability:.0%}" if result.probability >= 0.01 else "Under 1%"
        st.markdown(f'<div style="font-size:3rem;font-weight:700;line-height:1.1;color:{strong};">'
                    f"{percent}</div>", unsafe_allow_html=True)
        st.badge(f"{result.band} risk", color=badge_colour)

        ratio = result.probability / result.survey_average
        if ratio >= 1.15:
            comparison = f"about **{ratio:.1f} times** the survey average"
        elif ratio <= 0.85:
            comparison = "**below** the survey average"
        else:
            comparison = "close to the survey average"
        out_of_100 = round(result.probability * 100)
        count = f"about **{out_of_100}**" if out_of_100 >= 1 else "**fewer than 1**"
        st.markdown(f"Out of 100 people who answered like you, {count} had prediabetes or "
                    f"diabetes. That is {comparison}.")
        st.html(risk_scale_html(result.probability, result.survey_average))
        st.caption(f"Your BMI: {result.bmi:.1f}")

    with st.container(border=True):
        st.markdown("##### What made the biggest difference")
        st.caption("Compared with the average person in the survey. Longer bars mattered more.")
        raised, lowered = result.raised_by[:4], result.lowered_by[:4]
        biggest = max([abs(f.effect) for f in raised + lowered], default=1.0)
        st.html('<div style="display:flex;flex-wrap:wrap;gap:12px 28px;">'
                + reasons_html("Raised your estimate", raised, RAISE_COLOUR, "▲", biggest)
                + reasons_html("Lowered your estimate", lowered, LOWER_COLOUR, "▼", biggest)
                + "</div>")

    for note in result.notes:
        st.info(note, icon=":material/info:")
    if result.band != "Low":
        st.warning("A simple blood test (HbA1c or fasting glucose) can check for prediabetes and "
                   "diabetes. Consider asking a doctor about one.", icon=":material/vaccines:")


def show_about() -> None:
    scores = METADATA["test_scores"]
    with st.expander("What this means and its limits", icon=":material/help:"):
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
    with st.expander("How the estimate is made", icon=":material/analytics:"):
        st.markdown(
            f"A logistic regression model trained on 10 survey answers. On "
            f"{METADATA['split']['test']:,} people it never saw, it scored "
            f"**{scores['roc_auc']:.2f} ROC-AUC**, and its average estimate "
            f"({scores['mean_predicted']:.1%}) matched the actual rate. "
            "Each reason above is that answer's exact share of the difference between your "
            "estimate and the average person's."
        )
    st.caption(f"Your answers are not stored. They are used only to calculate this estimate and "
               f"disappear when you close the page.  ·  [Source code on GitHub]({SOURCE_URL})")


def main() -> None:
    show_header()
    raw = show_form()
    if raw is not None:
        missing = [name for name, value in raw.items() if value is None]
        if missing:
            st.error("Please answer: " + ", ".join(missing) + ".", icon=":material/error:")
        else:
            try:
                show_result(predict(to_answers(raw)))
            except InvalidAnswer as error:
                st.error(str(error), icon=":material/error:")
    show_about()


main()
