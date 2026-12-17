"""Diabetes Risk Check: the Streamlit page.

Only layout lives here. Checking answers and predicting happen in diabetes_risk/.
Run locally with:  streamlit run app.py
"""

import base64
import json
import math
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

ROOT = Path(__file__).parent
METADATA = json.loads((ROOT / "models" / "metadata.json").read_text())
STYLE = (ROOT / "assets" / "style.css").read_text()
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
SCALE_MAX = 0.5  # the risk gauge runs from 0% to 50%+
GAUGE_COLOURS = {"Low": "#6EE7B7", "Medium": "#FCD34D", "High": "#FCA5A5"}

# Blood drop with a pulse line, shown in the banner on wide screens.
HERO_ART = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 120 120">
  <path d="M60 10 C60 10 24 52 24 76 a36 36 0 0 0 72 0 C96 52 60 10 60 10z"
        fill="rgba(255,255,255,0.16)" stroke="rgba(255,255,255,0.55)" stroke-width="2.5"/>
  <polyline points="34,80 48,80 54,66 62,94 70,72 76,80 88,80" fill="none"
            stroke="#fff" stroke-width="3.5" stroke-linecap="round" stroke-linejoin="round"/>
</svg>"""

def svg_image(svg: str, alt: str, css_class: str = "", style: str = "") -> str:
    """Embed an SVG drawing as an <img>. st.html strips inline <svg>, but allows images."""
    data = base64.b64encode(svg.encode()).decode()
    return (f'<img src="data:image/svg+xml;base64,{data}" alt="{escape(alt)}" '
            f'class="{css_class}" style="{style}">')


st.set_page_config(page_title="Diabetes Risk Check", page_icon="🩺", layout="centered")


def show_header() -> None:
    st.html(f"<style>{STYLE}</style>")
    st.html(f"""<div class="drc-hero">{svg_image(HERO_ART, "", "drc-art")}
  <h1>Diabetes Risk Check</h1>
  <p>Answer a few everyday questions to estimate your chance of having prediabetes or diabetes,
     and see which answers matter most.</p>
  <div class="drc-chips">
    <span class="drc-chip">⏱ About 1 minute</span>
    <span class="drc-chip">🔒 Nothing is stored</span>
    <span class="drc-chip">✚ Based on 253,680 survey answers</span>
  </div>
</div>""")


def step_heading(number: int, title: str, subtitle: str) -> None:
    st.html(f'<div class="drc-step"><div class="drc-num">{number}</div><div>'
            f'<div class="drc-title">{title}</div><div class="drc-sub">{subtitle}</div></div></div>')


def choice(label: str, options: list[str]) -> str | None:
    """A row of tappable buttons; returns None until one is chosen."""
    return st.segmented_control(label, options, default=None, width="stretch")


def show_form() -> dict | None:
    """Draw the questions. Returns the raw answers when the button is pressed."""
    units = st.segmented_control("Units", ["Metric (cm, kg)", "US (ft, in, lb)"],
                                 default="Metric (cm, kg)", required=True)

    with st.form("questions", border=False):
        step_heading(1, "About you", "Used to work out your age group and BMI")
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

        st.space("small")
        step_heading(2, "Your health", "Answer as best you can. “Not sure” is fine")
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
    """Where a probability sits on the 0-50%+ gauge, as a percentage of its length."""
    return min(probability, SCALE_MAX) / SCALE_MAX * 100


def gauge_svg(probability: float, average: float, colour: str, label: str) -> str:
    """A half-circle gauge: coloured Low / Medium / High arcs, a knob for the visitor and
    a tick for the survey average."""
    cx, cy, r, width = 130, 146, 98, 22

    def point(position: float, radius: float) -> tuple[float, float]:
        angle = math.radians(180 - position * 1.8)
        return cx + radius * math.cos(angle), cy - radius * math.sin(angle)

    def arc(start: float, end: float, stroke: str) -> str:
        (x0, y0), (x1, y1) = point(start, r), point(end, r)
        return (f'<path d="M{x0:.1f},{y0:.1f} A{r},{r} 0 0 1 {x1:.1f},{y1:.1f}" '
                f'stroke="{stroke}" stroke-width="{width}" fill="none"/>')

    low, high = scale_position(LOW_BELOW), scale_position(HIGH_FROM)
    gap = 0.8
    arcs = (arc(0, low - gap, GAUGE_COLOURS["Low"]) + arc(low + gap, high - gap, GAUGE_COLOURS["Medium"])
            + arc(high + gap, 100, GAUGE_COLOURS["High"]))
    you = scale_position(probability)
    kx, ky = point(you, r)
    avg = scale_position(average)
    # The average is marked outside the arc, so the visitor's knob never hides it.
    (ax0, ay0), (ax1, ay1) = point(avg, r + 13), point(avg, r + 22)
    lx, ly = point(avg, r + 31)
    return f"""
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 260 180"
     font-family="'Source Sans Pro', 'Source Sans 3', -apple-system, 'Segoe UI', sans-serif">
  {arcs}
  <line x1="{ax0:.1f}" y1="{ay0:.1f}" x2="{ax1:.1f}" y2="{ay1:.1f}" stroke="#334155" stroke-width="2.5" stroke-linecap="round"/>
  <text x="{lx:.1f}" y="{ly:.1f}" text-anchor="middle" font-size="9.5" fill="#64748B">avg {average:.0%}</text>
  <circle cx="{kx:.1f}" cy="{ky:.1f}" r="12" fill="#fff" stroke="{colour}" stroke-width="5"
          style="filter:drop-shadow(0 2px 3px rgba(0,0,0,0.25));"/>
  <text x="{cx}" y="{cy - 14}" text-anchor="middle" font-size="40" font-weight="800" fill="{colour}">{escape(label)}</text>
  <text x="{cx}" y="{cy + 8}" text-anchor="middle" font-size="11" fill="#6B7280">estimated risk</text>
  <text x="{point(0, r)[0]:.1f}" y="{cy + 30}" text-anchor="middle" font-size="9" fill="#94A3B8">0%</text>
  <text x="{point(100, r)[0]:.1f}" y="{cy + 30}" text-anchor="middle" font-size="9" fill="#94A3B8">{SCALE_MAX:.0%}+</text>
</svg>"""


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
    percent = f"{result.probability:.0%}" if result.probability >= 0.01 else "<1%"
    st.html(f"<style>.st-key-result_card {{ border-top-color: {strong}; }}</style>")

    with st.container(key="result_card"):
        st.caption("YOUR ESTIMATE")
        left, right = st.columns([1.1, 1], vertical_alignment="center")
        with left:
            st.html(svg_image(
                gauge_svg(result.probability, result.survey_average, strong, percent),
                alt=f"Gauge: your estimate {percent}, {result.band.lower()} risk; "
                    f"survey average {result.survey_average:.0%}",
                style="width:100%;max-width:330px;display:block;margin:0 auto;"))
        with right:
            st.badge(f"{result.band} risk", color=badge_colour, icon=":material/monitor_heart:")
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
                        f"diabetes. That is {comparison} of {result.survey_average:.0%}.")
            st.caption(f"Your BMI: {result.bmi:.1f}  ·  Low under {LOW_BELOW:.0%}, "
                       f"High {HIGH_FROM:.0%} or more")

    with st.container(key="reasons_card"):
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
    st.html(f'<div class="drc-footer">🔒 Your answers are not stored. They are used only to '
            f'calculate this estimate and disappear when you close the page.<br>'
            f'Built with scikit-learn and Streamlit · <a href="{SOURCE_URL}" target="_blank" '
            f'rel="noopener">Source code on GitHub</a></div>')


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
