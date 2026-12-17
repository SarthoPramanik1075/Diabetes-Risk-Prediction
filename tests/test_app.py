"""Drive the Streamlit page like a visitor, without opening a browser."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent.parent / "app.py")

HEALTHY = {
    "Age (years)": 30, "Height (cm)": 165.0, "Weight (kg)": 60.0,
    "Sex": "Female", "high blood pressure": "No", "high cholesterol": "No",
    "heart disease": "No", "stroke": "No", "difficulty walking": "No",
    "exercise": "Yes", "health": "Excellent",
}


def start() -> AppTest:
    app = AppTest.from_file(APP, default_timeout=30).run()
    assert not app.exception
    return app


def fill(app: AppTest, answers: dict) -> AppTest:
    for label, value in answers.items():
        widget = next((w for w in app.number_input if w.label == label), None)
        if widget is None:
            widget = next(w for w in app.button_group
                          if label.lower() in w.label.lower() and w.label != "Units")
        widget.set_value(value)
    return app


def submit(app: AppTest) -> AppTest:
    app.button[0].click().run()
    assert not app.exception
    return app


def page_text(app: AppTest) -> str:
    parts = [m.value for m in app.markdown] + [m.value for m in app.caption]
    parts += [str(getattr(m, "proto", "")) for m in app.get("badge")]
    parts += [m.value for m in app.info] + [m.value for m in app.warning] + [m.value for m in app.error]
    return "\n".join(str(p) for p in parts)


def html_text(app: AppTest) -> str:
    return "\n".join(str(getattr(m, "proto", "")) for m in app.get("html"))


def test_page_loads_without_a_result():
    app = start()
    assert app.title[0].value == "Diabetes Risk Check"
    assert "YOUR ESTIMATE" not in page_text(app)


def test_empty_form_lists_missing_answers():
    app = submit(start())
    assert "Please answer" in app.error[0].value
    assert "Age" in app.error[0].value


def test_healthy_person_gets_low():
    app = submit(fill(start(), HEALTHY))
    assert "Under 1%" in page_text(app)
    assert "fewer than 1" in page_text(app)
    assert "Low risk" in page_text(app)
    assert "below** the survey average" in page_text(app)
    assert not app.warning  # no check-up advice for Low


def test_high_risk_person_gets_high_and_advice():
    answers = HEALTHY | {
        "Age (years)": 68, "Sex": "Male", "Height (cm)": 175.0, "Weight (kg)": 110.0,
        "high blood pressure": "Yes", "high cholesterol": "Yes", "heart disease": "Yes",
        "difficulty walking": "Yes", "exercise": "No", "health": "Fair",
    }
    app = submit(fill(start(), answers))
    assert "High risk" in page_text(app)
    assert "High blood pressure" in html_text(app)
    assert "HbA1c" in app.warning[0].value


def test_not_sure_shows_a_note():
    app = submit(fill(start(), HEALTHY | {"high blood pressure": "Not sure"}))
    assert any("blood pressure" in i.value for i in app.info)


def test_impossible_bmi_shows_an_error():
    app = submit(fill(start(), HEALTHY | {"Height (cm)": 250.0, "Weight (kg)": 30.0}))
    assert "BMI of 4.8" in app.error[0].value


@pytest.mark.parametrize("feet, inches, pounds, bmi", [(5, 6.0, 150.0, "24.2")])
def test_us_units(feet, inches, pounds, bmi):
    app = start()
    next(w for w in app.button_group if w.label == "Units").set_value("US (ft, in, lb)").run()
    answers = {k: v for k, v in HEALTHY.items() if k not in ("Height (cm)", "Weight (kg)")}
    answers |= {"Height (ft)": feet, "Inches": inches, "Weight (lb)": pounds}
    app = submit(fill(app, answers))
    assert f"Your BMI: {bmi}" in page_text(app)
