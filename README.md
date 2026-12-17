# Diabetes Risk Check

A web app that estimates diabetes risk from simple health questions.
It is an educational project, not a medical diagnosis.

**Status:** in development.

## Run it locally

Requires Python 3.13.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
streamlit run app.py
```

## Data

[CDC Diabetes Health Indicators](https://archive.ics.uci.edu/dataset/891/cdc+diabetes+health+indicators)
from the UCI Machine Learning Repository (DOI [10.24432/C53919](https://doi.org/10.24432/C53919)).
It holds 253,680 answers to the CDC's 2015 BRFSS telephone health survey of US adults,
cleaned by Alex Teboul and released under **CC0: Public Domain**.

The data is not stored in this repository. Download and check it with:

```bash
python scripts/download_data.py
python scripts/check_data.py
```

### Known limits

- The survey is a snapshot: the model estimates the chance of *currently* having
  prediabetes or diabetes, not of developing it later.
- Answers are self-reported by US adults, so results may fit other populations less well.
- 13.9% of respondents have prediabetes or diabetes, so the classes are imbalanced.

## Model

Logistic regression on 10 answers: high blood pressure, high cholesterol, BMI, stroke,
heart disease, physical activity, general health, difficulty walking, sex and age group.
Age group and general health are categories, and BMI is modelled as straight-line
segments between standard cut-points, held flat above 50.

| Held-out test set (50,620 people) | Score |
|---|---|
| ROC-AUC | 0.821 |
| PR-AUC | 0.417 (13.9% would be guessing) |
| Brier score | 0.098 |
| Average predicted risk vs actual rate | 14.0% vs 14.0% |

Gradient boosting scored only 0.003 ROC-AUC higher on validation data, so the simpler model
was kept: each answer's effect on the estimate can be shown to the visitor. Using all
21 survey answers would add only about 0.007.

Rebuild the model and see the full comparison with:

```bash
python scripts/train.py   # writes models/ and reports/model_report.md
```
