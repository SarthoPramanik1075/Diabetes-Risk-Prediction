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
