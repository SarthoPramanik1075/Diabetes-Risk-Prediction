# Diabetes Risk Check

**Live app: [diabetes-risk-pre.streamlit.app](https://diabetes-risk-pre.streamlit.app/)**

A web app that estimates a person's chance of having prediabetes or diabetes from 11 everyday
questions, then explains which answers raised or lowered the estimate. It is built with
scikit-learn and Streamlit and trained on 253,680 answers to a US government health survey.

> Educational project, not a medical tool. Only a blood test can diagnose diabetes.

<p align="center">
  <img src="docs/form.png" alt="The question form" width="420">
  &nbsp;
  <img src="docs/result.png" alt="An example result: 16%, medium, with the answers that raised and lowered it" width="420">
</p>

## Features

- **Everyday questions:** age, height, weight and yes/no health questions. No lab results needed.
- **Calibrated estimate:** the percentage means "out of 100 people who answered like you".
  On held-out data the average estimate (14.0%) closely matches the actual rate (13.9%).
- **Explained result:** each answer's exact contribution, compared with the average survey
  respondent.
- **Honest about uncertainty:** "Not sure" answers are allowed and flagged, and the limits are
  stated on the page.
- **Private:** answers are not stored anywhere.
- **Metric or US units**, and a layout that works on phones.

## Results

Tested once on 50,620 people the model never saw during training or model selection.

| Measure | Score | What it means |
|---|---|---|
| ROC-AUC | **0.821** | Chance that a random person with diabetes gets a higher estimate than a random person without it |
| PR-AUC | 0.417 | Guessing would score 0.139 |
| Brier score | 0.098 | Average squared error of the probabilities (lower is better) |

| Label shown | Share of people | Actual rate of prediabetes or diabetes |
|---|---|---|
| Low (under 10%) | 56% | 3.7% |
| Medium (10–25%) | 24% | 17.4% |
| High (25% or more) | 20% | 39.1% |

![Calibration plot: predicted risk closely follows the actual rate](reports/calibration.png)

Full comparison of all 14 models: [reports/model_report.md](reports/model_report.md).

## How it works

1. **Data:** the [CDC Diabetes Health Indicators](https://archive.ics.uci.edu/dataset/891/cdc+diabetes+health+indicators)
   dataset (UCI, DOI [10.24432/C53919](https://doi.org/10.24432/C53919)): 253,680 answers to
   the CDC's 2015 BRFSS telephone survey, cleaned by Alex Teboul, licensed **CC0: Public Domain**.
   13.9% of respondents have prediabetes or diabetes.
2. **Data checks:** every column is checked against its documented range before training.
   584 rows with BMI above 70 were left out: the diabetes rate rises steadily up to BMI 70,
   then suddenly drops to 13%, which suggests recording errors.
3. **Model choice:** logistic regression was compared with 12 tuned gradient boosting models
   on a separate validation set. Boosting was only 0.003 ROC-AUC better, below the 0.01 needed
   to justify a model whose predictions can't be explained answer by answer. Using all 21 survey
   answers, including income and education, would add only about 0.007.
4. **Features:** age group and general health are categories. BMI is modelled as straight-line
   segments between standard cut-points and held flat above 50, so a higher weight never
   lowers the estimate. The smoking question was dropped: once age and heart disease are
   known, it has no effect.
5. **No rebalancing:** the classes are imbalanced, but oversampling would inflate the
   percentages shown to visitors, so the model is trained on the real 13.9% rate.
6. **Explanations:** for logistic regression, each answer's contribution is exactly its
   coefficient × (its value − the average value). The contributions add up to the difference
   between the visitor's log-odds and the average person's, and a test checks this.

## Limits

- The survey is a snapshot: the model estimates the chance of **currently** having prediabetes
  or diabetes, not of developing it later.
- Answers are self-reported by US adults, so results may fit other populations less well.
- Prediabetes and diabetes are combined, as in the dataset.
- Important risk factors the survey didn't ask about, such as family history, diet and
  ethnicity, are not included.
- Risk falls slightly after age 80 in the data, partly because people with diabetes are less
  likely to reach that age. The model keeps this pattern.

## Project structure

```
app.py                     Streamlit page (layout only)
diabetes_risk/
  data.py                  load the dataset and check every column
  features.py              form answers → model columns (BMI, age group, validation)
  predict.py               estimate, risk label and explanation
scripts/
  download_data.py         download the dataset and verify its checksum
  check_data.py            print a data summary
  train.py                 compare models, test the chosen one, save it
models/                    saved model and its metadata
reports/                   model comparison and calibration plot
tests/                     67 tests: data checks, features, predictions, the page itself
```

The page holds no prediction logic, so the same `diabetes_risk` package can serve an API.

## Run it locally

Requires Python 3.13.

```bash
git clone https://github.com/SarthoPramanik1075/Diabetes-Risk-Prediction.git
cd Diabetes-Risk-Prediction
python3.13 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
streamlit run app.py
```

To retrain the model and run the tests:

```bash
python scripts/download_data.py    # about 13 MB
python scripts/train.py            # about 35 seconds
pytest
```

**Note:** the free hosting puts the app to sleep after 12 hours without visitors. If you see a
"wake up" button, click it and wait about a minute.

## Built with

Python · pandas · scikit-learn · Streamlit · pytest · Streamlit Community Cloud

## Next

A FastAPI `POST /predict` endpoint, packaged with Docker, reusing the `diabetes_risk` package.
