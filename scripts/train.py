"""Train, compare and save the diabetes risk model.

Run from the project folder (after scripts/download_data.py):
    python scripts/train.py

Writes:
    models/model.joblib      the chosen scikit-learn pipeline
    models/metadata.json     features, metrics, risk bands, versions
    reports/model_report.md  comparison table and test results
    reports/calibration.png  predicted vs actual risk on the test set
"""

import json
import platform
import sys
from datetime import date
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import sklearn  # noqa: E402
from sklearn.calibration import calibration_curve  # noqa: E402
from sklearn.compose import ColumnTransformer  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from diabetes_risk.data import TARGET, load_dataset  # noqa: E402

MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
SEED = 42

# The 11 answers the app asks for, in the order the model expects them.
# Smoker was tried and dropped: once age and heart disease are known it adds nothing
# (its coefficient was -0.03), and "smoking lowered your risk" would mislead visitors.
APP_FEATURES = [
    "HighBP", "HighChol", "BMI", "Stroke", "HeartDiseaseorAttack",
    "PhysActivity", "GenHlth", "DiffWalk", "Sex", "Age",
]
BINARY = ["HighBP", "HighChol", "Stroke", "HeartDiseaseorAttack",
          "PhysActivity", "DiffWalk", "Sex"]
CATEGORICAL = ["Age", "GenHlth"]
BMI_KNOTS = np.array([[12.0], [18.5], [25.0], [30.0], [35.0], [40.0], [50.0]])  # ordered groups, but risk does not rise in a straight line

# Rows above this BMI are left out of training. Up to 70 the diabetes rate keeps rising
# (43% at 60-70); above it, it drops to 13%, which points to recording errors.
# The BMI curve stays flat beyond the largest training value, so higher inputs are safe.
MAX_PLAUSIBLE_BMI = 70

# Keep logistic regression unless boosting beats it by more than this on validation ROC-AUC,
# because its predictions can be explained answer by answer in the app.
MIN_AUC_GAIN_FOR_BOOSTING = 0.01

# Risk bands shown in the app. App labels, not medical categories.
LOW_BELOW = 0.10
HIGH_FROM = 0.25


def logistic_simple() -> Pipeline:
    """Every answer as one number: the plainest baseline."""
    return Pipeline([
        ("scale", StandardScaler()),
        ("model", LogisticRegression(max_iter=2000)),
    ])


def logistic_flexible() -> Pipeline:
    """Age group and general health as categories, BMI as connected straight-line segments."""
    prep = ColumnTransformer([
        ("binary", "passthrough", BINARY),
        ("categories", OneHotEncoder(drop="first", handle_unknown="ignore"), CATEGORICAL),
        # Straight lines between standard BMI cut-points. Above the last knot the value
        # stays flat, so BMI over 50 counts as 50 and very high inputs never lower the risk.
        ("bmi", SplineTransformer(degree=1, knots=BMI_KNOTS, extrapolation="constant"), ["BMI"]),
    ], verbose_feature_names_out=False)
    return Pipeline([
        ("prep", prep),
        ("model", LogisticRegression(max_iter=5000)),
    ])


def boosting(learning_rate: float, max_leaf_nodes: int, l2: float) -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        learning_rate=learning_rate,
        max_leaf_nodes=max_leaf_nodes,
        l2_regularization=l2,
        max_iter=2000,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=30,
        random_state=SEED,
    )


def scores(y_true, p) -> dict:
    return {
        "roc_auc": round(float(roc_auc_score(y_true, p)), 4),
        "pr_auc": round(float(average_precision_score(y_true, p)), 4),
        "brier": round(float(brier_score_loss(y_true, p)), 4),
        "log_loss": round(float(log_loss(y_true, p)), 4),
        "mean_predicted": round(float(np.mean(p)), 4),
    }


def band_table(y_true, p) -> list[dict]:
    bands = np.select([p < LOW_BELOW, p >= HIGH_FROM], ["Low", "High"], "Medium")
    rows = []
    for name in ["Low", "Medium", "High"]:
        mask = bands == name
        rows.append({
            "band": name,
            "share_of_people": round(float(mask.mean()), 4),
            "actual_rate": round(float(np.asarray(y_true)[mask].mean()), 4),
        })
    return rows


def main() -> int:
    df = load_dataset()
    excluded = int((df["BMI"] > MAX_PLAUSIBLE_BMI).sum())
    df = df[df["BMI"] <= MAX_PLAUSIBLE_BMI]
    print(f"Left out {excluded} rows with BMI above {MAX_PLAUSIBLE_BMI}")
    y = df[TARGET]

    # 60% train, 20% validation (for choosing), 20% test (used once, at the end).
    train_val, test = train_test_split(df, test_size=0.2, stratify=y, random_state=SEED)
    train, val = train_test_split(train_val, test_size=0.25, stratify=train_val[TARGET],
                                  random_state=SEED)
    print(f"Train {len(train):,}  Validation {len(val):,}  Test {len(test):,}")

    candidates = {
        "Logistic regression (simple)": logistic_simple(),
        "Logistic regression (flexible)": logistic_flexible(),
    }
    for lr in (0.05, 0.1):
        for leaves in (15, 31, 63):
            for l2 in (0.0, 1.0):
                candidates[f"Boosting lr={lr} leaves={leaves} l2={l2}"] = boosting(lr, leaves, l2)

    results = {}
    for name, model in candidates.items():
        model.fit(train[APP_FEATURES], train[TARGET])
        p_val = model.predict_proba(val[APP_FEATURES])[:, 1]
        results[name] = {"model": model, "val": scores(val[TARGET], p_val)}
        print(f"{name:42} {results[name]['val']}")

    # Reference only: how much the short form gives up compared with all 21 survey answers.
    all_features = [c for c in df.columns if c not in ("ID", TARGET)]
    reference = boosting(0.1, 31, 1.0).fit(train[all_features], train[TARGET])
    reference_val = scores(val[TARGET], reference.predict_proba(val[all_features])[:, 1])
    print(f"{'Reference: boosting on all 21 answers':42} {reference_val}")

    logistic_names = [n for n in results if n.startswith("Logistic")]
    boosting_names = [n for n in results if n.startswith("Boosting")]
    best_logistic = max(logistic_names, key=lambda n: results[n]["val"]["roc_auc"])
    best_boosting = max(boosting_names, key=lambda n: results[n]["val"]["roc_auc"])
    gain = results[best_boosting]["val"]["roc_auc"] - results[best_logistic]["val"]["roc_auc"]
    chosen = best_boosting if gain > MIN_AUC_GAIN_FOR_BOOSTING else best_logistic
    reason = (
        f"Best boosting model ({best_boosting}) beat the best logistic regression by "
        f"{gain:+.4f} validation ROC-AUC; the threshold for choosing boosting is "
        f"+{MIN_AUC_GAIN_FOR_BOOSTING}."
    )
    print(f"\nChosen: {chosen}\n{reason}")

    model = results[chosen]["model"]
    p_test = model.predict_proba(test[APP_FEATURES])[:, 1]
    test_scores = scores(test[TARGET], p_test)
    test_bands = band_table(test[TARGET], p_test)
    print(f"Test: {test_scores}")
    for row in test_bands:
        print(f"  {row['band']:7} {row['share_of_people']:.1%} of people, actual rate {row['actual_rate']:.1%}")

    MODELS_DIR.mkdir(exist_ok=True)
    REPORTS_DIR.mkdir(exist_ok=True)
    joblib.dump(model, MODELS_DIR / "model.joblib", compress=3)

    # The app explains an estimate by comparing each answer with the average person in the
    # training data. For logistic regression that is exact: each answer's contribution is
    # coefficient x (its value - the average value), and the contributions add up to the
    # difference between this person's log-odds and the average person's.
    explanation_baseline = None
    if "prep" in model.named_steps:
        transformed = model.named_steps["prep"].transform(train[APP_FEATURES])
        means = np.asarray(transformed.mean(axis=0)).ravel()
        names = model.named_steps["prep"].get_feature_names_out()
        explanation_baseline = {name: round(float(m), 8) for name, m in zip(names, means)}

    metadata = {
        "model_name": chosen,
        "trained_on": date.today().isoformat(),
        "features": APP_FEATURES,
        "target": f"{TARGET} (0 = no diabetes, 1 = prediabetes or diabetes)",
        "excluded_rows_bmi_above": {"limit": MAX_PLAUSIBLE_BMI, "rows": excluded},
        "survey_average_rate": round(float(df[TARGET].mean()), 4),
        "risk_bands": {"low_below": LOW_BELOW, "high_from": HIGH_FROM},
        "explanation_baseline": explanation_baseline,
        "split": {"train": len(train), "validation": len(val), "test": len(test), "seed": SEED},
        "selection_rule": reason,
        "validation_scores": results[chosen]["val"],
        "test_scores": test_scores,
        "test_risk_bands": test_bands,
        "versions": {
            "python": platform.python_version(),
            "scikit-learn": sklearn.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
        },
    }
    (MODELS_DIR / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")

    # Calibration plot: if predictions are honest, points sit on the diagonal.
    frac_pos, mean_pred = calibration_curve(test[TARGET], p_test, n_bins=10, strategy="quantile")
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 0.6], [0, 0.6], linestyle="--", color="#9CA3AF", label="Perfectly calibrated")
    ax.plot(mean_pred, frac_pos, marker="o", color="#0F766E", label="Model (test set)")
    ax.set_xlabel("Predicted risk")
    ax.set_ylabel("Actual rate")
    ax.set_title("Calibration on the test set (10 equal-size groups)")
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "calibration.png", dpi=150)

    lines = [
        "# Model report",
        "",
        "Generated by `scripts/train.py`. Validation scores choose the model; "
        "the test set is scored once, for the chosen model only.",
        "",
        f"Features: {', '.join(APP_FEATURES)}. "
        f"{excluded} rows with BMI above {MAX_PLAUSIBLE_BMI} were left out as likely recording errors.",
        "",
        "## Validation comparison",
        "",
        "| Model | ROC-AUC | PR-AUC | Brier | Log loss |",
        "|---|---|---|---|---|",
    ]
    for name, r in sorted(results.items(), key=lambda kv: -kv[1]["val"]["roc_auc"]):
        s = r["val"]
        marker = " **(chosen)**" if name == chosen else ""
        lines.append(f"| {name}{marker} | {s['roc_auc']} | {s['pr_auc']} | {s['brier']} | {s['log_loss']} |")
    s = reference_val
    lines += [
        f"| *Reference: boosting on all 21 answers* | {s['roc_auc']} | {s['pr_auc']} | {s['brier']} | {s['log_loss']} |",
        "",
        f"**Why this model:** {reason}",
        "",
        "## Test results (chosen model)",
        "",
        "| ROC-AUC | PR-AUC | Brier | Log loss | Mean predicted | Actual rate |",
        "|---|---|---|---|---|---|",
        f"| {test_scores['roc_auc']} | {test_scores['pr_auc']} | {test_scores['brier']} | "
        f"{test_scores['log_loss']} | {test_scores['mean_predicted']:.1%} | {test[TARGET].mean():.1%} |",
        "",
        f"## Risk bands (Low below {LOW_BELOW:.0%}, High from {HIGH_FROM:.0%})",
        "",
        "| Band | Share of test set | Actual rate in band |",
        "|---|---|---|",
    ]
    for row in test_bands:
        lines.append(f"| {row['band']} | {row['share_of_people']:.1%} | {row['actual_rate']:.1%} |")
    lines += ["", "![Calibration plot](calibration.png)", ""]
    (REPORTS_DIR / "model_report.md").write_text("\n".join(lines))

    print(f"\nSaved {MODELS_DIR / 'model.joblib'}, metadata.json and reports/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
