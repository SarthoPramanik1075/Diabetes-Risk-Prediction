"""Check the downloaded dataset and print a short summary.

Run from the project folder:
    python scripts/check_data.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from diabetes_risk.data import TARGET, DataCheckError, load_dataset  # noqa: E402


def main() -> int:
    try:
        df = load_dataset()
    except (FileNotFoundError, DataCheckError) as error:
        print(error)
        return 1

    features = df.drop(columns=["ID", TARGET])
    print("All checks passed.")
    print(f"Rows: {len(df):,}   Columns: {df.shape[1]}")
    print(f"Prediabetes or diabetes: {df[TARGET].mean():.1%}")
    print(f"Rows identical to another row (ignoring ID): {features.join(df[TARGET]).duplicated().sum():,}")
    print("\nRate by general health (1 = excellent, 5 = poor):")
    print(df.groupby("GenHlth")[TARGET].mean().map("{:.1%}".format).to_string())
    print("\nRate by age group (1 = 18-24, 13 = 80+):")
    print(df.groupby("Age")[TARGET].mean().map("{:.1%}".format).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
