"""Download the CDC Diabetes Health Indicators dataset into data/.

Source: UCI Machine Learning Repository, dataset 891
https://archive.ics.uci.edu/dataset/891/cdc+diabetes+health+indicators
Licence: CC0 Public Domain (stated on the original Kaggle dataset by Alex Teboul).

Run from the project folder:
    python scripts/download_data.py
"""

import hashlib
import sys
import urllib.request
from pathlib import Path

URL = "https://archive.ics.uci.edu/static/public/891/data.csv"
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
OUT_FILE = DATA_DIR / "diabetes_health_indicators.csv"

# Fingerprint of the file we tested with. If UCI ever changes the file,
# the download stops here instead of silently training on different data.
EXPECTED_SHA256 = "9f71fda9d4ae5f4878c99b9233b6a16accfa9a17c194116a6b78100540934964"


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    if OUT_FILE.exists():
        print(f"Already downloaded: {OUT_FILE}")
    else:
        DATA_DIR.mkdir(exist_ok=True)
        print(f"Downloading {URL} ...")
        tmp_file = OUT_FILE.with_suffix(".part")
        urllib.request.urlretrieve(URL, tmp_file)
        tmp_file.rename(OUT_FILE)
        print(f"Saved to {OUT_FILE}")

    actual = sha256_of(OUT_FILE)
    print(f"SHA-256: {actual}")
    if EXPECTED_SHA256 and actual != EXPECTED_SHA256:
        print("ERROR: the file differs from the one this project was built with.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
