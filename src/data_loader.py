"""
Dataset acquisition, loading and canonical schema preparation.

The project uses the Kaggle *Playground Series S4E5 - Regression with a Flood
Prediction Dataset* (1,117,957 rows x 22 columns).

Download order
--------------
1. The official Kaggle CLI, if ``~/.kaggle/kaggle.json`` credentials exist.
2. A public mirror of the identical ``train.csv`` on GitHub.
3. Manual placement of the file (the loader raises a helpful error).

The canonical schema produced by `load_canonical` is:

===========  ==========================================================
Column       Meaning
===========  ==========================================================
id           record identifier (0 .. 1,117,956)
FloodProbability   continuous target in [0, 1]
HighFloodRisk      binary target, 1 when FloodProbability >= 0.55
<20 factors>      published risk indicators (integers)
<8 engineered>    domain-derived features (see `features.create_features`)
===========  ==========================================================
"""
from __future__ import annotations

import io
import shutil
import subprocess
import zipfile
from pathlib import Path

import pandas as pd

from . import config as C

# --------------------------------------------------------------------------- #
# Download candidates
# --------------------------------------------------------------------------- #
KAGGLE_SLUG = "playground-series-s4e5"

#: Public mirrors of the identical ``train.csv`` (extracted from the
#: competition archive, MD5 of the file: a6af551460039b44272607e4f6bd58f6).
MIRROR_URLS: list[str] = [
    "https://raw.githubusercontent.com/Giandra17/Flood-Prediction-Dataset/main/flood.csv",
]

MIRROR_ARCHIVES: list[str] = [
    "https://raw.githubusercontent.com/JamesSuryaPutra/"
    "Regression-with-a-Flood-Prediction-Dataset/main/Data/train_test_data.rar",
]


# --------------------------------------------------------------------------- #
# Download
# --------------------------------------------------------------------------- #
def _try_kaggle_cli() -> bool:
    """Download via the official Kaggle CLI when credentials are available."""
    if not (Path.home() / ".kaggle" / "kaggle.json").exists():
        return False
    try:
        subprocess.run(
            ["kaggle", "competitions", "download", "-c", KAGGLE_SLUG,
             "-p", str(C.RAW_DIR), "--force"],
            check=True, capture_output=True, timeout=3600,
        )
    except Exception:
        return False
    zips = sorted(C.RAW_DIR.glob("*.zip"))
    if not zips:
        return False
    with zipfile.ZipFile(zips[0]) as zf:
        names = [n for n in zf.namelist() if n.endswith("train.csv")]
        if not names:
            return False
        with zf.open(names[0]) as src, open(C.RAW_CSV, "wb") as dst:
            shutil.copyfileobj(src, dst)
    zips[0].unlink(missing_ok=True)
    return True


def _try_url(url: str) -> bool:
    import urllib.request

    try:
        with urllib.request.urlopen(
            urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}),
            timeout=900,
        ) as resp:
            payload = resp.read()
    except Exception:
        return False
    if len(payload) < 1_000_000:  # the real train.csv is ~59 MB
        return False
    if payload[:2] == b"PK":
        with zipfile.ZipFile(io.BytesIO(payload)) as zf:
            names = [n for n in zf.namelist() if n.endswith("train.csv")]
            if not names:
                return False
            payload = zf.read(names[0])
    C.RAW_CSV.write_bytes(payload)
    return True


def download_dataset(force: bool = False) -> Path:
    """Ensure the raw CSV exists locally and return its path."""
    if C.RAW_CSV.exists() and not force:
        return C.RAW_CSV
    if _try_kaggle_cli():
        return C.RAW_CSV
    for url in MIRROR_URLS:
        if _try_url(url):
            return C.RAW_CSV
    raise FileNotFoundError(
        "Could not obtain the dataset automatically.\n"
        f"Download it from {C.DATASET_SOURCE['data_url']} and place it at:\n"
        f"    {C.RAW_CSV}"
    )


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def load_raw(path: Path | None = None) -> pd.DataFrame:
    """Read the raw CSV (cached as parquet for fast repeated loads)."""
    path = Path(path) if path else C.RAW_CSV
    if not path.exists():
        download_dataset()
    df = pd.read_csv(path, low_memory=False)
    return df


def canonicalise(df: pd.DataFrame) -> pd.DataFrame:
    """Build the canonical schema from the raw competition file."""
    df = df.rename(columns={c: c.strip() for c in df.columns}).copy()

    missing = [c for c in C.RAW_FEATURES + [C.TARGET_REGRESSION] if c not in df.columns]
    if missing:
        raise ValueError(f"Raw file is missing expected columns: {missing}")

    out = df[["id"] + C.RAW_FEATURES + [C.TARGET_REGRESSION]].copy()
    out["id"] = out["id"].astype("int64")
    for col in C.RAW_FEATURES:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    out[C.TARGET_REGRESSION] = pd.to_numeric(out[C.TARGET_REGRESSION], errors="coerce")

    # Binary "high flood risk" event used by the alerting task.
    out[C.TARGET] = (out[C.TARGET_REGRESSION] >= C.RISK_THRESHOLD).astype("int8")
    return out


def load_canonical(path: Path | None = None, use_cache: bool = True) -> pd.DataFrame:
    """Load + canonicalise + cache the canonical dataset."""
    if use_cache and C.CANONICAL_PARQUET.exists():
        return pd.read_parquet(C.CANONICAL_PARQUET)
    df = canonicalise(load_raw(path))
    df.to_parquet(C.CANONICAL_PARQUET, index=False)
    return df


def train_test_split(df: pd.DataFrame | None = None):
    """Stratified train/test split, cached to parquet."""
    from sklearn.model_selection import train_test_split

    if C.TRAIN_PARQUET.exists() and C.TEST_PARQUET.exists():
        return (pd.read_parquet(C.TRAIN_PARQUET), pd.read_parquet(C.TEST_PARQUET))

    if df is None:
        df = load_canonical()
    train, test = train_test_split(
        df,
        test_size=C.TEST_SIZE,
        random_state=C.SEED,
        stratify=df[C.TARGET],
    )
    train = train.reset_index(drop=True)
    test = test.reset_index(drop=True)
    train.to_parquet(C.TRAIN_PARQUET, index=False)
    test.to_parquet(C.TEST_PARQUET, index=False)
    return train, test


def feature_columns(df: pd.DataFrame, engineered: bool = True) -> list[str]:
    """Feature columns available in a canonical (or engineered) frame."""
    excluded = {"id", C.TARGET, C.TARGET_REGRESSION}
    cols = [c for c in df.columns if c not in excluded]
    if not engineered:
        cols = [c for c in cols if c not in C.ENGINEERED_FEATURES]
    return cols
