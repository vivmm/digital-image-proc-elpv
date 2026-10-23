"""Shared helpers for the ELPV notebooks: data loading and a fixed train/test split."""

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "elpv-dataset" / "src" / "elpv_dataset" / "data"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
SPLIT_FILE = PROJECT_ROOT / "data" / "split.csv"

# Defect probabilities in labels.csv and the class index each maps to.
PROB_LEVELS = np.array([0.0, 1 / 3, 2 / 3, 1.0])
CLASS_NAMES = ["0.00", "0.33", "0.67", "1.00"]
SEED = 42


def load_labels() -> pd.DataFrame:
    """Read labels.csv into a DataFrame with path, prob, cls (0-3) and type (mono/poly)."""
    df = pd.read_csv(
        DATA_DIR / "labels.csv", sep=r"\s+", header=None, names=["path", "prob", "type"]
    )
    df["cls"] = np.rint(df["prob"] * 3).astype(int)
    df["prob"] = PROB_LEVELS[df["cls"]]  # clean up 0.3333 / 0.6666 rounding
    df["strata"] = df["type"] + "_" + df["cls"].astype(str)
    # Paper's binary view (Deitsch et al. 2019, Table 2): every p > 0 is "defective"; p=0.33 / 0.67 are
    # non-confident ratings and get a confidence weight of 0.33 / 0.67 in training and evaluation.
    df["defective"] = (df["cls"] > 0).astype(int)
    df["conf_w"] = np.where(df["cls"].isin([1, 2]), df["prob"], 1.0)
    return df


def load_images(paths) -> np.ndarray:
    """Load grayscale cell images as a uint8 array of shape (N, 300, 300)."""
    out = []
    for p in paths:
        with Image.open(DATA_DIR / p) as im:
            out.append(np.asarray(im.convert("L")))
    return np.stack(out)


def make_split(df: pd.DataFrame, test_size: float = 0.25, seed: int = SEED) -> pd.Series:
    """75/25 train/test split, stratified jointly by label and module type."""
    idx_train, idx_test = train_test_split(
        df.index, test_size=test_size, stratify=df["strata"], random_state=seed
    )
    split = pd.Series("train", index=df.index, name="split")
    split[idx_test] = "test"
    return split


def get_split(df: pd.DataFrame) -> pd.Series:
    """Load the saved split (created in 01_eda) or create and save it."""
    if SPLIT_FILE.exists():
        saved = pd.read_csv(SPLIT_FILE).set_index("path")["split"]
        return df["path"].map(saved).rename("split")
    split = make_split(df)
    OUTPUT_DIR.mkdir(exist_ok=True)
    pd.DataFrame({"path": df["path"], "split": split}).to_csv(SPLIT_FILE, index=False)
    return split
