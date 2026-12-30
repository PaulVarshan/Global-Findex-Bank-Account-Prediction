"""Data loading, cleaning, feature selection, and leakage-free preprocessing builders."""

from pathlib import Path
from typing import Tuple

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    MAX_NULL_RATIO,
    RANDOM_STATE,
    RAW_DATA_PATH,
    TARGET_COL,
    TEST_SIZE,
    VERSION_SPECS,
)


def load_raw_data(path: Path | str = RAW_DATA_PATH) -> pd.DataFrame:
    """Load the raw Global Findex CSV dataset."""
    csv_path = Path(path)
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at '{csv_path}'. "
            "See data/README.md for instructions on downloading the Global Findex microdata "
            "and placing it at data/raw/dataset.csv."
        )
    return pd.read_csv(csv_path)


def screen_null_columns(
    df: pd.DataFrame, max_null_ratio: float = MAX_NULL_RATIO
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Filter out columns whose missing-value fraction exceeds `max_null_ratio`.

    Returns:
        (filtered_df, null_summary_df)
    """
    null_counts = df.isnull().sum()
    null_ratios = null_counts / len(df)
    summary = pd.DataFrame(
        {
            "column": df.columns,
            "null_count": null_counts.values,
            "null_pct": (null_ratios.values * 100).round(2),
            "kept": (null_ratios.values <= max_null_ratio),
        }
    ).sort_values("null_pct", ascending=False)

    keep_cols = df.columns[null_ratios <= max_null_ratio]
    return df[keep_cols].copy(), summary


def prepare_dataset(
    df: pd.DataFrame, version: str = "v1"
) -> Tuple[pd.DataFrame, pd.Series]:
    """Select version-specific features, clean invalid survey codes, and drop missing rows.

    Note:
        Only row-level filtering and column selection occur here. Any statistics-based
        transformations (scaling, one-hot encoding) are performed strictly inside the
        scikit-learn Pipeline fit on the training split to prevent data leakage.
    """
    if version not in VERSION_SPECS:
        raise ValueError(
            f"Unknown version '{version}'. Expected one of {list(VERSION_SPECS)}."
        )

    spec = VERSION_SPECS[version]
    selected_cols = spec["features"] + [TARGET_COL]

    if version in ("v1", "v2"):
        df_work, _ = screen_null_columns(df, max_null_ratio=MAX_NULL_RATIO)
    else:
        df_work = df

    missing_cols = [c for c in selected_cols if c not in df_work.columns]
    if missing_cols:
        raise KeyError(f"Missing expected columns in dataset: {missing_cols}")

    df_clean = df_work[selected_cols].dropna().copy()

    # In Global Findex, con1 codes 3 ("Don't know") and 4 ("Refused") are non-responses
    if "con1" in df_clean.columns:
        df_clean = df_clean[df_clean["con1"].isin([1, 2])].copy()

    X = df_clean[spec["features"]]
    y = df_clean[TARGET_COL].astype(int)
    return X, y


def split_data(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
):
    """Split features and target into train and held-out test sets."""
    return train_test_split(X, y, test_size=test_size, random_state=random_state)


def build_preprocessor(version: str = "v1") -> ColumnTransformer:
    """Create an unfitted ColumnTransformer for the given model version.

    Fit this transformer only on training data (via a scikit-learn Pipeline)
    to avoid any data leakage from the test set.
    """
    if version not in VERSION_SPECS:
        raise ValueError(
            f"Unknown version '{version}'. Expected one of {list(VERSION_SPECS)}."
        )

    spec = VERSION_SPECS[version]
    return ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), spec["categorical_cols"]),
            ("num", StandardScaler(), spec["numeric_cols"]),
        ]
    )
