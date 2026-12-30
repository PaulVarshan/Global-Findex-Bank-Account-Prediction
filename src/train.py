"""Reproducible model training script for all Global Findex experiment versions.

Usage:
    python -m src.train
    python -m src.train --version v3
    python -m src.train --version all --data data/raw/dataset.csv
"""

import argparse
from pathlib import Path
from typing import Dict

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.config import MODELS_DIR, RANDOM_STATE, RAW_DATA_PATH, VERSION_SPECS
from src.preprocessing import (
    build_preprocessor,
    load_raw_data,
    prepare_dataset,
    split_data,
)


def build_pipeline(
    version: str, algorithm: str, balanced: bool = True
) -> Pipeline:
    """Build an unfitted end-to-end scikit-learn Pipeline (preprocessing + estimator)."""
    preprocessor = build_preprocessor(version)
    class_weight = "balanced" if balanced else None

    if algorithm == "logistic":
        estimator = LogisticRegression(max_iter=1000, class_weight=class_weight)
    elif algorithm == "random_forest":
        estimator = RandomForestClassifier(
            n_estimators=100,
            random_state=RANDOM_STATE,
            class_weight=class_weight,
            n_jobs=-1,
        )
    else:
        raise ValueError(
            f"Unsupported algorithm '{algorithm}'. Expected 'logistic' or 'random_forest'."
        )

    return Pipeline(
        steps=[
            ("preprocessing", preprocessor),
            ("model", estimator),
        ]
    )


def train_version(
    df: pd.DataFrame,
    version: str,
    save: bool = True,
    models_dir: Path | str = MODELS_DIR,
) -> Dict[str, Pipeline]:
    """Train all models configured for a given version using train-only fitting."""
    spec = VERSION_SPECS[version]
    X, y = prepare_dataset(df, version=version)
    X_train, X_test, y_train, y_test = split_data(X, y)

    print(
        f"\n[{version.upper()}] {spec['name']}\n"
        f"  Samples: {len(X):,} total | {len(X_train):,} train | {len(X_test):,} test\n"
        f"  Features ({len(spec['features'])}): {', '.join(spec['features'])}"
    )

    trained: Dict[str, Pipeline] = {}
    out_dir = Path(models_dir)
    if save:
        out_dir.mkdir(parents=True, exist_ok=True)

    for model_key, meta in spec["models"].items():
        pipeline = build_pipeline(version=version, algorithm=meta["algorithm"], balanced=True)
        # Preprocessing and model are fit strictly on training data only
        pipeline.fit(X_train, y_train)
        trained[model_key] = pipeline

        if save:
            artifact_path = out_dir / meta["filename"]
            joblib.dump(pipeline, artifact_path, compress=3)
            size_mb = artifact_path.stat().st_size / (1024 * 1024)
            print(f"  Saved {meta['label']:<20} -> {artifact_path.name} ({size_mb:.2f} MB)")

    return trained


def train_all(
    data_path: Path | str = RAW_DATA_PATH,
    models_dir: Path | str = MODELS_DIR,
    versions: list[str] | None = None,
) -> Dict[str, Pipeline]:
    """Load the dataset once and train all requested versions."""
    df = load_raw_data(data_path)
    print(f"Loaded dataset: {df.shape[0]:,} rows x {df.shape[1]} columns from {data_path}")

    target_versions = versions or list(VERSION_SPECS.keys())
    all_models: Dict[str, Pipeline] = {}
    for version in target_versions:
        all_models.update(train_version(df, version=version, save=True, models_dir=models_dir))

    print("\nTraining completed successfully.")
    return all_models


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train Global Findex bank account prediction models."
    )
    parser.add_argument(
        "--version",
        choices=["all", "v1", "v2", "v3"],
        default="all",
        help="Model version to train (default: all).",
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=RAW_DATA_PATH,
        help="Path to raw Global Findex CSV dataset.",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=MODELS_DIR,
        help="Directory to save serialized model pipelines.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    selected = list(VERSION_SPECS.keys()) if args.version == "all" else [args.version]
    train_all(data_path=args.data, models_dir=args.models_dir, versions=selected)
