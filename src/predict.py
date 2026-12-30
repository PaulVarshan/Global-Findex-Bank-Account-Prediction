"""Inference and input validation module for trained Global Findex pipelines.

Usage (CLI):
    python -m src.predict --version v3 --age 32 --female 1 --educ 3 --inc_q 4 \
        --emp_in 1 --internet_use 1 --con1 1 --saved 1 --borrowed 0
"""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import pandas as pd

from src.config import (
    DEFAULT_MODEL_VERSION,
    MODELS_DIR,
    VALID_REGIONS,
    VERSION_SPECS,
)

FIELD_VALIDATORS = {
    "age": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool) and 15 <= v <= 100,
    "female": lambda v: v in (1, 2),
    "educ": lambda v: v in (1, 2, 3),
    "inc_q": lambda v: v in (1, 2, 3, 4, 5),
    "emp_in": lambda v: v in (1, 2),
    "urbanicity": lambda v: v in (1, 2),
    "internet_use": lambda v: v in (0, 1),
    "regionwb": lambda v: v in VALID_REGIONS,
    "con1": lambda v: v in (1, 2),
    "saved": lambda v: v in (0, 1),
    "borrowed": lambda v: v in (0, 1),
}

FIELD_ERROR_MESSAGES = {
    "age": "Age must be a number between 15 and 100 (Global Findex covers adults 15+).",
    "female": "Gender (female) must be 1 (Female) or 2 (Male).",
    "educ": "Education (educ) must be 1 (Primary or less), 2 (Secondary), or 3 (Tertiary or more).",
    "inc_q": "Income quintile (inc_q) must be an integer from 1 (Poorest 20%) to 5 (Richest 20%).",
    "emp_in": "Employment status (emp_in) must be 1 (In workforce) or 2 (Out of workforce).",
    "urbanicity": "Urbanicity must be 1 (Rural) or 2 (Urban).",
    "internet_use": "Internet usage (internet_use) must be 0 (No) or 1 (Yes).",
    "regionwb": f"Region (regionwb) must be one of: {', '.join(VALID_REGIONS)}.",
    "con1": "Mobile phone ownership (con1) must be 1 (Yes) or 2 (No).",
    "saved": "Saved money (saved) must be 0 (No) or 1 (Yes).",
    "borrowed": "Borrowed money (borrowed) must be 0 (No) or 1 (Yes).",
}


def validate_input(data: Dict[str, Any], model_version: str) -> List[str]:
    """Validate that all required fields for `model_version` are present and valid."""
    if not isinstance(data, dict):
        return ["Input payload must be a JSON object."]

    if model_version not in VERSION_SPECS:
        return [
            f"Invalid model_version '{model_version}'. "
            f"Choose from: {', '.join(VERSION_SPECS.keys())}."
        ]

    required_fields = VERSION_SPECS[model_version]["features"]
    errors: List[str] = []

    for field in required_fields:
        if field not in data or data[field] is None or data[field] == "":
            errors.append(f"Missing required field: '{field}'.")
            continue
        if not FIELD_VALIDATORS[field](data[field]):
            errors.append(FIELD_ERROR_MESSAGES[field])

    return errors


def _is_git_lfs_pointer(filepath: Path) -> bool:
    """Detect an unpulled Git LFS pointer file before attempting joblib.load."""
    if filepath.stat().st_size > 1024:
        return False
    try:
        header = filepath.read_bytes()[:40]
        return header.startswith(b"version https://git-lfs.github.com/spec")
    except OSError:
        return False


class BankAccountPredictor:
    """Loads saved scikit-learn pipelines and produces validated predictions."""

    def __init__(self, models_dir: Path | str = MODELS_DIR):
        self.models_dir = Path(models_dir)
        self.models: Dict[str, Any] = {}
        self.load_errors: Dict[str, str] = {}
        self._load_all_models()

    def _load_all_models(self) -> None:
        for version, spec in VERSION_SPECS.items():
            for model_key, meta in spec["models"].items():
                filepath = self.models_dir / meta["filename"]
                if not filepath.exists():
                    self.load_errors[model_key] = f"Missing file: {filepath}"
                    continue
                if _is_git_lfs_pointer(filepath):
                    self.load_errors[model_key] = (
                        f"{filepath.name} is an unpulled Git LFS pointer. "
                        "Run `git lfs pull` or retrain with `python -m src.train`."
                    )
                    continue
                self.models[model_key] = joblib.load(filepath)

    def predict(
        self, data: Dict[str, Any], model_version: str = DEFAULT_MODEL_VERSION
    ) -> Tuple[Dict[str, Any], List[str]]:
        """Validate input and run inference for every model in `model_version`.

        Returns:
            (results_dict, errors_list)
        """
        errors = validate_input(data, model_version)
        if errors:
            return {}, errors

        spec = VERSION_SPECS[model_version]
        feature_cols = spec["features"]
        input_df = pd.DataFrame([{col: data[col] for col in feature_cols}])

        results: Dict[str, Any] = {}
        for model_key, meta in spec["models"].items():
            if model_key not in self.models:
                detail = self.load_errors.get(model_key, "Model artifact not loaded.")
                return {}, [f"Model '{model_key}' unavailable: {detail}"]

            pipeline = self.models[model_key]
            pred = int(pipeline.predict(input_df)[0])
            prob = float(pipeline.predict_proba(input_df)[0][1])

            results[meta["label"]] = {
                "prediction": pred,
                "label": "Likely to have account" if pred == 1 else "Unlikely to have account",
                "probability": round(prob, 4),
            }

        return results, []


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Predict bank account ownership using a trained Global Findex model."
    )
    parser.add_argument("--version", choices=["v1", "v2", "v3"], default=DEFAULT_MODEL_VERSION)
    parser.add_argument("--age", type=int, required=True)
    parser.add_argument("--female", type=int, choices=[1, 2], required=True, help="1=Female, 2=Male")
    parser.add_argument("--educ", type=int, choices=[1, 2, 3], required=True)
    parser.add_argument("--inc_q", type=int, choices=[1, 2, 3, 4, 5], required=True)
    parser.add_argument("--emp_in", type=int, choices=[1, 2], required=True, help="1=In workforce, 2=Out")
    parser.add_argument("--internet_use", type=int, choices=[0, 1], required=True)
    parser.add_argument("--urbanicity", type=int, choices=[1, 2], help="1=Rural, 2=Urban (v1/v2)")
    parser.add_argument("--regionwb", type=str, help="World Bank region (v1)")
    parser.add_argument("--con1", type=int, choices=[1, 2], help="1=Has phone, 2=No phone (v3)")
    parser.add_argument("--saved", type=int, choices=[0, 1], help="Saved in past year (v3)")
    parser.add_argument("--borrowed", type=int, choices=[0, 1], help="Borrowed in past year (v3)")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    payload = {k: v for k, v in vars(args).items() if k != "version" and v is not None}
    predictor = BankAccountPredictor()
    results, errors = predictor.predict(payload, model_version=args.version)
    if errors:
        print(json.dumps({"errors": errors}, indent=2))
        raise SystemExit(1)
    print(json.dumps({"model_version": args.version, "results": results}, indent=2))
