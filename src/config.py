"""Central configuration for paths, feature sets, and Global Findex codebook definitions."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_PATH = DATA_DIR / "raw" / "dataset.csv"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

TARGET_COL = "account"
TEST_SIZE = 0.2
RANDOM_STATE = 42
MAX_NULL_RATIO = 0.5

VALID_REGIONS = [
    "High income",
    "Sub-Saharan Africa (excluding high income)",
    "Europe & Central Asia (excluding high income)",
    "Latin America & Caribbean (excluding high income)",
    "East Asia & Pacific (excluding high income)",
    "Middle East & North Africa (excluding high income)",
    "South Asia",
]

# Columns excluded due to direct target leakage (documented in feature selection)
LEAKAGE_COLUMNS = [
    "account_fin",
    "account_mob",
    "dig_account",
    "receive_wages",
    "pay_utilities",
    "anydigpayment",
]

# Feature specifications per experiment version
VERSION_SPECS = {
    "v1": {
        "name": "Version 1 - Baseline (Demographic + Region)",
        "description": (
            "Baseline model using 8 demographic and socioeconomic features, "
            "including World Bank region (regionwb)."
        ),
        "features": [
            "age",
            "female",
            "educ",
            "inc_q",
            "emp_in",
            "urbanicity",
            "internet_use",
            "regionwb",
        ],
        "categorical_cols": [
            "regionwb",
            "educ",
            "inc_q",
            "urbanicity",
            "female",
            "emp_in",
        ],
        "numeric_cols": ["age", "internet_use"],
        "models": {
            "v1_logistic": {
                "algorithm": "logistic",
                "label": "Logistic Regression",
                "filename": "model_v1_logistic.pkl",
            },
            "v1_randomforest": {
                "algorithm": "random_forest",
                "label": "Random Forest",
                "filename": "model_v1_randomforest.pkl",
            },
        },
    },
    "v2": {
        "name": "Version 2 - No Region (Ablation Study)",
        "description": (
            "Ablation experiment removing regionwb to measure reliance on "
            "geographic proxies and evaluate cross-region generalization."
        ),
        "features": [
            "age",
            "female",
            "educ",
            "inc_q",
            "emp_in",
            "urbanicity",
            "internet_use",
        ],
        "categorical_cols": [
            "educ",
            "inc_q",
            "urbanicity",
            "female",
            "emp_in",
        ],
        "numeric_cols": ["age", "internet_use"],
        "models": {
            "v2_logistic": {
                "algorithm": "logistic",
                "label": "Logistic Regression",
                "filename": "model_v2_logistic.pkl",
            },
            "v2_randomforest": {
                "algorithm": "random_forest",
                "label": "Random Forest",
                "filename": "model_v2_randomforest.pkl",
            },
        },
    },
    "v3": {
        "name": "Version 3 - Behavioral (Final Recommended Model)",
        "description": (
            "Replaces regional shortcuts and low-signal urbanicity with "
            "behavioral indicators (mobile phone ownership, saving, and borrowing)."
        ),
        "features": [
            "age",
            "female",
            "educ",
            "inc_q",
            "emp_in",
            "internet_use",
            "con1",
            "saved",
            "borrowed",
        ],
        "categorical_cols": [
            "female",
            "educ",
            "inc_q",
            "emp_in",
            "internet_use",
            "con1",
            "saved",
            "borrowed",
        ],
        "numeric_cols": ["age"],
        "models": {
            "v3_behavioral": {
                "algorithm": "logistic",
                "label": "Logistic Regression",
                "filename": "model_v3_behavioral.pkl",
            },
        },
    },
}

DEFAULT_MODEL_VERSION = "v3"

# Global Findex 2024 codebook mappings for human-readable labels
CODEBOOK_LABELS = {
    "female": {1: "Female", 2: "Male"},
    "educ": {
        1: "Primary education or less",
        2: "Secondary education",
        3: "Tertiary education or more",
    },
    "inc_q": {
        1: "Poorest 20%",
        2: "Second 20%",
        3: "Middle 20%",
        4: "Fourth 20%",
        5: "Richest 20%",
    },
    "emp_in": {1: "In workforce", 2: "Out of workforce"},
    "urbanicity": {1: "Rural", 2: "Urban"},
    "internet_use": {0: "No", 1: "Yes"},
    "con1": {1: "Yes (owns mobile phone)", 2: "No"},
    "saved": {0: "No", 1: "Yes"},
    "borrowed": {0: "No", 1: "Yes"},
    "account": {0: "No bank/financial account", 1: "Has bank/financial account"},
}
