# Global Findex Bank Account Ownership Prediction

An end-to-end machine learning project and interactive Flask web application that predicts whether an adult (age 15+) owns a bank or mobile money account using **World Bank Global Findex 2024** microdata (`144,090` respondents across `140` economies).

Beyond prediction, this repository demonstrates a disciplined ML workflow: screening 199 raw survey columns down to leakage-free feature sets, comparing Logistic Regression and Random Forest under class imbalance, running a geographic-proxy ablation study (`regionwb`), and redesigning features around interpretable behavioral signals.

---

## 1. Project Overview

This project implements a complete, reproducible tabular binary classification pipeline:

1. **Exploratory Data Analysis** — missing-value profiling, class imbalance inspection, and socioeconomic/behavioral ownership trends.
2. **Leakage-Free Preprocessing & Feature Engineering** — null screening (`199 → 56`), target-leakage exclusion, survey non-response cleaning, and `ColumnTransformer` pipelines fit strictly on training data.
3. **Iterative Model Experimentation** — Logistic Regression vs Random Forest across three feature iterations:
   - **V1 (Baseline):** 8 demographic & socioeconomic features including World Bank region (`regionwb`).
   - **V2 (No-Region Ablation):** 7 features removing `regionwb` to test cross-region generalization.
   - **V3 (Behavioral — Recommended Final Model):** 9 features replacing regional shortcuts with mobile phone ownership (`con1`), saving (`saved`), and borrowing (`borrowed`).
4. **Comprehensive Evaluation** — accuracy, balanced accuracy, precision/recall/F1 for both classes, ROC-AUC, confusion matrices, and coefficient analysis.
5. **Interactive Deployment & CLI Inference** — a reusable `src.predict` module and a Flask + Tailwind CSS web application allowing side-by-side exploration of all three model versions.

---

## 2. Problem Statement

Roughly **1.4 billion adults worldwide** remain unbanked, limiting their ability to save safely, receive wages or transfers, build credit, and absorb financial shocks. In the Global Findex 2024 dataset, **26.2%** of surveyed adults (`37,778` respondents) lack a formal financial or mobile money account.

Predicting account ownership — and understanding *which* individual characteristics drive exclusion — helps policymakers, NGOs, and fintech organizations identify underbanked populations and design targeted financial inclusion interventions.

---

## 3. Dataset

- **Source:** [World Bank Global Findex Database (2024 Microdata)](https://microdata.worldbank.org/index.php/catalog/global-findex)
- **Raw Dimensions:** `144,090` respondents (adults age 15+) × `199` columns across `140` economies
- **Target Variable:** `account` (`1` = Has financial or mobile money account: **73.8%**; `0` = No account: **26.2%**)
- **Raw Data Policy:** The 50 MB raw CSV is excluded from Git via `.gitignore` (`data/raw/`). See [`data/README.md`](data/README.md) for download instructions and the full codebook.

### Features Used Across Experiments

| Feature | Meaning (Global Findex Codebook) | V1 (8) | V2 (7) | V3 (9) |
|---|---|:---:|:---:|:---:|
| `age` | Respondent age (15–100) | ✓ | ✓ | ✓ |
| `female` | Gender (`1` = Female, `2` = Male) | ✓ | ✓ | ✓ |
| `educ` | Education (`1` = Primary or less, `2` = Secondary, `3` = Tertiary+) | ✓ | ✓ | ✓ |
| `inc_q` | Within-economy household income quintile (`1` = Poorest 20% … `5` = Richest 20%) | ✓ | ✓ | ✓ |
| `emp_in` | Workforce status (`1` = In workforce, `2` = Out of workforce) | ✓ | ✓ | ✓ |
| `internet_use` | Used internet in past 3 months (`0` = No, `1` = Yes) | ✓ | ✓ | ✓ |
| `urbanicity` | Residence area (`1` = Rural, `2` = Urban) | ✓ | ✓ | — |
| `regionwb` | World Bank region (7 categories) | ✓ | — | — |
| `con1` | Owns a mobile phone (`1` = Yes, `2` = No; invalid codes `3`/`4` removed) | — | — | ✓ |
| `saved` | Saved money in past 12 months (`0` = No, `1` = Yes) | — | — | ✓ |
| `borrowed` | Borrowed money in past 12 months (`0` = No, `1` = Yes) | — | — | ✓ |

![Target Distribution and Ownership Rates](reports/figures/feature_ownership_rates.png)

---

## 4. Technologies

- **Language:** Python 3.13
- **Data & ML:** `pandas`, `numpy`, `scikit-learn`, `joblib`
- **Visualization & Notebooks:** `matplotlib`, Jupyter Notebooks (`.ipynb`)
- **Web Application:** `Flask`, Tailwind CSS, vanilla JavaScript

---

## 5. ML Methodology & Repository Structure

### Leakage-Free Pipeline Design
- **Target Leakage Exclusion:** Columns directly tied to account ownership (`account_fin`, `account_mob`, `dig_account`, `receive_wages`, `pay_utilities`, `anydigpayment`) were removed before modeling.
- **Train/Test Isolation:** Every experiment performs an 80/20 train-test split (`random_state=42`) **before** fitting preprocessing. `OneHotEncoder(handle_unknown="ignore")` and `StandardScaler()` are bundled with the classifier inside a `scikit-learn` `Pipeline` so training, evaluation, CLI inference, and the Flask app execute the exact same transformations.
- **Class Imbalance Handling:** Because Class 0 (unbanked) is only 26.2% of respondents, final models use `class_weight="balanced"` to prioritize minority-class recall rather than optimizing naive accuracy.

### Repository Structure

```text
Global-Findex-Bank-Account-Prediction/
├── README.md
├── requirements.txt
├── .gitignore
├── .gitattributes
│
├── data/
│   └── README.md                        # Dataset provenance, download steps, codebook
│
├── notebooks/
│   ├── 01_data_exploration.ipynb        # EDA: missingness, class balance, ownership trends
│   ├── 02_data_preprocessing.ipynb      # Feature funnel, leakage exclusion, train-only fit
│   ├── 03_model_training.ipynb          # Training V1, V2, and V3 pipelines
│   └── 04_model_evaluation.ipynb        # Metrics, confusion matrices, ROC & coefficients
│
├── src/
│   ├── config.py                        # Paths, feature specs, Global Findex codebook
│   ├── preprocessing.py                 # Cleaning, null screening, ColumnTransformer builder
│   ├── train.py                         # Reproducible training CLI (`python -m src.train`)
│   ├── evaluate.py                      # Full evaluation + figure generator (`python -m src.evaluate`)
│   └── predict.py                       # Validated inference API & CLI (`python -m src.predict`)
│
├── models/
│   ├── model_v1_logistic.pkl            # V1 Baseline — Logistic Regression
│   ├── model_v1_randomforest.pkl        # V1 Baseline — Random Forest
│   ├── model_v2_logistic.pkl            # V2 No Region — Logistic Regression
│   ├── model_v2_randomforest.pkl        # V2 No Region — Random Forest
│   └── model_v3_behavioral.pkl          # V3 Behavioral — Final Recommended Model
│
├── app/
│   ├── app.py                           # Flask app (`/` UI, `/predict` JSON API, `/health`)
│   ├── templates/index.html             # Responsive Tailwind CSS interface
│   └── static/script.js                 # Dynamic model switcher & probability visualizer
│
└── reports/
    ├── model_results.md                 # Full experimental report & confusion matrices
    ├── metrics.json                     # Machine-readable verified test metrics
    └── figures/                         # Evaluation charts & UI screenshots
```

---

## 6. Results Summary

All results below were measured on held-out 20% test sets. Full classification reports, confusion matrices, ROC curves, and coefficient tables are in [`reports/model_results.md`](reports/model_results.md).

| Experiment | Features | Test N | Accuracy | Class-0 Precision | Class-0 Recall | Class-0 F1 | Macro F1 | ROC-AUC |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **V1: Logistic Regression (Balanced)** | 8 (incl. `regionwb`) | 27,274 | 73.21% | 0.501 | **0.781** | 0.610 | **0.703** | **0.821** |
| **V1: Random Forest (Balanced)** | 8 (incl. `regionwb`) | 27,274 | 73.42% | 0.504 | 0.593 | 0.545 | 0.679 | 0.763 |
| **V1: Random Forest (Default/Unbalanced)** | 8 (incl. `regionwb`) | 27,274 | **75.20%** | 0.543 | 0.488 | 0.514 | 0.674 | 0.768 |
| **V2: Logistic Regression (No Region)** | 7 (no `regionwb`) | 27,274 | 71.05% | 0.474 | 0.714 | 0.570 | 0.676 | 0.781 |
| **V2: Random Forest (No Region)** | 7 (no `regionwb`) | 27,274 | 71.34% | 0.475 | 0.637 | 0.544 | 0.668 | 0.743 |
| **V3: Behavioral Logistic Regression ★** | 9 behavioral (no region) | 19,493 | 71.28% | **0.582** | 0.704 | **0.637** | 0.700 | 0.780 |

### Why V3 Behavioral Logistic Regression Is Selected as the Final Model
1. **Accuracy alone was misleading:** Unbalanced Random Forest reached 75.20% accuracy but missed over half of all unbanked individuals (48.8% Class-0 recall). Balanced Logistic Regression improved unbanked recall by ~19–29 percentage points with stronger ROC-AUC.
2. **Eliminating regional shortcuts:** Removing `regionwb` (V1 → V2) reduced accuracy by 2.16 pp, confirming V1 relied heavily on macro-regional proxies (`High income` coefficient `+1.188`, `MENA` `−1.174`).
3. **Stronger unbanked F1 & interpretability:** Adding mobile phone ownership (`con1`), `saved`, and `borrowed` in **V3** delivered the highest unbanked precision (`0.582`) and unbanked F1-score (`0.637`), with transparent coefficients (~4 KB serialized model).

![Model Comparison](reports/figures/model_comparison.png)

---

## 7. Installation & Usage

### 1. Clone and Set Up Environment

```bash
git clone https://github.com/PaulVarshan/Global-Findex-Bank-Account-Prediction.git
cd Global-Findex-Bank-Account-Prediction

# Pull trained model files if stored via Git LFS
git lfs pull

python -m venv venv
# Windows:
venv\Scripts\activate
# macOS / Linux:
# source venv/bin/activate

pip install -r requirements.txt
```

### 2. Run the Web Application (Works Immediately with Included Models)

```bash
python app/app.py
```

Open **http://127.0.0.1:5000** in your browser.

You can also query the JSON API directly:

```bash
curl -X POST http://127.0.0.1:5000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "model_version": "v3",
    "age": 32,
    "female": 1,
    "educ": 3,
    "inc_q": 4,
    "emp_in": 1,
    "internet_use": 1,
    "con1": 1,
    "saved": 1,
    "borrowed": 0
  }'
```

### 3. Run Predictions via CLI

```bash
python -m src.predict --version v3 --age 32 --female 1 --educ 3 --inc_q 4 \
  --emp_in 1 --internet_use 1 --con1 1 --saved 1 --borrowed 0
```

### 4. Retrain & Re-Evaluate from Scratch

Download the Global Findex 2024 microdata to `data/raw/dataset.csv` (see [`data/README.md`](data/README.md)), then run:

```bash
# Train all pipelines (V1, V2, V3) and save to models/
python -m src.train

# Evaluate all models on held-out test sets and regenerate metrics & figures
python -m src.evaluate
```

---

## 8. Application Screenshots

The Flask web application lets users switch between V1 (Baseline), V2 (No Region), and V3 (Behavioral) models, dynamically adapts the form inputs, validates all fields against the Global Findex codebook, and displays predicted probabilities.

![Flask Application — Model Selector and Prediction Interface](reports/figures/app_ui_preview.png)

---

## 9. Limitations & Future Work

- **Missing-Value Drop in V3:** `saved` and `borrowed` are missing for 41,136 respondents in the raw survey; current preprocessing uses listwise deletion (`dropna()`), reducing V3's sample from 144,090 to 97,465 rows and making V3's test split different from V1/V2. Exploring missing-value indicators or imputation is a natural next step.
- **No Hyperparameter Search or Cross-Validation Yet:** Models use fixed defaults (`class_weight="balanced"`, `n_estimators=100`, single 80/20 split). Adding stratified k-fold cross-validation, threshold tuning, and regularized tree models (LightGBM / HistGradientBoosting) could further improve calibration and recall.
- **Unweighted Training:** Global Findex provides respondent sampling weights (`wgt`) for population-representative estimates; incorporating `sample_weight` during training and evaluation is planned for future work.
- **Cross-Sectional Snapshot:** Trained on 2024 survey microdata; temporal drift across future Global Findex waves is not yet evaluated.
- **Correlation vs Causation:** Logistic Regression coefficients reflect statistical associations in survey responses, not causal effects of interventions.
