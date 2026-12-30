# Model Evaluation & Experiment Results

This report documents all machine learning experiments conducted on the **World Bank Global Findex 2024** dataset (`144,090` respondents, `199` raw columns) to predict adult financial account ownership (`account`: `1` = Has Account, `0` = No Account).

All metrics below are computed on **held-out 20% test sets** (`random_state=42`) using leakage-free `scikit-learn` `Pipeline` objects (`OneHotEncoder` + `StandardScaler` fit strictly on the training split). Machine-readable metrics are stored in [`metrics.json`](metrics.json).

---

## 1. Feature Engineering Progression (199 → 8 → 7 → 9 Features)

| Stage | Features | Description & Motivation |
|---|---:|---|
| **Raw Dataset** | 199 | Global Findex 2024 microdata covering demographics, payments, savings, borrowing, phone/internet use, and survey metadata. |
| **Null Screening** | 56 | Dropped 143 columns with >50% missing values (mostly conditional follow-up questions). |
| **Leakage Filtering** | — | Explicitly excluded columns directly tied to account ownership (`account_fin`, `account_mob`, `dig_account`, `receive_wages`, `pay_utilities`, `anydigpayment`). |
| **V1 — Baseline** | 8 | `age`, `female`, `educ`, `inc_q`, `emp_in`, `urbanicity`, `internet_use`, `regionwb`. Established baseline performance across 136,370 complete rows. |
| **V2 — No Region (Ablation)** | 7 | Removed `regionwb` from V1 (same 136,370 rows & identical split) to quantify dependence on geographic proxies. |
| **V3 — Behavioral (Final)** | 9 | Dropped `regionwb` (regional shortcut) and `urbanicity` (minimal marginal signal); added behavioral features `con1` (mobile phone), `saved`, and `borrowed`; removed invalid `con1` non-response codes (`3`, `4`). Retained 97,465 complete rows. |

---

## 2. Full Experiment Comparison (Held-Out Test Sets)

Class **0** = Unbanked (minority class, 26.2% of raw dataset) · Class **1** = Has Account (majority class, 73.8%).

| Experiment | Feature Set | Test N | Accuracy | Balanced Acc | Class-0 Prec | Class-0 Recall | Class-0 F1 | Class-1 Prec | Class-1 Recall | Class-1 F1 | Macro F1 | ROC-AUC |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **V1: Logistic Regression (Balanced)** | 8 feat. (incl. `regionwb`) | 27,274 | 73.21% | **74.77%** | 0.501 | **0.781** | 0.610 | **0.899** | 0.714 | 0.796 | **0.703** | **0.821** |
| **V1: Random Forest (Balanced)** | 8 feat. (incl. `regionwb`) | 27,274 | 73.42% | 68.95% | 0.504 | 0.593 | 0.545 | 0.840 | 0.786 | 0.812 | 0.679 | 0.763 |
| **V1: Random Forest (Default/Unbalanced)** | 8 feat. (incl. `regionwb`) | 27,274 | **75.20%** | 66.84% | 0.543 | 0.488 | 0.514 | 0.819 | **0.849** | **0.834** | 0.674 | 0.768 |
| **V2: Logistic Regression (No Region)** | 7 feat. (no `regionwb`) | 27,274 | 71.05% | 71.17% | 0.474 | 0.714 | 0.570 | 0.871 | 0.709 | 0.782 | 0.676 | 0.781 |
| **V2: Random Forest (No Region)** | 7 feat. (no `regionwb`) | 27,274 | 71.34% | 68.91% | 0.475 | 0.637 | 0.544 | 0.847 | 0.742 | 0.791 | 0.668 | 0.743 |
| **V3: Behavioral Logistic Regression** ★ | 9 behavioral (no region) | 19,493 | 71.28% | 71.09% | **0.582** | 0.704 | **0.637** | 0.813 | 0.717 | 0.762 | 0.700 | 0.780 |

> **Comparability Note:** V1 and V2 share the exact same 136,370 rows and 27,274-row test split, making V1 vs V2 a strict controlled ablation. V3 is evaluated on 19,493 test rows because `saved` and `borrowed` have 41,136 missing entries in the raw survey.

![Model Comparison](figures/model_comparison.png)

---

## 3. Confusion Matrices

| Model | True Neg (Unbanked → Unbanked) | False Pos (Unbanked → Banked) | False Neg (Banked → Unbanked) | True Pos (Banked → Banked) |
|---|---:|---:|---:|---:|
| **V1: Logistic Regression (Balanced)** | 5,725 | 1,602 | 5,705 | 14,242 |
| **V1: Random Forest (Balanced)** | 4,345 | 2,982 | 4,268 | 15,679 |
| **V1: Random Forest (Unbalanced)** | 3,573 | 3,754 | 3,010 | 16,937 |
| **V2: Logistic Regression (No Region)** | 5,235 | 2,092 | 5,805 | 14,142 |
| **V2: Random Forest (No Region)** | 4,664 | 2,663 | 5,153 | 14,794 |
| **V3: Behavioral Logistic Regression** | 4,915 | 2,062 | 3,537 | 8,979 |

![Confusion Matrices](figures/confusion_matrices.png)

---

## 4. ROC Curves & Ranking Quality

![ROC Curves](figures/roc_curves.png)

---

## 5. Key Experimental Findings

### Finding 1 — Why Accuracy Alone Is Misleading
The default unbalanced Random Forest achieved the highest headline accuracy (**75.20%**), yet missed **more than half** of all unbanked respondents (**48.8%** Class-0 recall, 3,754 false positives). Even with `class_weight="balanced"`, Random Forest achieved **73.42%** accuracy with only **59.3%** Class-0 recall and **0.763** ROC-AUC.

By contrast, balanced Logistic Regression achieved **73.21%** accuracy while detecting **78.1%** of unbanked individuals (+18.8 percentage points higher Class-0 recall) and a substantially higher **0.821** ROC-AUC. For financial inclusion use cases — where the goal is identifying underbanked populations — Logistic Regression clearly outperforms Random Forest.

### Finding 2 — Regional Shortcut Learning (`regionwb` Ablation)
Inspecting V1 Logistic Regression coefficients revealed that geographic region dominated the model's log-odds:
- `regionwb = High income`: **+1.188** (largest positive coefficient)
- `regionwb = Middle East & North Africa (excl. high income)`: **−1.174** (largest negative coefficient)
- `regionwb = South Asia`: **+0.744**

Removing `regionwb` in **V2** on the exact same train/test split reduced accuracy by **−2.16 pp** for Logistic Regression (`73.21% → 71.05%`) and **−2.08 pp** for Random Forest (`73.42% → 71.34%`), while ROC-AUC fell from `0.821` to `0.781`. This confirmed that V1 relied heavily on macro-regional proxies rather than individual traits.

### Finding 3 — Behavioral Signals & Final Model Selection
Replacing `regionwb` and low-impact `urbanicity` with individual financial/digital behavior (`con1`, `saved`, `borrowed`) in **V3 Behavioral Logistic Regression** produced:
- **Best Class-0 (Unbanked) Precision (0.582)** and **Best Class-0 F1-score (0.637)** across all experiments
- Strong balanced recall (**70.4%** unbanked / **71.7%** banked) and **0.780** ROC-AUC without any geographic features
- Transparent, domain-consistent coefficients (below)

![V3 Feature Coefficients](figures/v3_feature_coefficients.png)

| Direction | Top V3 Behavioral Predictors (Log-Odds Coefficient) |
|---|---|
| **Increases likelihood of account** | Tertiary education (`+0.755`), Saved money (`+0.509`), Age (`+0.376`), Owns mobile phone (`+0.355`), Internet user (`+0.272`), Richest income quintile (`+0.228`), In workforce (`+0.228`), Borrowed money (`+0.155`) |
| **Decreases likelihood of account** | Primary education or less (`−0.735`), Did not save (`−0.539`), No mobile phone (`−0.385`), No internet (`−0.302`), Out of workforce (`−0.258`) |

---

## 6. Final Model Decision

**Selected Final Model:** **V3 Behavioral Logistic Regression** (`models/model_v3_behavioral.pkl`)

- **Why Logistic Regression over Random Forest:** Higher minority-class recall (+11–19 pp), superior ROC-AUC (+0.04–0.06), tiny serialized footprint (~4 KB vs ~40–60 MB), instant inference, and directly interpretable log-odds coefficients.
- **Why V3 over V1/V2:** Avoids geographic shortcut learning (`regionwb`), achieves the highest Class-0 F1 (`0.637`), and learns actionable socioeconomic and behavioral drivers of financial inclusion. V1 and V2 models are preserved in the Flask Explorer so reviewers can compare how geographic vs behavioral features change predictions in real time.
