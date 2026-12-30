# Dataset Documentation — Global Findex 2024 Microdata

## Source & Access

This project uses individual-level survey microdata from the **World Bank Global Findex Database (2024 edition)**, collected in collaboration with the Gallup World Poll.

The raw CSV (~50 MB) is excluded from Git via `.gitignore` (`data/raw/`) to keep the repository lightweight and respect World Bank Microdata distribution terms.

### How to Obtain the Data

1. Visit the **World Bank Microdata Library** Global Findex collection:
   - https://microdata.worldbank.org/index.php/catalog/global-findex
   - https://www.worldbank.org/en/publication/globalfindex
2. Download the Global Findex 2024 individual-level microdata CSV.
3. Place the file at:
   ```text
   data/raw/dataset.csv
   ```

> **Note:** Trained model artifacts are already included in `models/`, so you can run predictions and the Flask web app immediately without downloading the raw dataset. You only need `data/raw/dataset.csv` to re-run EDA notebooks, retrain models (`python -m src.train`), or regenerate evaluation metrics (`python -m src.evaluate`).

---

## Dataset Summary

| Property | Value |
|---|---|
| Survey Year | 2024 |
| Total Respondents | 144,090 adults (age 15+) |
| Economies Covered | 140 |
| Raw Features | 199 columns (56 with ≤50% missing values; 143 with >50% missing values) |
| Target Variable | `account` — Has a financial or mobile money account (`1` = Yes, `0` = No) |
| Target Distribution | `1` (Has account): 106,312 (**73.8%**) · `0` (No account): 37,778 (**26.2%**) |

---

## Selected Feature Dictionary

| Column | Type | Missing (Raw) | Global Findex Codebook Meaning | Used In |
|---|---|---:|---|---|
| `age` | Numeric | 0 | Respondent age in years (`15`–`100`, mean `43.1`) | V1, V2, V3 |
| `female` | Categorical | 0 | Gender: `1` = Female, `2` = Male | V1, V2, V3 |
| `educ` | Categorical | 588 | Education: `1` = Primary or less, `2` = Secondary, `3` = Tertiary or more | V1, V2, V3 |
| `inc_q` | Categorical | 1,020 | Within-economy household income quintile (`1` = Poorest 20% … `5` = Richest 20%) | V1, V2, V3 |
| `emp_in` | Categorical | 4,020 | Workforce status: `1` = In workforce, `2` = Out of workforce | V1, V2, V3 |
| `urbanicity` | Categorical | 2,526 | Area of residence: `1` = Rural, `2` = Urban | V1, V2 |
| `internet_use` | Binary | 0 | Used internet in past 3 months: `0` = No, `1` = Yes | V1, V2, V3 |
| `regionwb` | Categorical | 0 | World Bank region (7 categories, incl. `High income`) | V1 |
| `con1` | Categorical | 0 | Owns a mobile phone: `1` = Yes, `2` = No (`3` = Don't know, `4` = Refused — removed in V3) | V3 |
| `saved` | Binary | 41,136 | Saved money in past 12 months: `0` = No, `1` = Yes | V3 |
| `borrowed` | Binary | 41,136 | Borrowed money in past 12 months: `0` = No, `1` = Yes | V3 |
| `account` | Binary Target | 0 | Has an account at a financial institution or mobile money provider: `0` = No, `1` = Yes | Target |

---

## Excluded Target-Leakage Columns

Several columns in the raw dataset directly encode or depend on account ownership and were intentionally excluded from all models to prevent data leakage:

- `account_fin` (has an account at a financial institution — direct component of target)
- `account_mob` (has a mobile money account — direct component of target)
- `dig_account` (has a digitally enabled account — subset of target)
- `receive_wages`, `pay_utilities`, `anydigpayment` (digital payment flows closely tied to account usage)

---

## Sample Sizes After Cleaning

| Experiment Version | Features | Rows Retained | Train Split (80%) | Test Split (20%) |
|---|---:|---:|---:|---:|
| **V1** (Baseline + Region) | 8 | 136,370 | 109,096 | 27,274 |
| **V2** (No Region Ablation) | 7 | 136,370 | 109,096 | 27,274 |
| **V3** (Behavioral) | 9 | 97,465 | 77,972 | 19,493 |

*(V3 has fewer rows because `saved` and `borrowed` have 41,136 missing entries in the raw survey, and 52 rows with non-response `con1` codes 3/4 are removed.)*
