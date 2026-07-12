# Predicting Household Income and Tenure from the American Housing Survey 2023
**ML 7501 Applied Machine Learning**

## Project Overview

Two supervised learning tasks on the AHS 2023 National PUF v1.1 (48,527 occupied housing units):

- **Regression** — predict log household income (`LOG_HINCP`) from housing characteristics and demographics
- **Classification** — predict tenure (`OWNER`: 1 = owner, 0 = renter) from housing structure and cost features

Best results: Regression R² = 0.334 (XGBoost Version B), Classification AUC = 0.974 (XGBoost Tuned).

---

## Repository Structure

```
project/
├── data/
│   ├── raw/                    # original AHS 2023 PUF files (not included — see below)
│   ├── processed/              # M3 output: feature matrices, targets, splits
│   └── results/                # M4/M5 output: baseline and tuned results CSVs, summary JSON
├── models/                     # M5 output: pickled best models
├── milestone1.ipynb            # data loading, joining, EDA
├── milestone2.ipynb            # feature engineering, leakage analysis, EDA continuation
├── milestone3.ipynb            # preprocessing, encoding, train/test split
├── milestone4.ipynb            # baseline model training and evaluation
├── milestone5.ipynb            # hyperparameter tuning and final model selection
├── FinalProject_Report.pdf     # written report
├── AHS_ML_Presentation.pptx    # presentation slides
└── README.md
```

---

## Dataset

**American Housing Survey 2023 National PUF v1.1** — U.S. Census Bureau

Download from: https://www.census.gov/programs-surveys/ahs/data/2023/ahs-2023-public-use-file--puf-/ahs-2023-national-public-use-file--puf-.html

Download the following files and place them in `data/raw/`:

| File | Description |
|------|-------------|
| `household.csv` | Primary file — 55,669 housing units |
| `person.csv` | Individual-level records, one-to-many with household |
| `mortgage.csv` | Mortgage records (excluded from modeling — owner-only) |
| `project.csv` | Project records (excluded from modeling — owner-only) |

---

## Setup

**Python version:** 3.10+

Install dependencies:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn xgboost lightgbm catboost jupyter
```

---

## Running the Notebooks

Run in order — each milestone saves outputs consumed by the next:

```bash
jupyter notebook milestone1.ipynb   # EDA and data joining → saves master_m1_checkpoint.csv
jupyter notebook milestone2.ipynb   # feature analysis, leakage detection → saves master_m2_checkpoint.csv
jupyter notebook milestone3.ipynb   # preprocessing, splits → saves data/processed/
jupyter notebook milestone4.ipynb   # baseline models → saves data/results/baseline_*.csv
jupyter notebook milestone5.ipynb   # tuning, final models → saves data/results/tuned_*.csv, data/models/
```

Each notebook is self-contained and documents its own deferred steps.

---

## Pipeline Summary

| Milestone | Key Steps |
|-----------|-----------|
| M1 | Load AHS PUF files, join on CONTROL key, aggregate person.csv to household level, initial EDA |
| M2 | Missing value analysis, REPWEIGHT exclusion, leakage identification (PERPOVLVL, FINCP, HOWBUY), target variable analysis |
| M3 | Feature classification, dataset fork (reg/clf), encoding, structural fill, feature engineering, 80/20 split, imputation, scaling |
| M4 | 5 baseline models per task (Linear/Logistic, Random Forest, XGBoost, LightGBM, CatBoost), ablation study (Version A vs B) |
| M5 | RandomizedSearchCV tuning (20 iter, 3-fold CV), Ridge/Lasso replace Linear Regression, final model selection |

---

## Key Decisions

**Leakage removal:** `PERPOVLVL` (r=0.746 with income), `FINCP`, `HOWBUY` excluded from all models. 23 owner-only and 7 renter-only columns dropped from classification fork.

**Log transform:** Raw `HINCP` skewness = 6.80. Log transform reduces to −1.19. Non-positive values set to 1 before transform (`log(1) = 0`).

**Structural fill:** Owner-only NaNs filled with 0 for renters in regression (correct domain value — renters have no mortgage). Happens before split — domain correction, not imputation.

**Impute after split:** Median imputation fitted on train only, applied to test. Prevents test set statistics from leaking into training.

**Ablation study:** Version A (housing only) vs Version B (housing + person demographics). Version B outperforms by +0.016 R² across all models.

---

## Results

### Regression (XGBoost Version B — Tuned)

| Metric | Value |
|--------|-------|
| Test R² | 0.334 |
| MAE | $55,216 |
| Overfit | 0.054 |

### Classification (XGBoost — Tuned)

| Metric | Value |
|--------|-------|
| AUC | 0.974 |
| Accuracy | 91.9% |
| F1 (weighted) | 0.919 |
| Overfit | 0.022 |

---

## References

- U.S. Census Bureau. (2024). *American Housing Survey 2023: National Public Use File v1.1.* https://www.census.gov/programs-surveys/ahs/data/2023/
- Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. *KDD 2016.*
- Ke, G., et al. (2017). LightGBM: A highly efficient gradient boosting decision tree. *NeurIPS 30.*
- Prokhorenkova, L., et al. (2018). CatBoost: Unbiased boosting with categorical features. *NeurIPS 31.*
- Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. *JMLR, 12*, 2825–2830.
