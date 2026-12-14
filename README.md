# Data Hunters – SE3513 ML Project

Estimating contract prices in EU public procurement and flagging tenders that cost far more than predicted.

**Team:** Tuba Arpaçay (data cleaning & EDA) · Esma Gül Baş (modeling) · İrem Çakmak (analysis & interpretation)

## Results at a glance
- LightGBM predicts the log award value from pre-tender features with **R² = 0.58** on the test set (baseline: 0.27)
- The top 1% of residuals gives a review list of **1,391 notices** that cost at least 61× their prediction
- Half of the list is explained: **428 data errors**, **275 genuinely large projects**; 685 still need review, 3 confirmed suspicious by hand
- The model relies mostly on **lot count, what is bought (CPV) and GPA coverage**, but cannot see what each lot contains

## Repository structure
| File | Content | Author |
| --- | --- | --- |
| `01_data_cleaning.ipynb` | Loading, column decisions, cleaning | Tuba |
| `01_eda.ipynb` | Exploratory analysis, data quality flags | Tuba |
| `02_modeling.ipynb` | Pipeline, baseline, Ridge, Random Forest, LightGBM, experiments | Esma |
| `03_analysis.ipynb` | Residuals, review list, manual review, permutation importance, SHAP | İrem |
| `reports/` | Result tables (CSV) | all |
| `reports/figures/` | Figures (`01–05`: EDA, `fig_*`: modeling and analysis) | all |

## Setup
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```
`02_modeling` and `03_analysis` were run on Google Colab and also need `lightgbm` and `shap`. The saved model was trained with scikit-learn 1.6.1. Data and model files are shared via Google Drive (`Data Hunters/`), not stored in this repository.

## Data
- Source: OpenML ID 42163 (public_procurement, version 6), TED Contract Award Notices 2015
- Raw file: `data/raw_public_procurement.parquet` (Google Drive), MD5 `6a72ecce154c09b1956bb87de94e9443`
- One row = one lot of a contract notice

## Clean data
- File: `data/clean_public_procurement.parquet` (Google Drive), MD5 `0eab8eb71af6503ede35b2e461a1041d`
- 365,203 rows × 22 columns (removed 199,954 rows without award value and 6 rows with zero value)
- Group IDs: `data/group_ids.parquet` (same row order, 111,479 unique notices), used for the group-based train/test split
- Column decisions and reasons: `reports/column_decisions.csv` (post-award columns removed to avoid leakage)
- Derived columns: `cpv_div` (2-digit CPV division), `nuts2` (NUTS-2 region)
- Not applied here (fitted on training data only): imputation, encoding, log transform

## Data quality flags (from EDA)
- File: `data/quality_flags.parquet` (Google Drive), same row order as the clean data
- **Not model features:** they are derived from the target (leakage). Used only for analysis and interpretation
- `is_repeated_value`: 8,683 rows in notices where every lot has exactly the same value (likely copied totals)
- `is_suspect_low`: 17,052 rows below €100 (likely unit prices); 769 of them below €1
- `is_suspect_high`: 10 manually reviewed records, see `reports/top20_review.csv`
- Figures: `reports/figures/01–05`

## Modeling
- Target: `log1p(award_value_euro)`; rows below €100 removed → **348,151 lots**
- Split by notice (`GroupShuffleSplit`, 80/20): 279,299 train / 68,852 test lots, no notice in both
- Tuning and evaluation with 5-fold `GroupKFold` on the training set
- All preprocessing in one scikit-learn `Pipeline` (median / "missing" imputation, one-hot for low-cardinality columns, target encoding for `main_activity`, `nuts2`, `cpv_group`)

| Model | CV RMSE (log) | Test RMSE (log) | Test R² (log) | Median abs. error (€) |
| --- | --- | --- | --- | --- |
| Baseline (median per CPV division) | 2.235 | 2.256 | 0.271 | 58,073 |
| Ridge | 1.902 | 1.887 | 0.490 | 39,190 |
| Random Forest | 1.748 | 1.706 | 0.583 | 34,955 |
| **LightGBM (final)** | 1.754 | **1.704** | **0.584** | **34,742** |

Random Forest and LightGBM are within 0.006 RMSE of each other (Random Forest is slightly better in cross-validation, LightGBM slightly better on the test set). LightGBM was kept because it trained about nine times faster in cross-validation (131 s vs 1,230 s) and is faster to explain with SHAP.

**Experiments** (5-fold CV on the training set):
- Low-value filter (`reports/experiment_low_value_filter.csv`): removing lots below €100 from training gives the lowest CV RMSE (1.733 vs 1.755 without a filter)
- Full 8-digit CPV code (`reports/experiment_full_cpv.csv`): no improvement (1.759 vs 1.754)
- Tender title as TF-IDF features (`reports/experiment_title_tfidf.csv`): small improvement (1.735 vs 1.754), mostly for medical supplies (CPV 33)

Outputs (Google Drive, `modeling/`): `best_model.joblib`, `test_set.parquet`, `predictions_residuals.parquet` (out-of-fold predictions for training lots), `model_results.csv`. Figure: `reports/figures/fig_models_rmse.png`

## Analysis: review list and feature importance
- Residual: `log1p(actual) − log1p(predicted)`; positive = more expensive than predicted. All 348,151 lots are scored by a model that never saw them
- Cut-offs (notices flagged / hand-flagged suspects caught):

| Cut-off | Actual ≥ predicted × | Notices | Suspects caught | Use |
| --- | --- | --- | --- | --- |
| residual > 2.3 | 10 | 10,699 | 10 / 10 | watch list |
| top 1% | 61 | 1,391 | 5 / 10 | **review list** |
| robust z > 3.5 | 230 | 307 | 5 / 10 | priority tier |

- Review list classes (`reports/review_list_notices.csv`): 428 data error / not a real award value, 275 explainable large project, 685 unexplained (needs review), 3 genuinely suspicious
- Signals rise towards the top of the list: framework agreements 19% → 41% → 53%, values repeated across lots 2% → 17% → 43% (all lots → top 1% → priority tier)
- Rule check on the top 30 (manual review with titles): the rule is right 16/16 for "data error" and "explainable", but only 3/14 for "suspicious", so that class was renamed "unexplained — needs review"
- Permutation importance (`reports/feature_importance.csv`, 15,000 test lots, `cpv_div` and `cpv_group` shuffled together): top 3 are `lots_number`, `cpv_div + cpv_group`, `gpa_coverage`; the framework flag barely matters
- SHAP (`reports/shap_vs_permutation.csv`): same top 7 features as permutation importance. More lots in a notice → lower predicted value per lot. In 94.9% of multi-lot notices every lot gets the same prediction, although lot values differ in 96.7% of them
- Figures: `reports/figures/fig_*.png`

## Limitations
- Features describe the notice, not the lot, so expensive items inside large tenders look overpriced
- Tree models cannot predict beyond the range seen in training, so billion-euro projects always look like outliers
- Framework ceilings are recorded like prices and the model barely uses the framework flag
- `gpa_coverage` depends on EU value thresholds and may partly encode the expected value
- One year of data (2015); manual review limited to 30 notices
