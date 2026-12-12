# House Prices: Advanced Regression

**Status:** in progress (EDA / data prep). No model yet.  
**Kaggle:** https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques  
**Local data:** `../data/house-prices-advanced-regression-techniques/`  
**Metric:** RMSLE on `SalePrice` (train on `log1p(SalePrice)`, score in log space = RMSE of log preds)

---

## Problem

Cross-sectional tabular regression. Ames, Iowa housing: 1,460 train rows, 1,459 test rows, 79 features. Predict `SalePrice`.

This is the **first full tour project we finish honestly** — used to lock the validation / baseline / decision-log template for later competitions.

---

## Notebooks

| File | State | Notes |
|------|-------|-------|
| `house-prices.ipynb` | EDA + missing-data pass | More substantive. Stops before CV/model. |
| `house-prices-advanced-regression2.ipynb` | Parallel restart, EDA only | Teaching-style comments. Drops the imputation work. |

**Decision needed:** keep `house-prices.ipynb` as the working notebook and archive/ignore `...2.ipynb` unless it is clearly better. Do not keep two competing pipelines.

---

## Validation (write before modeling)

Cross-sectional, independent rows, n=1460:

- **Primary:** `KFold(n_splits=5, shuffle=True, random_state=42)` on `log1p(SalePrice)`.
- Report mean ± std RMSLE across folds (not a single lucky split).
- Optional holdout: last 15% of folds never used for tuning if we start hyperparameter search.
- All imputation / encoding inside the fold (Pipeline). No fitting on train+test combined once target-aware steps exist.

**Target handling:** `y = log1p(SalePrice)`. Predictions `expm1` and clip at 0. RMSLE = RMSE in log space.

---

## Baselines (before any GBM)

| Baseline | Definition |
|----------|------------|
| Median | predict train-fold median `SalePrice` |
| Mean | predict train-fold mean (sanity) |
| Ridge / linear | simple numeric + one-hot, no tuning |

XGBoost/LightGBM only after these are recorded.

---

## Findings so far (must fix)

1. **`MasVnrType` corrupted (blocking).** Tier 3 fills 1,766 NaNs with mode (`BrkFace`), then `replace(mode, 'None')` relabels every brick-veneer house as `"None"`. Cell 12 admits the fix ("reload and redo") and stops.
2. **Likely root cause:** pandas default NA parsing treats the literal string `"None"` as missing. Verify with `pd.read_csv(..., keep_default_na=False, na_values=[""])`. Use an explicit per-column NA map, not string-matching heuristics.
3. **`GarageYrBlt` filled with median year** for 159 no-garage houses (invents garages). Prefer 0 / "No garage" per `data_description.txt`.
4. **Copy-paste from GreenGrid:** axis labeled `log1p(kWh)`, comments mention `row_id` / `household_id` / `kwh`.
5. **Preprocessing on train+test concat (2919 rows):** acceptable for unsupervised imputation only; becomes leakage once target encoding or CV-scoped scaling arrives. Move to `Pipeline`.
6. **`MSSubClass` must be categorical** (string). Notebook 1 does this; notebook 2 leaves it numeric.

---

## Decision log

- 2026-12-12: Tour order is GreenGrid (done) → House Prices → Titanic → Digit → Tweets → Fraud → Pittsburgh propensity.
- 2026-12-12: Finish House Prices before starting Titanic so the template is real.
- 2026-12-12: Prefer one notebook, explicit NA maps, KFold + baseline table, then XGBoost.

---

## Plan (this project)

1. Rebuild missing-value handling with `keep_default_na=False` + explicit maps. Assert 0 NaNs and print category counts.
2. Split back to train/test; `Pipeline` (imputer + encoder + model).
3. Record median / mean / Ridge baselines under KFold on `log1p(SalePrice)`.
4. XGBoost (+ LightGBM comparison only after baseline table exists).
5. Error analysis: residuals vs `GrLivArea`, `OverallQual`, neighborhood, outlier rows (large GrLivArea).
6. Fill **Results** table from `scripts/run_notebook.py` output. Update this README.

---

## Results

| Model | CV RMSLE (mean ± std) | Notes |
|-------|----------------------|-------|
| Median baseline | TBD | |
| Ridge | TBD | |
| XGBoost | TBD | |

*(TBD until we run locally — do not invent numbers.)*

---

## Next

- [ ] Collapse to one notebook
- [ ] Fix `MasVnrType` / `GarageYrBlt` / GreenGrid copy-paste
- [ ] Baseline table
- [ ] XGBoost + error analysis
- [ ] Optional LightGBM / SHAP after the honest core is done
