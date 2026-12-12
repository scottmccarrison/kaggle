# Scratchpad — House Prices: Advanced Regression

Project-local working memory. Keep plan, decisions, blockers, findings, and session log here. Do not mix other projects into this file.

**Project folder:** `kaggle/house-prices-advanced-regression/`  
**Kaggle:** https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques  
**Local data:** `kaggle/data/house-prices-advanced-regression-techniques/`  
**Last updated:** 2026-12-12

---

## Status

EDA / data prep. **No model.** Two competing notebooks. Blocking data bug in `MasVnrType` imputation.

| Notebook | Role |
|----------|------|
| `house-prices.ipynb` | Primary. EDA + missing-data pass. |
| `house-prices-advanced-regression2.ipynb` | Parallel restart (EDA only). Prefer not to keep both. |

---

## Plan

1. Collapse to one notebook (`house-prices.ipynb`).
2. Rebuild NA handling: `keep_default_na=False` + explicit per-column maps. Assert 0 NaNs.
3. KFold (5, shuffle, seed 42) on `log1p(SalePrice)` + median / mean / Ridge baselines.
4. XGBoost after baseline table exists.
5. Residual / outlier analysis (`GrLivArea`, `OverallQual`, neighborhood).
6. Fill Results in `README.md` from `scripts/run_notebook.py` output.

---

## Decisions

- 2026-12-12: Keep this folder self-contained (own README + scratchpad). No shared project notes with Titanic or others.
- 2026-12-12: Prefer `house-prices.ipynb` over `...2.ipynb` unless the restart is clearly better.
- 2026-12-12: Metric is RMSLE; train on `log1p(SalePrice)`.
- 2026-12-12: Validation is stratified-n/a (regression) → plain KFold with seed; all imputation inside the fold.

---

## Blockers

- `MasVnrType` corruption: mode-fill then `replace(mode, 'None')` relabels real `BrkFace` rows. Must fix before trusting any score.
- Two parallel notebooks invite drift. Collapse before modeling.

---

## Findings

- Pandas default NA parsing treats literal `"None"` / `"NA"` as missing. Verify with `keep_default_na=False`.
- `GarageYrBlt` should not be median-filled for houses with no garage (159 rows).
- Copy-paste from GreenGrid exists (`log1p(kWh)`, `household_id`, `row_id`). Remove all of it.
- Train+test concat for unsupervised imputation is OK only until target-aware steps arrive; then use `Pipeline` inside CV.

---

## Session log

- **2026-12-12** — Review of both notebooks. Found blocking `MasVnrType` bug, GreenGrid leakage in labels, no CV/model yet. Project scratchpad created. Work paused while we scaffold Titanic under the new self-contained layout; resume House Prices when Scott says so.
