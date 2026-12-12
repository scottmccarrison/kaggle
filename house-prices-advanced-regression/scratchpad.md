# Scratchpad — House Prices: Advanced Regression

Project-local working memory. Plan, decisions, blockers, findings, session log for **this project only**.

**Project folder:** `kaggle/house-prices-advanced-regression/`  
**Kaggle:** https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques  
**Local data:** `kaggle/data/house-prices-advanced-regression-techniques/`  
**Last updated:** 2026-12-12 (clean pipeline)

---

## Status

**Clean pipeline done.** `house-prices.ipynb` runs end-to-end. Best CV: **XGBoost RMSLE 0.1299 ± 0.0189** (Ridge 0.1445). Not submitted.

---

## Plan

1. ~~Delete orphan `house-prices-advanced-regression2.ipynb`~~ done.
2. ~~Rebuild notebook: careful CSV parse, structural NA, KFold, baselines, XGBoost~~ done.
3. Domain features (TotalSF, age, quality ordinals) + re-compare Ridge vs XGB.
4. Residual / outlier review (GrLivArea tail).
5. Prepare `submission.csv` when final (prepare-only).

---

## Decisions

- 2026-12-12: Self-contained folder (README + scratchpad). No notes mixed with Titanic/GreenGrid.
- 2026-12-12: **Deleted** `house-prices-advanced-regression2.ipynb` (pre-session orphan parallel restart) per Scott.
- 2026-12-12: `keep_default_na=False, na_values=['']` — literal `"None"` is a category.
- 2026-12-12: Structural fills (`None`/`0`) before Pipeline; never mode-fill then `replace(mode)`.
- 2026-12-12: `GarageYrBlt=0` if no garage (not median year).
- 2026-12-12: KFold(5, shuffle, seed 42); RMSLE on log target.
- 2026-12-12: XGBoost inner early stop only.

---

## Blockers

- None.

---

## Findings

- **Confirmed parse bug:** `keep_default_na=False` shows **864 literal `None`** in `MasVnrType` plus 8 `"NA"`. Default pandas made 872 NaN and the old notebook corrupted real `BrkFace` rows.
- Train 1460×81, test 1459×80. `SalePrice` skew 1.88 → log1p skew 0.12.
- CV RMSLE: median 0.400, mean 0.399, **ridge 0.145**, **xgboost 0.130**.
- XGB best_iteration per fold ~264–366 (early stopping works).
- Ridge had a rough fold (0.219) vs XGB more stable (std 0.019 vs 0.038).
- Contrasts with Titanic: there, logistic beat XGB; here trees win. Target type + feature mix matter.

---

## Session log

- **2026-12-12** — Pre-session review found `MasVnrType` corruption and two notebooks. Parked while Titanic ran.
- **2026-12-12** — After Titanic submit: deleted orphan `...2.ipynb`, rebuilt `house-prices.ipynb`, ran CV. XGB 0.130 RMSLE. README rewritten with real numbers. Branch `feat/house-prices-cleanup`.
