# Scratchpad — House Prices: Advanced Regression

Project-local working memory. Plan, decisions, blockers, findings, session log for **this project only**.

**Project folder:** `kaggle/house-prices-advanced-regression/`  
**Kaggle:** https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques  
**Local data:** `kaggle/data/house-prices-advanced-regression-techniques/`  
**Last updated:** 2026-12-12 (submitted)

---

## Status

**Submitted to Kaggle.** ref `59781754`, **public RMSLE 0.13497** (CV 0.114; prior account attempt 0.15622). Model: **Ridge + domain + train `GrLivArea≤4000`**.

---

## Plan

1. ~~Orphan delete + clean parse + baselines~~ done.
2. ~~Domain features A/B~~ done.
3. ~~Outliers / residuals / policy~~ done.
4. ~~Prepare + submit `submission.csv`~~ done (2026-12-12).
5. Optional: domain ablation; push/PR branch.

---

## Decisions

- 2026-12-12: One notebook family under this folder; deleted `house-prices-advanced-regression2.ipynb`.
- 2026-12-12: `keep_default_na=False`, `na_values=['', 'NA']` (literal `NA` is missing in numeric cols; structural cats filled `None`).
- 2026-12-12: Structural NA maps; `GarageYrBlt=0` if no garage.
- 2026-12-12: KFold(5, seed 42); RMSLE = RMSE of log target.
- 2026-12-12: Domain set B (TotalSF, ages, baths, quality ordinals).
- 2026-12-12: **Outlier policy:** drop **train** `GrLivArea>4000` (4 rows, Ids 524/692/1183/1299). Never drop because residual is large. Test always fully scored.
- 2026-12-12: **Ship Ridge** (0.114) over XGB (0.123) after policy. Linear model won once the 4 partial-sale mansions left train.

---

## Blockers

- None.

---

## Findings

- Literal `None`/`NA` parsing bug (864 `None` in `MasVnrType`) confirmed and fixed.
- **Test has `NA` strings in numeric columns** (`LotFrontage`, `BsmtFinSF*`, `GarageYrBlt`, …). Train often had real nulls/numbers so `is_numeric_dtype` passed; **transform(test)** blew up. Fix: treat `NA` as missing at read time.
- OOF XGB worst residuals: cheap `Partial` sales with huge `GrLivArea` (Ids 1299, 524).
- Policy: drop 4 rows → Ridge 0.143→**0.114**, XGB 0.127→**0.123**. **Ranking flips** (Ridge wins).
- Titanic lesson inverted here: after the right data policy, **simple linear beat trees**.

---

## Session log

- **2026-12-12** — Review; Titanic first; House Prices clean pipeline (XGB 0.130).
- **2026-12-12** — Domain features (XGB-B 0.127 vs Ridge-B 0.143).
- **2026-12-12** — Outliers/residuals; drop policy; Ridge-B 0.114 wins. Submission prepared. `na_values` fix.
- **2026-12-12** — Submitted ref `59781754`. Public **0.13497** vs CV 0.114 (LB a bit harsher; still much better than 0.156).
