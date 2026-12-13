# House Prices: Advanced Regression

**Status:** **Submitted** 2026-12-12 (ref `59781754`, public RMSLE **0.13497**). Prior account attempt: 0.15622.  
**Kaggle:** https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques  
**Local data:** `../data/house-prices-advanced-regression-techniques/`  
**Metric:** RMSLE on `SalePrice` (model `log1p(SalePrice)`)  
**Notebooks:** `house-prices.ipynb`, `house-prices-domain-features.ipynb`, `house-prices-outliers-residuals.ipynb`, `house-prices-submission.ipynb`  
**Submission:** `submission.csv` — Ridge + domain features + train drop `GrLivArea>4000` (CV 0.114 ± 0.006)

---

## Problem

Cross-sectional tabular regression. Ames housing: 1,460 train / 1,459 test, 79 features. Predict `SalePrice`.

---

## What we cleaned up (this session)

| Before | After |
|--------|-------|
| Two parallel notebooks (`house-prices.ipynb`, `...2.ipynb`) | **One** notebook; `...2.ipynb` deleted (orphan) |
| Default `read_csv` ate literal `"None"` (864 rows) | `keep_default_na=False, na_values=['']` |
| Mode-fill then `replace(mode,'None')` corrupted `MasVnrType` | Explicit structural NA maps |
| `GarageYrBlt` median-filled for no-garage houses | `0` when `GarageType` is `None` |
| GreenGrid labels (`kWh`, `household_id`) | Removed |
| No model / no CV | KFold(5) baselines + XGBoost |

---

## Validation

- **`KFold(5, shuffle=True, random_state=42)`** on `log1p(SalePrice)`.
- Cross-sectional (no time axis, no shared entity). No ticket-style grouping required here.
- Impute / one-hot **inside** each fold (Pipeline).
- XGBoost early stopping on **inner 15%** of the training fold only (never the outer val fold).

---

## Baselines

| Model | Definition |
|-------|------------|
| Median dummy | predict train-fold median of `log1p(SalePrice)` |
| Mean dummy | predict train-fold mean |
| Ridge (α=10) | numeric + one-hot, scaled |

---

## Results

From `scripts/run_notebook.py house-prices-advanced-regression/house-prices.ipynb` (2026-12-12). **RMSLE (lower is better).**

| Model | CV RMSLE (mean ± std) | Folds |
|-------|----------------------|-------|
| baseline median | 0.3997 ± 0.0240 | |
| baseline mean | 0.3988 ± 0.0251 | |
| ridge | 0.1445 ± 0.0377 | includes one hard fold (0.219) |
| **xgboost** | **0.1299 ± 0.0189** | 0.132, 0.113, 0.163, 0.130, 0.111 |

**Takeaways**
1. Simple baselines are ~0.40 RMSLE. Any real model is a huge lift (log target + good features).
2. **XGBoost beats Ridge** here (−0.015 RMSLE), opposite of Titanic: continuous target + 80 mixed features give trees more to work with.
3. Ridge is still strong (0.145) and should stay as the interpretable check.
4. Fold 3 is hard for both — likely outlier-ish houses (known `GrLivArea` tail). Worth a residual pass before we brag.

---

## Domain features (set B vs current set A)

From `house-prices-domain-features.ipynb` (same KFold 5, seed 42).  
Set B adds: `TotalSF`, `TotalBath`, `TotalPorchSF`, `HouseAge`, `RemodAge`, `WasRemodeled`, `HasGarage/Bsmt/Fireplace/Pool`, and quality **ordinals** (`ExterQual_ord`, …). Raw quality cats dropped in B (replaced by ordinals).

| Model | Set A (current) | Set B (+domain) | B − A (paired folds) |
|-------|-----------------|-----------------|----------------------|
| Ridge | 0.1454 ± 0.0379 | 0.1427 ± 0.0370 | **−0.0027** (4/5 folds better) |
| XGBoost | 0.1285 ± 0.0192 | **0.1271 ± 0.0170** | **−0.0014** (3/5 better) |

**Univariate corr with log(price):** TotalSF +0.78, OverallQual +0.82, TotalBath +0.67, ExterQual_ord +0.68, HouseAge −0.59.

**Takeaways**
1. Domain features **help a little**, more for **Ridge** (trees already squeeze interactions from the raw table).
2. Paired deltas are small (~0.001–0.003 RMSLE). Clearer story: *quality/size/age matter*; the extra columns are not a second revolution.
3. **Carry-forward model: XGBoost + domain features (B), RMSLE ~0.127.**
4. Next lever is not more flag columns — it is **outliers / residual structure** (`GrLivArea` tail) and maybe target-aware features done carefully.

---

## Outliers + residuals

From `house-prices-outliers-residuals.ipynb`.

**OOF XGB worst rows:** two of the largest houses ever sold for **cheap** (`Id` 524, 1299: `GrLivArea` 4676/5642, `OverallQual` 10, price ~$160–185k, `SaleCondition` **Partial**). Model predicted them like mansions; they are partial/abnormal sales.

| Train rows | Count |
|------------|-------|
| `GrLivArea > 4000` | **4** (Ids 524, 692, 1183, 1299) |
| Kept after policy | 1456 |

We **do not** drop rows because residual is large (that would peek). We use the published size rule only.

### Policy comparison (KFold 5, seed 42, domain features)

| Policy | Ridge | XGBoost |
|--------|-------|---------|
| All 1460 rows | 0.1427 ± 0.0370 | 0.1271 ± 0.0170 |
| **Drop GrLivArea>4000** | **0.1142 ± 0.0063** | 0.1225 ± 0.0109 |

**Takeaways**
1. Four cheap mega-houses wreck **Ridge** (std collapses 0.037 → 0.006 when dropped).
2. After the policy, **Ridge beats XGBoost** (−0.008 RMSLE). Opposite of the all-rows ranking.
3. **Ship Ridge + domain + drop rule.** CV 0.114 ± 0.006.
4. Test still gets predictions for every row (including any large homes); only **train** was filtered.

---

## Submission (prepared, not submitted)

`house-prices-submission.ipynb` → `submission.csv` (1459 rows, `Id,SalePrice`).  
Schema matches `sample_submission.csv`. Mean predicted price ~$179k.

**Parse fix:** `na_values=['', 'NA']` so literal `NA` in numeric columns is missing (test had `NA` strings in `LotFrontage`, `Bsmt*SF`, etc. — first notebooks never transformed test).

**Kaggle result (2026-12-12):** ref `59781754`, **public RMSLE 0.13497** (CV 0.114; prior attempt 0.15622). CV is the learning metric; public board is a sanity check.

---

## Decision log

- 2026-12-12: One notebook only. Orphan `house-prices-advanced-regression2.ipynb` deleted.
- 2026-12-12: Parse with `keep_default_na=False` after confirming 864 literal `None` in `MasVnrType`.
- 2026-12-12: Structural NA maps (none/zero) before Pipeline leftovers.
- 2026-12-12: KFold 5 + seed 42; RMSLE = RMSE of log target.
- 2026-12-12: XGBoost with fixed hyperparams + inner early stop; beats Ridge on this run.
- 2026-12-12: Domain feature set B. **XGB-B** 0.127 before outlier policy.
- 2026-12-12: Outlier policy `GrLivArea>4000` drop (4 train rows). **Ridge-B wins** (0.114 ± 0.006) vs XGB-B (0.123).
- 2026-12-12: Submission prepared from that Ridge. Not submitted. `na_values=['', 'NA']` fix.

---

## Next

- [x] Collapse to one notebook
- [x] Fix `MasVnrType` / `GarageYrBlt` / copy-paste
- [x] Baseline table
- [x] XGBoost + basic residual peek
- [x] Domain features and re-compare
- [x] Outlier policy for large `GrLivArea` (inspect, then drop train>4000 only)
- [x] Prepare `submission.csv` (prepare only)
- [x] Submit (ref `59781754`, public **0.13497**)
- [ ] Optional: drop-one ablation on domain features
- [ ] Optional: push / PR `feat/house-prices-cleanup`
