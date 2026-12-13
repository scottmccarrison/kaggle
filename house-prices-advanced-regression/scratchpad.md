# Scratchpad — House Prices: Advanced Regression

Project-local working memory. Plan, decisions, blockers, findings, session log for **this project only**.

**Project folder:** `kaggle/house-prices-advanced-regression/`  
**Kaggle:** https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques  
**Local data:** `kaggle/data/house-prices-advanced-regression-techniques/`  
**Last updated:** 2026-12-12 (domain features)

---

## Status

**Domain features compared.** Model of record: **XGBoost set B (RMSLE 0.1271 ± 0.0170)**. Ridge B 0.1427. Not submitted.

---

## Plan

1. ~~Orphan delete + clean pipeline + baselines + XGB~~ done.
2. ~~Domain features + Ridge vs XGB re-compare~~ done.
3. Outlier / residual pass (`GrLivArea` tail).
4. Prepare `submission.csv` when final (prepare-only).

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

## Hypotheses for domain features (status)

| Hypothesis | Result |
|------------|--------|
| `TotalSF` beats split SF | Corr +0.78 with log price; small CV gain in B |
| `HouseAge` / `RemodAge` matter | Corr −0.59 / −0.57; helps Ridge slightly |
| `TotalBath` better than split baths | Corr +0.67; in B |
| Quality **ordinals** > one-hot | Exter/KitchenQual_ord corr +0.67–0.68; Ridge B improves more than XGB B |
| Presence flags (garage/pool/…) | Included in B; not isolated |

**Paired B−A:** ridge −0.0027 (4/5 folds), xgb −0.0014 (3/5). Modest, real-ish for Ridge, near-noise for XGB.

---

## Findings

- **Confirmed parse bug:** `keep_default_na=False` shows **864 literal `None`** in `MasVnrType`.
- Train 1460×81. SalePrice skew 1.88 → log 0.12.
- CV: median 0.40, ridge A 0.145, xgb A 0.128, **xgb B 0.127**, ridge B 0.143.
- Domain features: more help for linear model; trees already extract similar structure.
- Titanic vs House Prices: model family ranking **flips** with problem type. Keep comparing, not assuming.

---

## Session log

- **2026-12-12** — Pre-session review; Titanic first; then House Prices orphan delete + clean pipeline (XGB 0.130).
- **2026-12-12** — Domain features (`house-prices-domain-features.ipynb`). XGB-B 0.1271 best. README updated.
