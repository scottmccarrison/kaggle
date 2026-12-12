# GreenGrid: Household Energy Consumption Forecasting

**Status:** submitted (parked). Do not expand unless Scott asks.  
**Kaggle:** https://www.kaggle.com/competitions/green-grid-forecasting-daily-household-energy-consumption  
**Metric:** RMSLE on daily household kWh  
**Notebook:** `GreenGrid-RSMLE.ipynb`

---

## What it is

Panel time-series style forecasting: 1,500 households, daily kWh, 14-day horizon. XGBoost + SHAP. Temporal split (last 14 days as validation in the submitted version).

## Honest caveats (for later, if we ever reopen)

- Submitted score used early stopping on the same window it reported (optimistic).
- Baseline was global median; persistence (`prior_week_avg_kwh` / `prior_day_kwh`) was the real competitor. Feature importance showed lags carried most of the gain.
- Lag-feature provenance on the full test window was not audited in-repo.
- SHAP image save cells were broken (markdown-as-code / blank savefig).

## Decision log

- 2026-12-12: Parked. Already submitted; skill value is in moving forward, not polishing this one.

## Next

- None. Revisit only on request (holdout protocol, persistence baselines, lag audit).
