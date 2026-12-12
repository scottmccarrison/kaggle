# Pittsburgh Home Sale Propensity Model

**Status:** planned (capstone-scale, after the tour)  
**Data:** WPRDC Allegheny County property assessment + sales records  
**Metric:** TBD (likely PR-AUC / recall at precision — rare "lists soon" event)

---

## Problem

Binary classification: which properties are most likely to list for sale in the next ~6 months?

Score every property that has not recently sold. Strongest known signal: ownership duration. Other candidates: owner type (resident vs absentee/investor), equity position, property age/condition, spatial density of nearby recent sales.

This is the **real-data** project: join public county records, build owner histories and spatial features. Not a packaged Kaggle CSV.

**New skills:** spatial feature engineering, public dataset acquisition/joining, survival-ish framing, deployment notes (FastAPI/Docker/MLflow) if time allows.

---

## Prerequisites (tour skills)

- Titanic → binary classification + metrics  
- Credit Card Fraud → imbalance  
- House Prices → real-estate domain + tabular modeling  

---

## Validation (draft)

- Time-based split: train on sales up to date T, predict listings in (T, T+180d].
- Group by property/parcel to avoid owner-level leakage.
- Business metric should be defined before modeling ("top-k recall" for a marketing list).

## Decision log

- 2026-12-12: Kept as the post-tour deep dive. Do not start until the tour template is solid.

## Next

- [ ] Inventory WPRDC datasets and join keys  
- [ ] Define "lists within 6 months" labels and censoring rules  
- [ ] Ownership-duration feature from sales history  
