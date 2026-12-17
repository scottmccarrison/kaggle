# Scratchpad — Credit Card Fraud

Project-local working memory for **this project only**.

**Project folder:** `kaggle/credit-card-fraud/`  
**Data:** https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud  
**Local data:** `kaggle/data/creditcardfraud/creditcard.csv`  
**Last updated:** 2026-12-12 (model of record)

---

## Status

**Model of record:** LightGBM + `class_weight='balanced'`, CV PR-AUC **0.864**. `risk_scores.csv` written (in-sample fit on all rows). No Kaggle submit (dataset-only).

---

## Decisions (locked 2026-12-12)

| # | Choice | Decision |
|---|--------|----------|
| 1 | Problem | Rare fraud; **PR-AUC** + **recall @ precision**; accuracy is a trap |
| 2 | Validation | **StratifiedKFold(5)** first; time split optional later (not required) |
| 3 | Ladder | always-legit → logistic balanced → XGBoost |
| 4 | Features | **`V*` + `Amount` + `Time`**; one model; full mix in every fold |
| 5 | Imbalance | **`class_weight` / `scale_pos_weight`**; SMOTE later if measured |
| 6 | Trees | **XGBoost** now; LightGBM later for learning |
| 7 | Done | **Stop at CV table** (standing repo rule) |
| — | Cut bias | Prefer **more flags / less missed fraud** if we set a product cut |

---

## Plan

1. ~~Download + profile~~ done (dataset 284807×31, 492 fraud).
2. ~~Decisions 1–7~~ done.
3. ~~Phase 1 notebook + CV table~~ done.
4. **Review** with Scott (threshold, SMOTE, LightGBM, holdout?).
5. Optional final fit / artifact only after that.

---

## Findings

- **PR-AUC @ 5-fold:** always-legit **0.0017** (base rate); logistic plain **0.747**; logistic balanced **0.725**; **XGBoost 0.839 ± 0.027**.
- Accuracy-style trap confirmed: always-legit “wins” on row accuracy while PR-AUC is ~0.
- **Balanced logistic** at 0.5 flags far more (P 0.06 / R 0.92) vs plain (P 0.86 / R 0.64). Weights move the **operating point**, not just the ranking (PR-AUC slightly lower).
- **XGB OOF:** PR-AUC **0.837**, ROC 0.980. At P≥0.5 recall **0.86**; P≥0.8 recall **0.83**; P≥0.9 recall **0.79** (thr rises a lot).
- `Time` is sequence index (~48h), not customer clock — no per-user profiles possible (no card id).
- **Threshold / cost (XGB OOF):** at P≥0.70 recall **0.85**; P≥0.80 **0.83**; P≥0.90 **0.79**. Lower thr 0.30 → recall 0.87 but 567 false alarms. **FN=10×FP cost** → best thr ~**0.90** (P 0.85 / R 0.83). Product rule “max recall s.t. P≥0.7” → thr ~**0.60**.
- **SMOTE audit:** B_smote (SMOTE + default weights) PR-AUC **0.846 ± 0.029** vs A weights-only **0.839**. Δ **+0.007**, B wins **4/5**. C (SMOTE + pos_weight) **0.799** — **worse**. Do not stack both.
- **LightGBM:** `is_unbalance` / `scale_pos_weight` **broke** ranking (PR-AUC ~0.47). **No extra imbalance knob: 0.853**; **`class_weight='balanced'`: 0.864 ± 0.022** (best yet). Lesson: LGBM imbalance flags ≠ XGB `pos_weight`.

---

## Session log

- **2026-12-12** — Standing rule: always stop Phase 1 at CV table. Fraud framing (weighted errors, PR-AUC). Ladder built and run. Awaiting review.
