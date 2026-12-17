# Credit Card Fraud Detection

**Status:** **Model of record locked** (2026-12-12). Local `risk_scores.csv` artifact only (not a Kaggle submit).  
**Data:** https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud (`creditcard.csv`)  
**Local data:** `../data/creditcardfraud/`  
**Metrics:** **PR-AUC** (primary), **recall at precision** (product), accuracy is a trap  
**Notebooks:** `credit-card-fraud.ipynb`, `credit-card-threshold.ipynb`, `credit-card-smote.ipynb`, `credit-card-lgbm.ipynb`, `credit-card-final.ipynb`  
**Model of record:** **LightGBM** + `class_weight='balanced'` · CV PR-AUC **0.864**

---

## Problem

Rare-event binary classification: `Class=1` is fraud (**492 / 284,807 ≈ 0.17%**).  
A missed fraud (FN) is the expensive error; false alarms cost ops time. This is **not** an accuracy problem.

**Dataset notes:** `Time` is seconds since the first row (~48h of traffic), **not** customer local time. No card id → no per-customer “normal spend time” model.

---

## Decisions (Phase 1)

| Choice | Decision |
|--------|----------|
| Features | `V1…V28` + `Amount` + `Time` |
| Split | Stratified 5-fold (seed 42) |
| Ladder | always-legit → logistic (`class_weight='balanced'`) → XGBoost (`scale_pos_weight≈578`) |
| Imbalance | class weights first; SMOTE only as a later measured audit |
| Standing rule | Stop at CV table; review; submit/artifact only if asked |

---

## Results (Phase 1 CV)

| Model | PR-AUC (mean ± std) | ROC-AUC | P @ 0.5 | R @ 0.5 |
|-------|---------------------|---------|---------|---------|
| Always legitimate | **0.0017 ± 0.000** | 0.500 | — | 0 |
| Logistic (plain) | 0.747 ± 0.025 | 0.965 | **0.86** | 0.64 |
| Logistic (balanced) | 0.725 ± 0.023 | **0.980** | 0.06 | **0.92** |
| **XGBoost (pos_weight)** | **0.839 ± 0.027** | 0.981 | 0.62 | 0.85 |

**XGB OOF ranking (product-style):**

| Precision floor | Max recall (approx) | Threshold (approx) |
|-----------------|---------------------|--------------------|
| ≥ 0.50 | **0.86** | 0.37 |
| ≥ 0.80 | **0.83** | 0.82 |
| ≥ 0.90 | **0.79** | 0.99 |

---

## Takeaways

1. **PR-AUC exposes the dummy:** always-legit is ~0.002 while accuracy would be ~99.8%.
2. **XGBoost is clearly ahead** on ranking (0.84 vs ~0.73–0.75 logistic).
3. **`class_weight='balanced'`** changes the **0.5 operating point** (high recall, low precision) more than it raises PR-AUC vs plain logistic. Ranking ≠ alert policy.
4. At **high precision** (0.8–0.9), XGB still catches **~79–83%** of fraud — promising if ops wants clean alerts.

---

## Alert policy (same XGB, OOF)

| Threshold | Precision | Recall | Flags | FN | FP |
|-----------|-----------|--------|-------|----|----|
| 0.30 | 0.43 | 0.87 | 994 | 65 | 567 |
| 0.50 | 0.62 | 0.85 | 670 | 76 | 254 |
| 0.60 | 0.70 | 0.85 | 596 | 76 | 180 |
| 0.90 | 0.85 | 0.83 | ~417-ish band | 84 | 74 |
| 0.99 | 0.92 | 0.78 | 417 | 109 | 34 |

**Product rules (choose one, not all):**

| Rule | Cut | Trade |
|------|-----|--------|
| Max recall with **P≥0.70** | ~0.60 | Catch ~85% fraud, 30% of alerts are noise |
| Max recall with **P≥0.80** | ~0.82 | Catch ~83% |
| **FN = 10× FP cost** | ~**0.90** | Lowest $ loss in the toy cost model |
| “Annoy customers, not lose money” | **below 0.5** (e.g. 0.30–0.40) | Recall ~0.85–0.87, many more FPs |

Threshold work does **not** change PR-AUC (ranking). It chooses the **ops point** on that ranking.

---

## SMOTE audit (train fold only)

| Setup | PR-AUC | P @ 0.5 | R @ 0.5 |
|-------|--------|---------|---------|
| A: `scale_pos_weight` (Phase 1) | 0.839 ± 0.027 | 0.62 | 0.85 |
| **B: SMOTE, default weights** | **0.846 ± 0.029** | 0.41 | 0.87 |
| C: SMOTE + `pos_weight` | 0.799 ± 0.041 | 0.06 | 0.91 |

**Δ B−A = +0.007** (B wins 4/5). Small help. **Do not stack SMOTE + class weights** (C is worse). Test folds stay real.

---

## LightGBM compare (diagnosis)

First run used LightGBM `is_unbalance=True` → **PR-AUC 0.47** (collapse). Re-check of imbalance knobs:

| LightGBM setting | PR-AUC |
|------------------|--------|
| **none** | **0.853 ± 0.020** |
| `class_weight='balanced'` | **0.864 ± 0.022** |
| `is_unbalance=True` | 0.470 |
| `scale_pos_weight=578` | 0.467 |

**XGB `pos_weight` reference: 0.839.**

**Takeaway:** on this data, LightGBM + `class_weight='balanced'` is the **best ranking so far (0.864)**. `is_unbalance` / raw `scale_pos_weight` **hurt** — same “double correction” family as SMOTE+weights. Imbalance knobs are not interchangeable.

---

## Model of record (after audits)

| Piece | Value |
|-------|--------|
| Features | `V1…V28` + `Amount` + `Time` |
| **Model** | **LightGBM** (`n_estimators=300, lr=0.05, num_leaves=31`, subsample/colsample 0.9, `reg_lambda=1`) |
| Imbalance | **`class_weight='balanced'` only** |
| CV PR-AUC | **0.864 ± 0.022** |
| Alert cut | **Not fixed.** See threshold notebook; bias = fewer missed frauds, accept more flags |

**Why not XGBoost / SMOTE / `is_unbalance`:** measured; LGBM+balanced ranked best; stacking imbalance tools hurt; LGBM’s `is_unbalance`/`pos_weight` collapsed PR-AUC.

**Artifact:** `risk_scores.csv` — all-row scores from the final fit (includes known frauds in training; **in-sample**, for inspection). OOF numbers above are the honest generalization estimates.

**No Kaggle submit** (dataset-only project).

---

## Decision log

- 2026-12-12: Weighted errors; PR-AUC + recall@precision; full features; stratified 5-fold; weights not SMOTE; XGBoost; stop at table.
- 2026-12-12: Alert-policy notebook (`credit-card-threshold.ipynb`). Cost example FN=10×FP → thr~0.9; aggressive customer-friendly → thr~0.3–0.4.

---

## Next

- [x] Phase 1 CV table
- [x] Threshold / cost notes
- [x] SMOTE + LightGBM audits
- [x] Model of record + `risk_scores.csv`
- [ ] Optional: per-customer modeling if we ever get an id (not in this data)
- [ ] Optional: time walk-forward if we care about deploy drift
