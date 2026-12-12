# Titanic: Machine Learning from Disaster

**Status:** **Submitted** 2026-12-12 (ref `59776091`, public score **0.77272**).  
**Kaggle:** https://www.kaggle.com/competitions/titanic  
**Local data:** `../data/titanic/`  
**Metric:** Accuracy (also ROC-AUC)  
**Notebooks:** `titanic.ipynb` (pipeline), `titanic-ablation-threshold.ipynb`, `titanic-nested-threshold.ipynb`, `titanic-submission.ipynb`  
**Submission:** `submission.csv` (418 rows) — `logreg-eng`, thr=0.5

---

## Problem

Binary classification: predict passenger survival (0/1) from tabular passenger features. First classification project in the tour. This folder is **self-contained** — notebooks, notes, and decisions for Titanic stay here. Do not reuse House Prices or GreenGrid code by copy-paste; re-implement with intent.

**New skills:** classification metrics (precision, recall, F1, ROC-AUC), confusion matrix, `predict_proba`, threshold tuning.

---

## Validation

Small-n (n=891) design, aligned with MDS APM + CRISP-DM “Generate Test Design”:

- **Primary:** `StratifiedGroupKFold(5)` by `Ticket`, **5 repeats** (seeds 42–46). Same ticket never straddles train/val in a fold.
- **Comparison:** `StratifiedKFold(5)` row-wise, same 5 seeds (leak check).
- **Scores:** mean ± std over **25 folds** (5 × 5). Treat gaps smaller than ~1 std as unresolved.
- Preprocess (impute / scale / one-hot) **inside** a per-fold `Pipeline`.
- Thresholds: inner loop only if tuned later.
- Kaggle test (418) is untouched until a final submission file.

---

## Baselines

Record these before any GBM.

| Baseline | Definition |
|----------|------------|
| Majority class | predict most frequent outcome |
| Sex-based rule | predict survival from sex alone (strong historical heuristic) |
| Logistic regression | simple numeric + one-hot, `class_weight` optional |

---

## Results

From `scripts/run_notebook.py titanic-machine-learning-from-disaster/titanic.ipynb` on 2026-12-12.  
**25 folds each** (5 splits × 5 seeds). Headline = **group** CV.

### Headline (group CV)

| Model | Features | Accuracy | ROC-AUC | vs sex rule |
|-------|----------|----------|---------|-------------|
| Majority | — | 0.6162 ± 0.0017 | 0.500 | −0.171 |
| Sex rule | Sex | 0.7867 ± 0.0235 | 0.7668 ± 0.0263 | bar |
| logreg-base | raw | 0.7939 ± 0.0236 | 0.8500 ± 0.0367 | +0.007 ± 0.021 (15/25) |
| **logreg-eng** | engineered | **0.8229 ± 0.0253** | 0.8676 ± 0.0326 | **+0.036 ± 0.023 (25/25)** |
| xgb-eng | engineered | 0.8204 ± 0.0296 | 0.8630 ± 0.0386 | +0.034 ± 0.029 (21/25) |

### Row-wise CV (leak check)

| Model | Accuracy | ROC-AUC |
|-------|----------|---------|
| logreg-eng | 0.8224 ± 0.0180 | 0.8704 ± 0.0322 |
| xgb-eng | 0.8274 ± 0.0195 | 0.8735 ± 0.0291 |

### Feature lift (why logreg-eng won)

| Feature | Evidence in EDA |
|---------|-----------------|
| `Title` | Mr survival 0.157 vs Mrs 0.79 / Miss 0.70 / Master 0.58 |
| `HasCabin` | has cabin 0.667 vs missing 0.300 |
| `IsAlone` | alone 0.304 vs with family 0.506 |
| `FamilySize` | non-linear: 2–4 better, 5+ much worse |

### Model comparison (group CV, paired)

| Comparison | Δacc | ΔAUC | Wins |
|------------|------|------|------|
| logreg-eng − logreg-base | **+0.029** (features) | +0.018 | — |
| xgb-eng − logreg-eng | **−0.0025 ± 0.0185** | −0.0046 ± 0.0129 | acc 10/25, auc 8/25 |

**Takeaways**
1. **Engineered features matter more than the model.** Title/HasCabin/family gave +3.6 pts over sex rule (25/25 folds). That is outside noise.
2. **XGBoost did not beat logistic** on this n=891 problem (Δacc −0.003 ± 0.019). Treat as a tie; prefer logistic for simplicity until features change.
3. Row CV slightly favors XGBoost (0.827 vs 0.822); group CV slightly favors logistic. Do not chase the 0.005 gap.
4. Small-n rule holds: only the **feature** lift is clearly real; model family is not.

---

## Ablation (drop-one, group CV, 25 folds)

From `titanic-ablation-threshold.ipynb`. Full = `logreg-eng`. Delta = dropped − full.

| Variant | Accuracy | Δacc vs full | Verdict |
|---------|----------|--------------|---------|
| drop Fare_log | 0.8258 ± 0.0255 | +0.003 ± 0.008 | redundant / noise |
| **logreg-eng (full)** | **0.8229 ± 0.0253** | — | current model |
| drop Pclass | 0.8227 ± 0.0255 | −0.000 ± 0.008 | noise (carried by others) |
| drop HasCabin | 0.8227 ± 0.0259 | −0.000 ± 0.008 | noise in multivariate model |
| drop FamilySize | 0.8224 ± 0.0248 | −0.001 ± 0.002 | noise |
| drop FamilySize+IsAlone | 0.8218 ± 0.0250 | −0.001 ± 0.006 | noise |
| drop IsAlone | 0.8215 ± 0.0246 | −0.001 ± 0.006 | noise |
| drop Sex | 0.8211 ± 0.0252 | −0.002 ± 0.006 | noise (Title encodes it) |
| drop Age | 0.8193 ± 0.0270 | −0.004 ± 0.011 | weak / noisy |
| **drop Title** | 0.8011 ± 0.0257 | **−0.022 ± 0.018** | **LOAD-BEARING** |
| Title + Sex only | 0.7876 ± 0.0219 | −0.035 ± 0.018 | Title alone is not enough |

**Ablation lesson:** univariate EDA ≠ load-bearing. `HasCabin` looked huge in EDA (0.67 vs 0.30 survival) but costs nothing in the multivariate model — Title/Pclass already carry that signal. Only **Title** is clearly load-bearing.

---

## Threshold + confusion matrix (`logreg-eng`)

OOF probs from **one** 5-fold group pass (seed 42) so each of 891 rows is scored once.

| Threshold | Accuracy | Precision | Recall | F1 | TN | FP | FN | TP |
|-----------|----------|-----------|--------|-----|----|----|----|----|
| 0.40 (max F1) | 0.822 | 0.747 | 0.810 | **0.777** | 455 | 94 | 65 | 277 |
| **0.50 (default)** | **0.826** | 0.777 | 0.766 | 0.772 | **474** | **75** | **80** | **262** |
| 0.55 (max acc) | 0.829 | 0.803 | 0.737 | 0.768 | 487 | 62 | 90 | 252 |

OOF ROC-AUC at 0.5: **0.860**.

**Confusion matrix at 0.5 (ship this for Kaggle accuracy):**

|  | pred died | pred survived |
|--|-----------|---------------|
| **actual died** | 474 | 75 |
| **actual survived** | 80 | 262 |

**Interpretation**
- Surface is flat near 0.5: max-acc 0.55 only +0.3 pts, max-F1 0.4 trades 20 extra survivors found for 19 extra false alarms.
- **Competition metric is accuracy → use 0.5.** Picking 0.55 on the same OOF is optimistic without an inner loop.
- If the business cost were “miss a survivor” (high recall), 0.4 is the better operating point; that is a **decision**, not a free lunch.

---

## Nested threshold vs fixed 0.5 (honest test)

From `titanic-nested-threshold.ipynb`. Same 25 outer grouped folds. Each fold: inner 3-fold group CV picks `t` in [0.35, 0.65], then outer score at frozen `t` vs **0.5**.

| Policy | Outer accuracy (mean ± std) |
|--------|----------------------------|
| Fixed 0.5 | **0.8229 ± 0.0258** |
| Nested-chosen `t` | 0.8209 ± 0.0266 |

**Paired Δ (nested − fixed) = −0.0020 ± 0.0096**  
wins 6 / 25, loses 9 / 25, ties 10 / 25.

Chosen `t` was unstable (0.40–0.60, median 0.55, only 6/25 folds picked exactly 0.50).

**Decision:** keep **fixed 0.5**. Nested threshold shopping does not earn accuracy on this n; it mostly re-picks noise. The earlier +0.3 pt at 0.55 was **optimistic** because that cut was chosen on the same OOF we measured.

---

## Decision log

- 2026-12-12: Folder renamed to `titanic-machine-learning-from-disaster`. Self-contained README + `scratchpad.md`.
- 2026-12-12: This is the next active project under the new layout (House Prices parked mid-fix until Scott resumes it).
- 2026-12-12: Validation is StratifiedKFold(5) **and** StratifiedGroupKFold by `Ticket`, **repeated 5 seeds** (25 folds). Headline = grouped, mean ± std over all folds. (APM/CRISP-DM small-n guidance.)
- 2026-12-12: Baselines recorded before any GBM. Sex-rule is the bar; logistic accuracy lift is inside noise (paired Δ +0.007 ± 0.021).
- 2026-12-12: Preprocessing inside Pipeline per fold (median/mode impute, scale, one-hot).
- 2026-12-12: Features: `Title`, `FamilySize`, `IsAlone`, `HasCabin`, `Fare_log`. Raw `Name`/`PassengerId`/`Ticket` excluded from X.
- 2026-12-12: XGBoost fixed hyperparams + **inner** 15% early stopping only (not outer val). Did not beat logistic; kept as comparison.
- 2026-12-12: Ablation — only **Title** is load-bearing (Δacc −0.022 if dropped). Other engineered features are redundant once Title is in (univariate ≠ multivariate).
- 2026-12-12: Threshold for competition = **0.5**. Max-F1 (0.4) and max-acc (0.55) are diagnostics; do not ship a tuned threshold without nested selection.

---

## Next

- [x] Download data into `data/titanic/`
- [x] EDA + leakage audit
- [x] Baseline table under repeated stratified + grouped KFold (5×5)
- [x] Feature engineering (title, family size, HasCabin, log fare)
- [x] XGBoost under the same repeated grouped CV
- [x] Ablation — which features matter
- [x] Threshold / confusion-matrix write-up for `logreg-eng`
- [x] Prepare `submission.csv` (logreg-eng, thr=0.5) — **not submitted**
- [ ] Submit only with explicit go-ahead naming Titanic
- [ ] Optional: nested threshold selection if we ever need a non-0.5 operating point
