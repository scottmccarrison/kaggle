# Scratchpad — Titanic: Machine Learning from Disaster

Project-local working memory. Plan, decisions, blockers, findings, session log for **this project only**.

**Project folder:** `kaggle/titanic-machine-learning-from-disaster/`  
**Kaggle:** https://www.kaggle.com/competitions/titanic  
**Local data:** `kaggle/data/titanic/`  
**Last updated:** 2026-12-12 (submitted)

---

## Status

**Submitted to Kaggle.** ref `59776091`, **public score 0.77272** (prior attempt on this account: 0.75837). Model: `logreg-eng`, thr=0.5. Branch `feat/titanic-eda-baselines` commit `c80829e` (local only, not pushed).

---

## Plan

1. ~~Pipeline / baselines / features / XGB / ablation / threshold / nested t~~ done.
2. ~~Prepare + submit `submission.csv`~~ done (2026-12-12).
3. Optional later: nested threshold (tested, no gain), extra features.

---

## Decisions

- 2026-12-12: Self-contained folder (own README + scratchpad). No shared notes with other projects.
- 2026-12-12: Metric is accuracy; also track ROC-AUC and threshold sensitivity.
- 2026-12-12: One notebook (`titanic.ipynb`). No parallel restarts.
- 2026-12-12: Submissions: prepare `submission.csv` only.
- 2026-12-12: **Headline CV = StratifiedGroupKFold by `Ticket` × 5 seeds (25 folds).** Row-wise same seeds for leak-check. Mean ± std over all folds (not one shuffle).
- 2026-12-12: Exclude `PassengerId` and raw `Name` from features. Titles may be engineered later.
- 2026-12-12: Preprocessing inside `Pipeline` per fold.
- 2026-12-12: Small-n rule from MDS: gaps < ~1 CV std are unresolved. Paired fold deltas for model comparison.

- 2026-12-12: Features before model complexity. XGBoost hyperparams fixed (depth 3, lr 0.05, subsample 0.9); inner 15% early stop only.
- 2026-12-12: Prefer **logreg-eng** until a model beats it outside noise on repeated grouped CV.

---

## Blockers

- None.

---

## Findings

- Train 891×12, test 418×11. Majority floor 0.616. Sex rule 0.787. **logreg-eng 0.823 ± 0.025** (group 25-fold).
- **Ablation:** only **Title** is load-bearing (drop Δacc −0.022). HasCabin univariate-strong but redundant in full model. Fare_log slightly better dropped.
- **Threshold:** ship **0.5**. Nested test (`titanic-nested-threshold.ipynb`): nested t **−0.0020 ± 0.0096** vs 0.5 (wins 6/25, loses 9, ties 10). Chosen t unstable (0.40–0.60). The +0.3 pt at 0.55 was shopping on the same OOF — optimistic. **Keep 0.5.**
- **Submission file:** 418 rows, 249 predicted died / 169 survived (rate 0.404 vs train 0.384). Schema matches `gender_submission.csv`. Written to `titanic-machine-learning-from-disaster/submission.csv`. **Not submitted.**
- Paired xgb − logreg-eng: tied. Features beat model family.

---

## Hypotheses for features (status)

| Hypothesis | Result |
|------------|--------|
| Title lifts over sex-only | **Confirmed** — only load-bearing feature in full model |
| FamilySize / IsAlone matter | Univariate yes; **redundant** once Title is in |
| HasCabin is signal | Univariate yes; **redundant** in full model |
| log1p(Fare) helps linear | **Not needed** (slightly better without it) |

**Still untested:** Title×Pclass interaction, deck letter, train-only family survival rate (leakage risk), Parch parent/child flag.

---

## Session log

- **2026-12-12** — Folder + data + first baselines (single 5-fold).
- **2026-12-12** — Repeated StratifiedGroupKFold 5×5 (MDS APM/CRISP-DM small-n).
- **2026-12-12** — Features + XGBoost. logreg-eng 0.823; XGB tied.
- **2026-12-12** — Ablation + threshold. Title load-bearing; ship 0.5.
- **2026-12-12** — Prepared `submission.csv` via `titanic-submission.ipynb`. Not submitted.
- **2026-12-12** — Nested threshold vs 0.5: no gain (paired Δ −0.002 ± 0.010). Confirmed ship 0.5.
- **2026-12-12** — Committed `c80829e` on `feat/titanic-eda-baselines`. Submitted (ref 59776091). Public LB **0.77272** vs CV 0.823 (LB noise / distribution; CV is the learning metric). Beat old 0.75837.
