# Scratchpad — Digit Recognizer

Project-local working memory. Plan, decisions, blockers, findings, session log for **this project only**.

**Project folder:** `kaggle/digit-recognizer/`  
**Kaggle:** https://www.kaggle.com/competitions/digit-recognizer  
**Local data:** `kaggle/data/digit-recognizer/`  
**Last updated:** 2026-12-12 (submitted)

---

## Status

**Submitted.** ref `59823530`, **public 0.98710** (CV 0.9865). TinyCNN. 4 submits left that day.

---

## Decisions (all locked 2026-12-12)

| # | Choice | Decision |
|---|--------|----------|
| 1 | Problem | Multiclass digits; **accuracy**; first CNN |
| 2 | Validation | StratifiedKFold(5, seed=42) + inner 15% early stop |
| 3 | Phase 1 ladder | majority → logistic → MLP(256) → tiny CNN |
| 4 | Scaling | `pixel/255` for all models |
| 5–7 | Models / train | MLP 256 ruler; Conv32–64–Dense64; Adam/128/30/patience 5 |
| 8 | Process | Phases; no crippled experiments |
| 9 | k-NN | **Full** train (user: no handicaps) |
| 10 | SVM | **Fixed** `C=1`, `gamma='scale'` first (no grid) |
| 11 | Ship model | **TinyCNN** (beat k-NN and fixed SVM on 5/5 folds) |
| 12 | Submission | Prepare only; submit when Scott names Digit |

---

## Plan

1. ~~Phase 1 ladder~~ done.
2. ~~Error analysis~~ done.
3. ~~Phase 3: full k-NN + fixed RBF SVM~~ done.
4. ~~Prepare `submission.csv`~~ done (`digit-submission.ipynb`).
5. **Submit only if asked.** → **Done 2026-12-12** (ref 59823530, public **0.98710**).

---

## Blockers

- None.

---

## Findings

- **Phase 1:** majority 0.112, logistic 0.919, MLP 0.971, TinyCNN 0.9865 (CNN−MLP +0.015, 5/5).
- **OOF errors:** 576/42k (1.37%). Pairs 4↔9, 2↔7, 9→8/7. Recall 2/9 slightly weaker (~0.98).
- **Phase 3:** full k-NN **0.9670 ± 0.0008**; fixed RBF SVM **0.9753 ± 0.0008**. Both **below** TinyCNN. No subsample (k-NN), no grid (SVM).
- **Final fit:** TinyCNN on 42k, early stop inner 15%, best epoch 9 (inner 0.989). `submission.csv` 28000×2 `ImageId,Label`.

---

## Session log

- **2026-12-12** — One-at-a-time decisions through Phase 1. Error analysis. Phase 3 k-NN (full) + RBF SVM (fixed). Locked TinyCNN; prepared submission.
- **2026-12-12** — **Submitted** Digit (ref `59823530`). Public **0.98710** vs CV 0.9865.
