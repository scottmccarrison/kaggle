# Digit Recognizer

**Status:** **Submitted** 2026-12-12 (ref `59823530`, public accuracy **0.98710**).  
**Kaggle:** https://www.kaggle.com/competitions/digit-recognizer  
**Local data:** `../data/digit-recognizer/`  
**Metric:** Accuracy (multiclass 0–9)  
**Notebooks:** `digit-recognizer.ipynb`, `digit-error-analysis.ipynb`, `digit-knn.ipynb`, `digit-svm.ipynb`, `digit-submission.ipynb`  
**Submission:** `submission.csv` — TinyCNN, CV **0.9865 ± 0.0005**, public **0.98710**

---

## Problem

Classify 28×28 grayscale handwritten digits (0–9). First **vision / CNN** tour project.  
**Teaching goal:** tensors, softmax, cross-entropy, what convolutions add vs a flat MLP.

---

## Phase 1 decisions (locked)

| Choice | Decision |
|--------|----------|
| Validation | `StratifiedKFold(5, shuffle, seed=42)` + **inner 15%** early stop |
| Scaling | `pixel/255` → [0, 1] for every model |
| Ladder | Majority → logistic → MLP(256) → tiny CNN |
| MLP | `784 → 256 ReLU → 10` (modest ruler, not the star) |
| CNN | Conv32–pool–Conv64–pool–Dense64–softmax |
| Training | Adam, batch 128, max 30 epochs, patience 5, seed 42 |
| Phase 1 done means | **CV table only** — pick model / prepare submission later |

Process: Phase 2 (representation/augmentation) and Phase 3 (challengers: k-NN, SVM, deeper nets) only after reviewing this table.

---

## Results (Phase 1, outer CV)

From `scripts/run_notebook.py digit-recognizer/digit-recognizer.ipynb` (2026-12-12).

| Model | Accuracy (mean ± std) | Folds |
|-------|------------------------|-------|
| majority | 0.1115 ± 0.0000 | canary (10-class floor) |
| logistic (pixels) | 0.9185 ± 0.0009 | strong linear |
| MLP(256) | 0.9712 ± 0.0039 | neural, no spatial structure |
| **TinyCNN** | **0.9865 ± 0.0005** | 2 conv blocks |

**CNN − MLP (paired folds):** +0.013, +0.018, +0.021, +0.013, +0.011 (mean **+0.015**, wins **5/5**).

Early stop `best_epoch` (MLP): 17, 20, 8, 22, 15 · (CNN): 9, 8, 8, 18, 7.

---

## Takeaways

1. **Canaries passed.** Majority ≈ 11%; logistic 92%; nothing stuck at chance or 100%.
2. **Convolution earned its keep:** tiny CNN beats a larger-width MLP on **every** fold by ~1.5 points. Spatial windows are not decoration.
3. **CNN is extremely stable** here (std 0.0005) vs MLP (std 0.0039). Early stop lands in 7–18 epochs; 30-epoch cap is plenty.
4. Logistic at 0.92 is a serious floor — a “bad” CNN is still a big jump from raw pixels.

---

## Phase 3 challengers (same 5 folds, `/255`, full train)

| Model | Accuracy | vs TinyCNN |
|-------|----------|------------|
| Full k-NN (`k=5`, Euclidean, uniform) | 0.9670 ± 0.0008 | −0.020 |
| RBF SVM **fixed** (`C=1`, `gamma='scale'`) | 0.9753 ± 0.0008 | −0.011 |
| **TinyCNN** | **0.9865 ± 0.0005** | — |

No subsample on k-NN. SVM not grid-searched (lower bound).  
**Winner: TinyCNN.** Instance matching and fixed max-margin on raw pixels do not catch the CNN.

---

## Error analysis (OOF TinyCNN)

- OOF acc **0.9863**, **576 / 42,000** wrong (1.37%).
- Weakest recall: **9 (0.978)**, **2 (0.980)**.
- Top confusions: **4↔9**, **2↔7**, **9→8/7**. Mild structure, not a broken class.

---

## Submission (prepared, not submitted)

`digit-submission.ipynb` → `submission.csv` (28,000 rows, `ImageId,Label`).

- TinyCNN refit on all 42k labels; early stop on **15% inner** slice (best epoch 9, inner acc 0.989).
- Predicted label counts look plausible (roughly balanced; 5 slightly lower).
- **Prepare-only** until Scott says **submit Digit**.

**Kaggle result (2026-12-12):** ref `59823530`, **public accuracy 0.98710** (CV 0.9865 — board slightly higher, good sign). 4 submits remaining that day.

---

## Decision log

- 2026-12-12: All Phase 1 choices made one-at-a-time (framing, CV, ladder, /255, MLP ruler, tiny CNN, Adam/128/30/patience 5, stop at table).
- 2026-12-12: Phase 1 results: TinyCNN 0.9865 beats MLP 5/5 folds.
- 2026-12-12: Error analysis: 4/9 and 2/7 pairs; no broken class.
- 2026-12-12: Phase 3: full k-NN 0.967, fixed RBF SVM 0.975; both lose to TinyCNN.
- 2026-12-12: Locked TinyCNN; prepared `submission.csv`. Not submitted.

---

## Next

- [x] EDA + Phase 1 ladder
- [x] CV table
- [x] Error analysis
- [x] Phase 3: full k-NN + fixed RBF SVM
- [x] Prepare `submission.csv`
- [x] Submit (ref `59823530`, public **0.98710**)
- [ ] Optional: inner-tuned SVM / augmentation if we ever chase more accuracy

