# NLP Getting Started: Disaster Tweets

**Status:** **Submitted** 2026-12-12 (ref `59871501`, public F1 **0.80263**).  
**Kaggle:** https://www.kaggle.com/competitions/nlp-getting-started  
**Local data:** `../data/nlp-getting-started/`  
**Metric:** **F1** on class 1 (real disaster)  
**Notebooks:** `disaster-tweets.ipynb`, `disaster-error-analysis.ipynb`, `disaster-threshold-audit.ipynb`, `disaster-keyword-audit.ipynb`, `disaster-bigram-audit.ipynb`, `disaster-char-audit.ipynb`, `disaster-combo-audit.ipynb`, `disaster-submission.ipynb`  
**Submission:** `submission.csv` — word + char + keyword, thr=0.5, CV F1 **0.772**, public **0.80263**

---

## Problem

Binary classification: is a tweet about a **real** disaster?  
Figurative language is the hard part (“this exam is a disaster”). First **NLP** tour project.

---

## Phase 1 decisions (locked)

| Choice | Decision |
|--------|----------|
| Features | **`text` only** (no `keyword` / `location` yet) |
| Validation | `StratifiedKFold(5, shuffle, seed=42)`; TF-IDF **inside** fold |
| Vectorizer | Word TF-IDF, `min_df=2`, (1,1), lowercase + URL/`@` cleanup |
| Model | `LogisticRegression(C=1.0, class_weight=None, max_iter=1000)` |
| Threshold | **Fixed 0.5** |
| Done | Stop at table; discuss before audits / submission |

**Why text-only first:** the real world does not hand you a normalized `keyword`. We will add it later as a **measured** audit, not as the first baseline.

---

## Results (Phase 1, outer F1 @ 0.5)

| Model | F1 (mean ± std) | Precision | Recall | Folds |
|-------|-----------------|-----------|--------|-------|
| majority (always 0) | 0.000 ± 0.000 | — | — | F1 canary |
| **TF-IDF + logistic (text)** | **0.753 ± 0.010** | **0.833** | **0.688** | 0.762, 0.753, 0.737, 0.749, 0.765 |

**OOF confusion (rows true 0/1, cols pred):**

|  | pred 0 | pred 1 |
|--|--------|--------|
| **true 0** | 3889 | 453 |
| **true 1** | **1021** | **2250** |

**Reading**

- F1 **0.753** is a real baseline — not a dummy (dummy F1 = 0 on this metric).
- **Precision > recall (0.83 vs 0.69):** at 0.5 we are **conservative**. 1021 disaster tweets we **missed** (FN) vs 453 false alarms (FP).
- That is the cost of fixed 0.5 + mild class mix. Nested threshold is a later audit if we care about catching more disasters.

---

## Decision log

- 2026-12-12: One-at-a-time framing (F1, text-only, word TF-IDF, 0.5, C=1, stop at table).
- 2026-12-12: Phase 1 numbers (0.753 text-only). Error analysis + nested threshold (F1 flat; keep 0.5).
- 2026-12-12: Audits: keyword +0.006, bigrams −0.006, **char +0.011**, word+char+keyword **0.772**.
- 2026-12-12: Prepared `submission.csv` from that combo. Not submitted.

---

## Audit scoreboard (F1 @ 0.5)

| Setup | F1 |
|-------|-----|
| Majority | 0.000 |
| Word unigrams (text) | 0.753 |
| + keyword | 0.759 |
| + bigrams | 0.748 |
| Nested threshold (words) | 0.751 |
| Char (3–5) | 0.764 |
| Word + char | 0.766 |
| **Word + char + keyword** | **0.772** |

---

## Submission (prepared, not submitted)

`disaster-submission.ipynb` → `submission.csv` (3263 rows, `id,target`).

- Fit on all 7,613 train tweets.  
- Predicted disaster rate on test: **0.37** (train was 0.43) — plausible.  
- **Kaggle result:** ref `59871501`, **public F1 0.80263** (CV 0.772 — board a bit higher).

---

## Next

- [x] Phase 1 + errors + threshold + feature audits
- [x] Prepare `submission.csv`
- [x] Submit (ref `59871501`, public **0.80263**)
- [ ] Optional later: transformer / neural text model (Phase 3 curiosity)

