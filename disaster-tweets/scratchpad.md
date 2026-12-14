# Scratchpad — Disaster Tweets

Project-local working memory for **this project only**.

**Project folder:** `kaggle/disaster-tweets/`  
**Kaggle:** https://www.kaggle.com/competitions/nlp-getting-started  
**Local data:** `kaggle/data/nlp-getting-started/`  
**Last updated:** 2026-12-12 (submitted)

---

## Status

**Submitted.** ref `59871501`, **public F1 0.80263** (CV 0.772). Recipe: word + char + keyword logistic, thr=0.5.

---

## Decisions (locked 2026-12-12)

| # | Choice | Decision |
|---|--------|----------|
| 1 | Problem | Binary text classification; **F1** on disaster=1; first-NLP goal |
| 2 | Validation | StratifiedKFold(5, seed=42); preprocess **inside** fold; F1 mean ± std |
| 3 | Ladder | Majority → TF-IDF + logistic (text only); third rung later |
| 4 | Features | **`text` only** for Phase 1 (real world has no free `keyword`) |
| 5 | Vectorizer | Word TF-IDF, `min_df=2`, (1,1); bigrams/char later as audits |
| 6 | Threshold | **Fixed 0.5** |
| 7 | Logistic | `C=1.0`, `class_weight=None`, `max_iter=1000` |
| 8 | Done | **Stop at CV table**; discuss before audits / submission |

**Later audits (not done):** bigrams, char n-grams, `text+keyword`, nested threshold.

---

## Plan

1. ~~Download + profile~~ done.
2. ~~Lock decisions 1–8~~ done.
3. ~~Build + run Phase 1 notebook~~ done.
4. **Discuss** results; pick next audit or move on.
5. Submission recipe only after that talk.

---

## Findings

- Train 7613 (43% disaster), test 3263.
- **Phase 1 F1 @ 0.5:** majority 0.000; **TF-IDF + logistic 0.753 ± 0.010**. P 0.83 / R 0.69. FN 1021, FP 453.
- **Error analysis:** many FN/FP near 0.5; figurative speech, TV plots, thin news. Weights = real disaster vocab; misses are **usage**, not unknown words.
- **Threshold audit (nested):** fixed 0.5 F1 **0.7533** vs nested **0.7514** (paired Δ **−0.002 ± 0.012**, nested wins 2/5). Cut chosen 0.35–0.50. Nested **raises recall** (0.74 vs 0.69) and **drops precision** (0.78 vs 0.83). **F1 does not improve.** Keep **0.5** for F1; lower cut only if we prioritize recall as a product choice.
- **`keyword` audit:** text+keyword F1 **0.759 ± 0.016** vs text 0.753. Paired Δ **+0.006 ± 0.009** (B wins 3/5). Small lift; recall up (0.72 vs 0.69), precision down (0.81 vs 0.83). Metadata is **not** carrying the project — words already do most of the work.
- **Bigram audit:** uni+bigrams F1 **0.748 ± 0.013** vs unigrams 0.753. Paired Δ **−0.006 ± 0.003** (B wins **0/5**). Vocab ~5.5k → ~14.6k. Phrases **hurt** here (small n + sparse bigrams).
- **Char audit:** char_wb(3,5) F1 **0.764** (Δ +0.011 vs uni, **5/5**); word+char **0.766** (Δ +0.013, **5/5**). Char grams help messy social text.
- **Combo audit:** word+char+keyword F1 **0.772 ± 0.015** vs word+char 0.766. Paired Δ **+0.006 ± 0.003** (**5/5**). Best linear. P 0.82 / R 0.73.
- **Submission:** 3263×2 `id,target`. Test disaster rate 0.37. Schema OK.
- **Kaggle:** ref `59871501`, public F1 **0.80263** (better than CV 0.772).

---

## Session log

- **2026-12-12** — Error analysis + nested threshold. F1 unchanged (~0.75). Keep 0.5.
- **2026-12-12** — Audits one at a time (keyword, bigrams, chars, combo). Prepared `submission.csv`.
- **2026-12-12** — **Submitted** (ref `59871501`). Public **0.80263**.
