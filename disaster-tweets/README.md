# NLP Getting Started: Disaster Tweets

**Status:** planned (not started)  
**Kaggle:** https://www.kaggle.com/competitions/nlp-getting-started  
**Local data:** `../data/nlp-getting-started/` (download when we start)  
**Metric:** F1 (binary: real disaster or not)

---

## Problem

Binary text classification on tweets. First NLP project.

**New skills:** text cleaning, TF-IDF, embeddings, unstructured inputs, threshold choice for F1.

---

## Validation (draft)

- Stratified KFold (5) on the label.
- Any vectorizer/IDF **fit inside the fold** (Pipeline). No full-corpus TF-IDF then split.
- Report F1 at 0.5 and at a threshold chosen on inner val only.

## Baselines (draft)

| Baseline | Definition |
|----------|------------|
| Majority class | predict not-disaster |
| Keyword / length heuristics | crude rules |
| TF-IDF + logistic regression | standard baseline |
| TF-IDF + linear SVM | compare |

## Decision log

- 2026-12-12: Tour order after Digit Recognizer. DistilBERT only after TF-IDF baselines are recorded.

## Next

- [ ] Start after Digit Recognizer
