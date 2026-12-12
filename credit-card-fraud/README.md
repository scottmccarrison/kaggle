# Credit Card Fraud Detection

**Status:** planned (not started)  
**Source:** https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud (dataset, not a ranked competition)  
**Local data:** `../data/creditcardfraud/` (download when we start)  
**Metric:** PR-AUC (primary). ROC-AUC secondary. Accuracy is useless here.

---

## Problem

Imbalanced binary classification: fraud ~0.17% of transactions. Focus on precision-recall tradeoff, calibration, and cost of false negatives vs false positives.

**New skills:** class imbalance, resampling (SMOTE/undersample) **inside CV only**, PR-AUC, thresholding, Isolation Forest comparison.

---

## Validation (draft)

- Stratified KFold; **never** SMOTE before the split.
- Report PR-AUC, recall at fixed precision (e.g. 90%), and a cost matrix view.
- Time-based split if `Time` is a real sequence (check before choosing).

## Baselines (draft)

| Baseline | Definition |
|----------|------------|
| All-negative | predict never fraud (shows why accuracy lies) |
| Logistic regression | class_weight=balanced |
| Gradient boosting | unweighted, then weighted |

## Decision log

- 2026-12-12: Tour order after Disaster Tweets.

## Next

- [ ] Start after Disaster Tweets
