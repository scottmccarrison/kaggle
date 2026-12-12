# Digit Recognizer

**Status:** planned (not started)  
**Kaggle:** https://www.kaggle.com/competitions/digit-recognizer  
**Local data:** `../data/digit-recognizer/` (download when we start)  
**Metric:** Accuracy (multiclass 0–9)

---

## Problem

Multiclass image classification: 28×28 grayscale handwritten digits. First deep learning project.

**New skills:** image tensors, CNN/MLP in PyTorch, softmax, categorical cross-entropy, train/val curves.

---

## Validation (draft)

- Stratified KFold (5) or a single 90/10 stratified holdout for speed.
- Early stopping on an inner val split; report the untouched holdout (or outer fold).
- Compare MLP vs small CNN; do not jump to heavy augmentation until the baseline CNN is honest.

## Baselines (draft)

| Baseline | Definition |
|----------|------------|
| Majority class | predict most frequent digit |
| Logistic regression | flattened pixels |
| MLP | one hidden layer |
| Small CNN | 2 conv blocks |

## Decision log

- 2026-12-12: Tour order after Titanic.

## Next

- [ ] Start after Titanic
