# Kaggle & Data Science Projects

End-to-end machine learning projects built to sharpen modeling judgment: framing, validation, baselines, model choice, tuning, error analysis.

Background: Data engineer at an electric utility in Pittsburgh, PA. MS in Data Science (Pitt). Goal: full-stack data scientist — scope, build, deploy, and maintain ML solutions.

**Working docs:** each project folder is self-contained (`README.md` + `scratchpad.md`). Repo [`SCRATCHPAD.md`](./SCRATCHPAD.md) is an index only.

**Local tooling:** `scripts/` + `.venv/` + `data/<competition>/`. Use the `/kaggle` skill. Submissions are prepared as `submission.csv` only; nothing is submitted without an explicit go-ahead.

---

## Status

| Project | Folder | Status | Public score |
|---------|--------|--------|----------------|
| GreenGrid energy forecast | [`greengrid-energy-forecast/`](./greengrid-energy-forecast/) | Submitted (parked) | (earlier) |
| Titanic | [`titanic-machine-learning-from-disaster/`](./titanic-machine-learning-from-disaster/) | **Submitted** | **0.77272** acc |
| House Prices | [`house-prices-advanced-regression/`](./house-prices-advanced-regression/) | **Submitted** | **0.13497** RMSLE |
| Digit Recognizer | [`digit-recognizer/`](./digit-recognizer/) | **Submitted** | **0.98710** acc |
| Disaster Tweets | [`disaster-tweets/`](./disaster-tweets/) | **Submitted** | **0.80263** F1 |
| Credit Card Fraud | [`credit-card-fraud/`](./credit-card-fraud/) | Planned | — |
| Pittsburgh home-sale propensity | [`pittsburgh-housing-model/`](./pittsburgh-housing-model/) | Planned (deep dive) | — |

---

## Completed

### [Titanic: Machine Learning from Disaster](./titanic-machine-learning-from-disaster/)

https://www.kaggle.com/competitions/titanic

Binary classification (`Survived`). Repeated **Ticket-grouped** CV (5×5). Engineered features (`Title` load-bearing); logistic beat XGBoost on this n. Threshold **0.5** (nested threshold test: no gain).

**Submitted** ref `59776091` — public accuracy **0.77272** (CV ~0.823).

### [House Prices: Advanced Regression](./house-prices-advanced-regression/)

https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques

Cross-sectional regression on Ames (`SalePrice`, RMSLE). Careful NA parse (`"None"` / `"NA"`), domain features, train-only `GrLivArea>4000` drop. **Ridge beat XGBoost** after that policy (CV 0.114 vs 0.123).

**Submitted** ref `59781754` — public RMSLE **0.13497** (CV ~0.114).

### [Digit Recognizer](./digit-recognizer/)

https://www.kaggle.com/competitions/digit-recognizer

Multiclass digits (0–9). Phase 1 ladder + error analysis + fair Phase 3 (full k-NN, fixed RBF SVM). **TinyCNN** wins (CV 0.9865). Light lift on public board.

**Submitted** ref `59823530` — public accuracy **0.98710**.

### [GreenGrid: Household Energy Consumption Forecasting](./greengrid-energy-forecast/)

https://www.kaggle.com/competitions/green-grid-forecasting-daily-household-energy-consumption

Panel-style energy forecast (XGBoost + SHAP). **Submitted earlier; parked.** Methodology caveats documented in the project README.

---

## Planned — problem-type tour

| Project | Problem type | Key new skills |
|---------|--------------|----------------|
| [Disaster Tweets](./disaster-tweets/) | Binary text | TF-IDF, embeddings, unstructured data |
| [Credit Card Fraud](./credit-card-fraud/) | Imbalanced binary | PR-AUC, SMOTE inside CV, threshold tradeoffs |

---

## Planned — deep dive

### [Pittsburgh Home Sale Propensity Model](./pittsburgh-housing-model/)

Predict which Allegheny County properties are most likely to list in the next ~6 months (WPRDC data). Combines tour skills with real data acquisition, ownership histories, and spatial features. Optional deployment track: FastAPI, Docker, AWS, MLflow.

---

## Problem-type coverage matrix

| Project | Data type | Problem type | Output | Key lesson |
|---------|-----------|--------------|--------|------------|
| GreenGrid | Tabular, temporal | Panel forecasting | kWh | Temporal split; park honestly |
| Titanic | Tabular | Binary classification | Survived | Grouped CV; features > model family |
| House Prices | Tabular, cross-sectional | Regression | SalePrice | Parse + outlier policy flip model ranking |
| Digit Recognizer | Image grid | Multiclass | Digit 0–9 | Conv vs k-NN/SVM; public 0.987 |
| Disaster Tweets | Text | Binary | Disaster 0/1 | Chars > bigrams; public F1 0.803 |
| Credit Card Fraud | Tabular, imbalance | Rare-event binary | Fraud 0/1 | (planned) |
| Pittsburgh propensity | Public admin + spatial | Rare-event binary | List-likely score | (planned) |

---

## How we work

1. Frame the problem and metric before code.  
2. Lock validation (time / group / stratified) before models.  
3. Record honest baselines (median, persistence, simple linear).  
4. EDA + leakage audit + **careful CSV parse**.  
5. Features, then model family; ablate when claiming what matters.  
6. Tune late; freeze complexity before the reported score.  
7. Error analysis + write-up in the project README.  
8. Prepare `submission.csv` only; submit on explicit request.

AI assists with code and research; framing, validation design, hypotheses, and post-mortems stay with Scott. Details: [`SCRATCHPAD.md`](./SCRATCHPAD.md).
