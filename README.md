# Kaggle & Data Science Projects

End-to-end machine learning projects built to sharpen modeling judgment: framing, validation, baselines, model choice, tuning, error analysis.

Background: Data engineer at an electric utility in Pittsburgh, PA. MS in Data Science (Pitt). Goal: full-stack data scientist — scope, build, deploy, and maintain ML solutions.

**Working docs:** each project folder is self-contained (`README.md` + `scratchpad.md`). Repo [`SCRATCHPAD.md`](./SCRATCHPAD.md) is an index only.

**Local tooling:** `scripts/` + `.venv/` + `data/<competition>/`. Use the `/kaggle` skill. Submissions are prepared as `submission.csv` only; nothing is submitted without an explicit go-ahead.

---

## Status

| Project | Folder | Status |
|---------|--------|--------|
| GreenGrid energy forecast | [`greengrid-energy-forecast/`](./greengrid-energy-forecast/) | Submitted (parked) |
| House Prices | [`house-prices-advanced-regression/`](./house-prices-advanced-regression/) | **In progress** |
| Titanic | [`titanic-machine-learning-from-disaster/`](./titanic-machine-learning-from-disaster/) | **Active next** |
| Digit Recognizer | [`digit-recognizer/`](./digit-recognizer/) | Planned |
| Disaster Tweets | [`disaster-tweets/`](./disaster-tweets/) | Planned |
| Credit Card Fraud | [`credit-card-fraud/`](./credit-card-fraud/) | Planned |
| Pittsburgh home-sale propensity | [`pittsburgh-housing-model/`](./pittsburgh-housing-model/) | Planned (deep dive) |

---

## Completed

### [GreenGrid: Household Energy Consumption Forecasting](./greengrid-energy-forecast/)

https://www.kaggle.com/competitions/green-grid-forecasting-daily-household-energy-consumption

Predicting daily household electricity consumption for 1,500 households over a 14-day window using XGBoost and SHAP.  
**Submitted** — parked; known methodology caveats documented in the project README.

`XGBoost` `SHAP` `Time Series` `Panel Data` `Feature Engineering`

---

## In progress

### [House Prices: Advanced Regression](./house-prices-advanced-regression/)

https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques

Cross-sectional tabular regression on the Ames, Iowa housing dataset (79 features, 1,460 rows). Predicting `SalePrice` with RMSLE.

**Current:** EDA / missing-data prep. Blocking data bug in `MasVnrType` imputation. No model yet. Full state and plan in the [project README](./house-prices-advanced-regression/README.md).

`XGBoost` `LightGBM` `SHAP` `Cross-Sectional Regression` `Categorical Encoding`

---

## Planned — problem-type tour

Baseline competency across major ML problem types before going deep on any one. Each project adds one skill dimension.

| Project | Problem type | Key new skills |
|---------|--------------|----------------|
| [Titanic](./titanic-machine-learning-from-disaster/) | Binary classification | Precision/recall/F1/ROC-AUC, `predict_proba`, thresholds |
| [Digit Recognizer](./digit-recognizer/) | Multiclass / images | CNN/MLP, softmax, categorical cross-entropy |
| [Disaster Tweets](./disaster-tweets/) | Binary text | TF-IDF, embeddings, unstructured data |
| [Credit Card Fraud](./credit-card-fraud/) | Imbalanced binary | PR-AUC, SMOTE inside CV, threshold tradeoffs |

---

## Planned — deep dive

### [Pittsburgh Home Sale Propensity Model](./pittsburgh-housing-model/)

Predict which Allegheny County properties are most likely to list for sale in the next ~6 months using WPRDC assessment and sales records. Combines tour skills (classification, imbalance, real-estate tabular) with real data acquisition, ownership histories, and spatial features. Optional deployment track: FastAPI, Docker, AWS, MLflow.

---

## Problem-type coverage matrix

| Project | Data type | Problem type | Output | Key new skill |
|---------|-----------|--------------|--------|---------------|
| GreenGrid | Tabular, temporal | Panel forecasting | Continuous kWh | Temporal validation |
| House Prices | Tabular, cross-sectional | Regression | SalePrice | RMSLE + encoding |
| Titanic | Tabular | Binary classification | Survived 0/1 | Classification metrics |
| Digit Recognizer | Image grid | Multiclass | Digit 0–9 | CNN / deep learning |
| Disaster Tweets | Text | Binary classification | Disaster 0/1 | NLP pipeline |
| Credit Card Fraud | Tabular, extreme imbalance | Anomaly / binary | Fraud 0/1 | PR-AUC, resampling |
| Pittsburgh propensity | Public admin + spatial | Rare-event binary | List-likely score | Real data joins |

---

## How we work

1. Frame the problem and metric before code.  
2. Lock validation (time / group / stratified) before models.  
3. Record honest baselines (median, persistence, simple linear).  
4. EDA + leakage audit.  
5. Features, then model family.  
6. Tune late; freeze complexity before the reported score.  
7. Error analysis + write-up in the project README.

AI assists with code and research; framing, validation design, hypotheses, and post-mortems stay with Scott. Details: [`SCRATCHPAD.md`](./SCRATCHPAD.md).
