# Scratchpad (repo index)

Cross-project map only. **Each project keeps its own `scratchpad.md` + `README.md`.** Do not put project-level plan/decisions here.

**Last updated:** 2026-12-12

---

## Project scratchpads

| Project | Folder | Scratchpad | Status |
|---------|--------|------------|--------|
| House Prices | `house-prices-advanced-regression/` | [scratchpad.md](./house-prices-advanced-regression/scratchpad.md) | **Submitted — public 0.13497** |
| Titanic | `titanic-machine-learning-from-disaster/` | [scratchpad.md](./titanic-machine-learning-from-disaster/scratchpad.md) | **Submitted — public 0.77272** |
| GreenGrid | `greengrid-energy-forecast/` | [scratchpad.md](./greengrid-energy-forecast/scratchpad.md) | Submitted (parked) |
| Digit Recognizer | `digit-recognizer/` | [scratchpad.md](./digit-recognizer/scratchpad.md) | **Submitted — public 0.98710** |
| Disaster Tweets | `disaster-tweets/` | [scratchpad.md](./disaster-tweets/scratchpad.md) | **Submitted — public 0.80263** |
| Credit Card Fraud | `credit-card-fraud/` | [scratchpad.md](./credit-card-fraud/scratchpad.md) | **Model of record (LGBM PR-AUC 0.864)** |
| Pittsburgh propensity | `pittsburgh-housing-model/` | [scratchpad.md](./pittsburgh-housing-model/scratchpad.md) | Planned (deep dive) |

---

## Repo-level decisions

| Date | Decision |
|------|----------|
| 2026-12-12 | Skill-building over leaderboard rank |
| 2026-12-12 | **Projects are self-contained** — own README + scratchpad; no cross-project note mixing |
| 2026-12-12 | Prepare `submission.csv` only; never auto-submit |
| 2026-12-12 | Project venv `.venv/`; data under `data/<slug>/` |
| 2026-12-12 | GreenGrid parked |
| 2026-12-12 | AI policy: Scott owns framing, CV, hypotheses, post-mortems |

---

## Repo-level findings

- Kaggle token: `~/.kaggle/access_token` (KGAT, 0600). Never print. Accept competition rules in a browser before download.
- Run notebooks: `scripts/run_notebook.py`. Download: `scripts/download_competition.py <slug>`.
- Copy-paste across project notebooks is how GreenGrid labels ended up in House Prices. Re-implement with intent.

---

## Session log

- **2026-12-12** — House Prices submitted (ref 59781754, public RMSLE **0.13497**, CV 0.114). Ridge + domain + train GrLivArea>4000 policy. Branch `feat/house-prices-cleanup`. GreenGrid parked; Titanic 0.77272.
