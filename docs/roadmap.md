# Solo implementation roadmap

At 1–2 hours a day, five or six days a week, plan for approximately **15–20 weeks**. Keep a short lab notebook for each phase. Record one baseline, a failure case and the reasoning behind the model or design you select.

| Phase | Time | Objective and tasks | Folders and technologies | Deliverable and definition of done |
| --- | --- | --- | --- | --- |
| 1. Data collection and EDA | 2–3 weeks | Audit data rights, units and availability; build year and location mappings; inspect yield distributions and per-mandi reporting gaps. | `datasets/`, `notebooks/`, `ml/ingest/`; pandas, plotting, DVC. | Reproducible intake manifest and EDA notebook. Checks catch duplicates, illegal units, missing keys and cross-season joins. Named market series meet documented minimum coverage or are recorded as unavailable. |
| 2. Crop yield ML | 2 weeks | Build issuance-specific features, district/season baselines, sklearn and boosted candidates; measure held-out districts and explain the selected model. | `ml/yield_prediction/`, `ml/explainability/`; sklearn, RF, XGBoost, LightGBM, CatBoost, SHAP. | Training artifact with data and fold manifest. Year split and availability assertions pass. Each new feature is justified by an ablation. |
| 3. Mandi forecasting | 2–3 weeks | Create per-series calendar, lag and weather-alignment features, strong naive models, ARIMA/SARIMA and Prophet comparisons and direct XGBoost. | `ml/price_prediction/`, `artifacts/price_prediction/`; pandas, statsmodels, Prophet, XGBoost. | 7/15/30 snapshots with calibration and final test metrics. Exact-date alignment and no future features verified. The demo only illustrates behavior until adequate price data passes gates. |
| 4. Deep learning | 1–2 weeks | Construct window datasets, masks, scaling and a shared GRU/LSTM. Add TFT only if known-future covariates and panel depth support it. | `ml/price_prediction/deep_learning.py`; PyTorch and optional PyTorch Forecasting. | Label/shape tests, loss and coverage tables, and documented selection versus XGBoost. Record training cost and inference latency. |
| 5. Economics and recommendations | 1 week | Implement revenue and cost math, risk sensitivity, verified suitability constraints, net transport ranking and sell-window comparison. | `backend/services.py`, `tests/`; Pydantic and Python. | Explainable user-entered scenarios. Unit conversions, loss scenarios, unsupported crops and missing price cases are tested. |
| 6. Research assistant | 1–2 weeks | Curate source registry, ingest PDFs/OCR, evaluate lexical and dense retrieval. Add optional credential-gated synthesis if it improves answer quality. | `backend/knowledge.py`, `backend/knowledge_sources.json`, `tests/`; pypdf, OCRmyPDF, Hugging Face, FAISS, LangChain. | Known-text and scanned PDF checks, citation matching, missing-evidence abstention, and English/Hindi evaluation set with human review. |
| 7. LangGraph orchestration | 1 week | Add a typed state, narrow tool responsibilities, routing, fallbacks and human review for decisions that trigger actions. | `backend/workflow.py`, `tests/`; LangGraph, LangChain. | Deterministic test matrix covers every branch, input error, provider outage and approval boundary. Trace shows provenance for every tool value. |
| 8. FastAPI and storage | 1 week | Serve model snapshots, implement REST schemas and SQLAlchemy persistence, migrate MySQL and add access controls for farmer data. | `backend/`, `backend/schema.mysql.sql`; FastAPI, Pydantic, SQLAlchemy, Alembic, MySQL. | OpenAPI contract, repeatable migrations, API tests and a model upgrade/rollback check. Demo can run without a database service. |
| 9. React dashboard | 1–2 weeks | Build nine routes, mobile navigation, forms, accessible charts and source/as-of display. Field-test with realistic input ranges. | `frontend/src/`; React, Vite, Tailwind, Recharts. | Mobile and desktop flows validated, with loading, empty, stale and error states. Provenance survives every prediction and budget workflow. |
| 10. MLOps and Azure | 2 weeks | Add DVC remote and MLflow tracking, define drift and retraining gates, package images, configure Azure, and stage a rollout. | `.github/workflows/`, `Dockerfile`, `compose.yaml`, future `infra/`; GitHub Actions, Docker, Azure Blob, ACR, Container Apps, Azure MySQL, Monitor. | Dry-run jobs on sanctioned data, confirm TLS, migrations and readiness, verify monitoring and image rollback, then promote the authorized revision. |

The highest-value next milestone is a sufficiently dense, licensed AGMARKNET history. Measure series availability before taking on a live adapter, neural model or statewide UX. Working through the first four phases teaches the failure modes that matter most in a forecasting interview.

## Portfolio positioning

Five names are **CropCast AI**, **MandiField Intelligence**, **AgriYield Exchange**, **KhetMandi Analytics** and **Rabi Market Lens**.

**Synopsis.** CropCast AI integrates district-level crop yield modeling, point-in-time mandi price forecasting, scenario-based farm economics and cited agricultural retrieval in a FastAPI and React workbench.

**Resume bullets.** Replace bracketed fields only after the results are measured.

- Built a district-level Rabi wheat model with temporal validation, seasonal weather features and stage-specific SHAP explanations. Improved historical test RMSE by **[X%]** over **[strong baseline]** across **[N]** district-year observations.
- Developed a 7/15/30-day forecasting and calibration pipeline with calendar-aligned labels and time-based backtests. Achieved **[X% WAPE]** and **[Y% interval coverage]** on **[N]** eligible reports across **[M]** market series.
- Shipped a FastAPI and React decision workbench with scenario economics and a cited LangGraph assistant. Measured **[recall@k]**, **[citation precision]** and **[p95 latency]** on **[evaluation set and hardware]**.

Skills demonstrated include temporal validation, feature availability, sparse panel forecasting, experiment design, model serving, API and schema design, grounded QA, frontend integration and operational monitoring. The hardest technical work is auditing observed availability and series identity, testing out-of-region generalization, calibrating uncertainty under reporting gaps, and separating numeric results from language generation. The core decisions still execute without any hosted LLM.

## Interview questions

**How did you prevent leakage?** Build observed calendar labels from exact future target dates. Window inputs end at issuance. Fit preprocessors on training only and purge splits by target date. In yield forecasting, separate retrospective weather from information actually available at sowing.

**Why use a hybrid yield model?** District effects and a concave year term capture long-term trend. A shallow tree model can capture nonlinear weather residuals without asking a tree to extrapolate the year. Approve it only after a comparison against a strong trend and recent-yield baseline.

**Why can a price export be unusable even with hundreds of rows?** Frequency and coverage matter at market, crop, variety and grade grain. A late record in one district cannot fill gaps in another market. A few weeks of data cannot support separated longer-horizon validation.

**When is the neural model worthwhile?** A pooled recurrent model can share signals across enough markets and capture longer interactions. Use matched observed target dates and require improvement in both operational error and uncertainty across important cohorts.

**How does the AI answer avoid invented figures?** Forecasts and budgets come from typed tool outputs. Research answers use indexed text with citations. The workflow returns unavailable or insufficient evidence when the required input or evidence is missing.

**What would you monitor first?** Source freshness, eligible-series coverage, late revisions and failed joins. Join predictions to actuals as they mature to measure per-horizon error and interval coverage. Keep the previous model available for rollback.
