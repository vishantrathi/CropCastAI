# CropCast AI repository audit

Audit scope: tracked repository files and local artifacts in this checkout, reviewed 30 December 2026. This is a status report, not a claim that the full product roadmap is complete.

## Required implementation categories

- **Fully implemented for current pilot scope:** deterministic budget calculations; ranking of user-confirmed suitable crop scenarios; cited local research retrieval with insufficient-evidence abstention; API and React pilot packaging.
- **Partially implemented:** historical yield prediction; price forecasting pipeline and serving API; weather; global SHAP; React and Streamlit dashboards; persistence and deployment configuration.
- **Not implemented:** a validated result from real yield/supply data; production integrated forecast serving; user authentication; Alembic migrations; broad live data ingestion; production Azure release.
- **Implemented but not tested in this audit:** Streamlit runtime, MySQL Compose operations, and the Azure deployment workflow.
- **Broken:** no repository-level defect was confirmed by the executed checks. The host Python test command was blocked by missing dependencies, but the same tests passed in the built image.

## Status summary

| Area | Status | Evidence and remaining work |
| --- | --- | --- |
| Yield data and model | Implemented for a historical Haryana wheat pilot | Two processed CSVs are tracked. Model metadata records 259 weather-aligned district-year rows from 1981–2017, a persisted `yield_v1.1.0` hybrid model, expanding-year validation and a 2013–2017 held-out test. Original raw yield input is not tracked. |
| Yield serving | Implemented and exercised | FastAPI validates district/year and optional full-season scenario inputs, loads the persisted artifact, reports historical actuals separately, and flags out-of-training-range values. It is not a prospective sowing-time forecast. |
| Yield explainability | Partially implemented | Offline global SHAP artifacts and a generation script exist for the residual Random Forest. The API/UI expose global importance and a per-request interventional Monte Carlo Shapley approximation for residuals, with the trend reported separately; exact TreeSHAP waterfall output is not available. |
| Mandi data and forecasting | Partial; serving data unavailable in this checkout | CEDA intake, archive audit, chronological price experiments and the forecast snapshot builder exist. Repository documentation reports 946 Haryana wheat observations during 2025, but the raw CSV, generated archive, trained serving artifact and forecast snapshot are not tracked here. New price API routes were tested to return unavailable when snapshots are missing; the success response was tested against a mocked snapshot, not fresh market data. |
| Integrated yield/supply/price | Experiment and DVC stage implemented; real evaluation and serving blocked | A paired, point-in-time price-only vs. yield-augmented experiment with a horizon-sized label purge, DVC stage and explicitly gated API exist. No actual experiment result is published: the CEDA price export is absent, its release timestamps are unavailable, and the yield CSV has no publication timestamp. No validated arrivals/supply series is present. |
| Weather | Partial | NASA POWER-aligned historical features are part of the yield panel. An Open-Meteo cache fetcher and freshness validation exist; there is no tracked live cache. |
| Farm economics and recommendations | Implemented as user-input scenarios | Profit and downside math plus user-confirmed suitability ranking are exposed by the API, React and Streamlit. These are not verified agronomic recommendations. |
| Research assistant | Implemented as local retrieval | LangGraph routes typed requests to local evidence, forecast, weather and budget services. Research answers cite indexed sources and abstain when evidence is insufficient. No hosted LLM synthesis is used. |
| FastAPI | Partial | Health/readiness, catalog, yield, price, weather, budget, recommendations, chat, history, performance, model info and global/local yield explanations exist. The integrated route is an explicit availability gate, not a forecast service. Authentication, user management and Alembic migrations are absent. |
| Database | Partial; versioned bootstrap migration added | The MySQL DDL describes normalized agricultural, user and research tables. `python -m backend.migrate` applies the initial schema with a version/checksum ledger; the runtime prediction audit still uses its separate optional `prediction_events` table. This is a lightweight SQL migration runner, not Alembic. |
| React | Implemented pilot UI; feature scope partial | Nine hash-routed views cover overview, yield (including local/global explanations), mandi forecast/comparison, recommendations, budgets, assistant, history and model performance. Integrated intelligence and settings are absent. Market views depend on forecast/archive snapshots. |
| Streamlit | Implemented pilot UI; unverified here | Seven pages reuse the backend services for overview, mandi observations, yield, weather, economics, research and model evaluation. |
| Docker and CI | Partial | Docker image build, container API readiness and the missing-price behavior succeeded. Compose defines the API and MySQL, and CI specifies Python tests, frontend build and Docker build. Compose/MySQL operation was not verified; Compose has no Streamlit service. |
| Azure | Configured but not deployed | A manually triggered GitHub Actions workflow targets an externally configured Azure Container App and ACR. No live deployment was verified. |
| Automated tests | Present; 16 tests passed in the built image | `tests/test_workflows.py` covers API workflows, weather, budget, research, price features, integrated-forecast abstention, same-district point-in-time joining, paired chronological holdout equality, refusal when the real yield panel lacks release timestamps and when the market export is absent, migration statement validation, global SHAP and local Shapley additivity. MySQL schema migration was applied and rerun successfully on an ephemeral MySQL 8.4 instance. |

## Component dependency map

```text
datasets/processed + artifacts/yield_prediction
  -> ml/yield_prediction training/explainability
  -> backend/services (cached model, historical rows, scenarios)
  -> backend/main FastAPI -> frontend/src React
                         -> dashboard/app.py Streamlit

CEDA export (not present) -> ml/ingest/ceda
  -> ml/price_prediction validation/training -> price snapshot (not present)
  -> backend/services price readers -> FastAPI / React / Streamlit

backend/knowledge_sources.json + local indexed text
  -> backend/knowledge retrieval -> backend/workflow LangGraph
  -> FastAPI chat -> React / Streamlit

Optional DATABASE_URL -> backend/storage prediction_events
Dockerfile -> React build + FastAPI container
compose.yaml -> API container + MySQL
GitHub Actions -> CI checks; manual Azure pilot workflow
```

## Verification and release blockers

- Frontend lockfile install and production build succeeded during this audit.
- Backend tests passed inside the built project Docker image. Direct execution on the host was unavailable because `numpy` is missing and Python dependency installation was blocked by the environment's permission gate.
- The versioned initial schema was applied to an ephemeral MySQL 8.4 instance, rerun without duplicating tables, and confirmed in its migration ledger. This does not verify a user deployment database or future Alembic-based migrations.
- No price input or generated serving snapshot is tracked, so current price forecasts, market history and the integrated price workflow cannot be demonstrated without a real authorized data refresh.
- Current yield observations stop in 2017. Future scenario predictions require user-entered full-season weather and district area and should not be presented as forward-looking observed outcomes.
- The main storage path is optional and is not equivalent to applying the normalized MySQL schema. A production database migration and credentialed deployment have not been verified.
- No Azure resource configuration, credentials or live endpoint were available for deployment verification.

## External configuration still required

- **Market source:** provide a licensed CEDA/AGMARKNET export at `datasets/raw/haryana_wheat_prices_ceda.csv` with an `available_at` field, or configure `CEDA_API_KEY` for a provider export that includes release timestamps. This checkout contains neither the source file nor a generated validated price snapshot. The processed yield CSV also lacks `available_at`; obtain publication/revision timestamps for yield observations and an arrivals feed before evaluating a supply signal without leakage.
- **Database:** configure `DATABASE_URL` for a reachable MySQL instance, or set `MYSQL_PASSWORD` and `MYSQL_ROOT_PASSWORD` for Compose. The initial schema runner is testable, but it is not Alembic and no production migration history beyond the bootstrap exists. Database credentials are required to apply it to a deployment.
- **End-user identity:** configure an OIDC issuer, client ID, audience and redirect URI (for example, Microsoft Entra ID) before enabling farmer/user accounts. The Azure GitHub OIDC variables below authenticate CI to Azure; they are not end-user login configuration.
- **Azure:** configure the GitHub `azure-pilot` environment with `AZURE_ACR_NAME`, `AZURE_CONTAINER_APP`, `AZURE_RESOURCE_GROUP`, `AZURE_CLIENT_ID`, `AZURE_TENANT_ID`, and `AZURE_SUBSCRIPTION_ID`, plus the corresponding Azure federated OIDC identity and existing ACR/Container App resources. None were available or verified here.
