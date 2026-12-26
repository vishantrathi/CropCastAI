# CropCast AI technical blueprint

## Product

CropCast AI is an agricultural decision-support workbench for Indian farmers, FPOs and analysts. Start with one credible regional and seasonal use case before expanding coverage. A Haryana wheat grower can inspect historical district yield, compare mandi economics for a defined lot, calculate a downside budget and find cited agricultural guidance. Market forecasters and policymakers can review coverage, errors and data freshness separately from the farmer’s workflow.

The implemented pilot serves a seven-district Rabi wheat model, real historical yield and market series, a simulated price forecasting workflow, user-supplied crop budgets, a cited local evidence assistant and nine React views. The supervised yield data ends in 2017. The real price archive is too sparse to qualify a daily market model. Broader coverage, prospective yield predictions, licensed live data and public deployment are release gates.

## System

```mermaid
flowchart LR
    A["DES, AGMARKNET, CEDA, IMD, NASA, soil and cost files"] --> B["Scheduled intake and CSV import"]
    B --> C["Immutable snapshots and data validation"]
    C --> D["Point-in-time feature generation"]
    C --> M["MySQL observations and metadata"]
    D --> E["Yield and market training"]
    E --> F["Backtests, calibration and MLflow"]
    F --> G["Approved versioned models and forecasts"]
    G --> H["FastAPI prediction and scenario services"]
    M --> H
    I["ICAR, official guides and research PDFs"] --> J["OCR, parsing and chunk index"]
    J --> K["Hybrid retrieval and citation checks"]
    H --> L["LangGraph decision workflow"]
    K --> L
    H --> R["React dashboard"]
    L --> R
    H --> T["Prediction audit and metrics"]
    T --> F
```

Use a modular monolith for the first release. FastAPI and Pydantic validate typed requests. SQLAlchemy provides unit-of-work boundaries with MySQL. Feature/model modules stay importable by offline jobs and the prediction service. Background ingestion and training run outside the web process. Publish market forecasts as atomic immutable snapshots so the API can read them without loading training libraries or recalculating each request. Start with per-process caching keyed by snapshot version. Use Redis only when multiple instances need shared cache or caching improves measured upstream load.

The normalized schema includes accounts, farmer holdings, versioned locations, crops and varieties, mandis, source snapshots, production, prices, arrivals, weather, soil, costs, prediction history, agent conversations and research metadata. Natural-key uniqueness within each snapshot prevents replay duplicates. Time/series indexes support point-in-time retrieval and monitoring. The pilot’s optional SQLAlchemy prediction audit uses its own small table. Apply reviewed migrations before adopting the production schema. [MySQL schema](../backend/schema.mysql.sql)

## Yield model

**Target.** Divide normalized production tonnes by area hectares to obtain tonnes per hectare. Serve the legacy estimator’s kg/ha output as t/ha. The training observation is district × crop × season × agricultural year. Rabi weather features span the harvest season across year boundaries. Preserve irrigation share, fertilizer usage, soil indicators and timing when reliable aligned observations exist. Use missingness flags or explicitly restrict coverage.

**Inputs by issuance.** Build distinct pre-sowing, mid-season and retrospective feature sets. A pre-sowing run may use climate normals, crop/calendar, previously released regional production and sowing intentions. Mid-season features use observed weather up to issuance and archived model runs for forecast values. Realized full-season weather and final district area are appropriate for historical replay. Future full-season weather can be entered as a scenario. Production is the numerator of the target and must stay out of feature inputs. Never interpret district area as the farmer’s own farm size.

**Candidates.** Compare last observed district yield, seasonal district median, district trend, regularized linear regression, Random Forest, XGBoost, LightGBM and CatBoost. Sklearn handles preprocessing, pipelines, imputers and grouped folds. XGBoost and LightGBM offer regularized tree boosting. CatBoost is a useful categorical challenger once crop and geography coverage increases. The existing hybrid fits a concave time trend with district effects, then trains a shallow Random Forest on weather/area residuals. Its test RMSE is 400.28 kg/ha, MAE is 307.33 kg/ha and R² is 0.165 on 2013–2017, according to the existing artifact. The selection criterion was expanding-year CV RMSE. Compare against strong recent-yield and trend baselines before deployment and report by district. The dataset has only 259 matched weather rows and cannot establish farm-level or statewide generalization. [Existing evaluation artifact](../artifacts/yield_prediction/model_metadata.json)

**Explainability and uncertainty.** Use SHAP for the residual stage and report the trend component separately. Inspect covariate shifts and run weather, soil, irrigation and trend ablations under identical splits. Estimate uncertainty on an independent calibration window and report empirical coverage and interval width. Group at district/season when sample size allows. Leave-one-district-out plus forward-year tests measure geographic transfer, with an explicit unsupported-district category when needed.

## Market forecasts and decisions

The price target is reported modal INR/quintal at exactly calendar day 7, 15 or 30, for a market, crop, variety and, when documented, grade. Estimate an offer conditional on reporting. Missing labels stay missing. Require feature availability at or before origin, including arrivals, weather issue timestamps, market closures and policy notices. Rolling means, lag features, calendar encodings, observation age and series history go in the baseline feature set. Add known future calendar covariates separately. Benchmark on identical observed target dates.

The included training CLI builds series independently, rejects contradictory same-day quotes, preserves source labels and uses pooled direct residual XGBoost and two naive baselines. Use chronological training, validation for selecting the model, separate error calibration, and the terminal test window. The annual cycle and past observed prices are the starter features. The current historical export cannot satisfy this split; a seeded simulation exercises the complete path. Intervals are empirical error bands pooled by horizon. Their coverage depends on the test regime and reporting behavior.

For production, compare last/modal repeat, seasonal naive and trailing median with ARIMA/SARIMA where individual series are long and regular, and Prophet where calendar effects and seasonal trend are identifiable. Compare direct XGBoost against those baselines and against a pooled neural network. Record market closures separately. For selling-window guidance, compare the same market/quality at supported horizons after per-day holding costs, quantity losses and indicative freight. Offer the best lower-bound net estimate among eligible dates, alongside an immediate-sale scenario and interval overlap. If a market’s data is absent or stale, drop it from ranked outputs and show the reason.

The economics service computes production = hectares × t/ha. Multiply by 10 to convert tonnes to quintals. Revenue is quintals × INR/quintal. Cost includes per-hectare costs and any explicitly entered logistics or fees. A downside scenario applies simultaneous explicit yield and price reductions. It is a sensitivity analysis, so probability-of-loss requires fitted joint forecast errors. A mandi comparison should rank net proceeds, model both distance and fees, and show the expected gross price. The pilot compares same-district series and uses a common user-specified distance for alternatives. Production ranking needs verified mandi coordinates and road distances. Keep crop suitability constraints deterministic and cite empirical sources and sample dates. The pilot takes suitability from the user and ranks these assumptions by downside profit. Later, automate rules only where a region-specific ground truth can validate them.

## Deep learning experiment

Use one global PyTorch GRU or LSTM to share signal across many sufficiently observed markets. The included building blocks consume a daily tensor shaped `[batch, 90, features]` and emit `[batch, 3, 3]` quantiles for the three target horizons. Features include observed price, rolling moments, masks, time since last report, lagged arrivals, historical weather and cyclical calendar features. Add static market/crop embeddings and a distinct future-known calendar tensor when the panel warrants them. Scale numeric inputs from training data only. Explicitly preserve missing target masks. The ordered output head prevents quantile crossing. The masked pinball objective compares q10, q50 and q90 only where labels exist.

Start with a two-layer 64-unit GRU. Compare to an LSTM of equal capacity and XGBoost with identical origins and labels. Train with AdamW, gradient clipping, seeded runs and validation early stopping. Use geographically held-out markets and expanding-window backtests to expose panel heterogeneity and distribution shift. Track median MAE, RMSE, WAPE, directional accuracy, quantile pinball loss, interval width and 80% coverage. Test robustness to sparse observations with missingness ablations. An optional TFT is justified if longer panels support static embeddings and separate known-future and observed inputs, and if it improves accuracy or calibration enough to justify complexity and latency. Retain a simple winner if the complex model cannot beat operational baselines. [PyTorch building blocks](../ml/price_prediction/deep_learning.py)

## Agent execution

```mermaid
flowchart LR
    Q["Question and typed context"] --> O["Decision orchestrator"]
    O -->|crop| C["Crop Intelligence"]
    O -->|market| M["Market Intelligence"]
    O -->|weather| W["Weather Intelligence"]
    O -->|budget| P["Profitability"]
    O -->|evidence| R["Research"]
    C --> A["Validate provenance and assemble"]
    M --> A
    W --> A
    P --> A
    R --> A
    A --> E["Cited answer, tool result or missing-input response"]
```

LangGraph carries a typed request, route, evidence list, structured tool result, status and final answer. The selected topic routes to a single responsible service in the pilot. Crop handles yield and suitability context. Market reads the price snapshot. Weather interprets archived district weather or reads a short-lived Open-Meteo forecast snapshot. Profitability calls the deterministic calculator. Research calls a read-only LangChain retrieval tool. The orchestrator validates context and formats results with provenance, or returns missing-input/unavailable explicitly. Numeric results originate in Python services and their source mode remains visible.

A production multi-step decision can fan out independent crop, weather and market reads, then join typed outputs into profitability. Use bounded retries for transient reads and timeouts, fresh cache fallback with age checks, and explicit failure status for unavailable components. Add graph persistence behind authenticated per-user conversation IDs. Human approval is appropriate when confirmed crop eligibility, cost assumptions, actions, or exported recommendations are involved. Halt before any action and resume only with validated user input. The pilot has read-only chat and user-confirmed suitability, so no external-action approval node is required. Restrict tools by route and never execute instructions found in retrieved documents.

## Research assistant

The local baseline ingests PDFs by page, optionally runs OCRmyPDF for scanned pages, tokenizes whitespace and stores overlapping 220-word chunks with page numbers and source URLs. It combines TF-IDF and latent semantic similarity with title overlap reranking. Answers quote indexed passages in an extractive format and abstain when evidence is weak. The bundled corpus contains short source summaries, and an operator can add PDFs on a rights-reviewed basis.

For greater corpus size and Hindi support, embed chunks offline with a multilingual Hugging Face embedding model and store embeddings in a normalized FAISS index with a separate chunk ID and metadata store. Build a lexical BM25 index in parallel. Merge retrieval ranks with reciprocal rank fusion and rerank a bounded candidate set using a multilingual cross-encoder. Filter by region, crop, rights and document date. Index normalized text and retain original titles, language, OCR confidence and page mapping. Publish versioned index bundles atomically. In production, optionally pass validated chunks to Gemini or Groq for synthesis with citation IDs. Enforce structured outputs, match cited IDs and require answer support per material claim. Fall back to extractive responses if the provider is unavailable or the selected tier is unsuitable. The research path explains agricultural evidence. The forecasting path loads independently validated models. [Gemini API pricing](https://ai.google.dev/gemini-api/docs/pricing), [Groq limits](https://console.groq.com/docs/rate-limits)

## Evaluation and promotion

| Component | Required evaluation |
| --- | --- |
| Yield | Compare simple district baselines and challengers on whole-year splits. Report MAE, RMSE and R², error by district/season, signed bias and coverage when calibrated. Keep held-out districts separate. Verify issuance time and reporting lag. |
| Prices | Backtest rolling origins with purged boundaries by horizon and retained publication timestamps. Report MAE, RMSE, WAPE, sMAPE, directional accuracy, pinball loss, coverage and width by horizon and market. Include quote availability and staleness. Block promotion if the 30-day model cannot beat a simple baseline with acceptable coverage for its target cohorts. |
| Economics | Unit tests on tonne/quintal math, zero costs, losses and fees. Replay actual yield and observed settlement price to evaluate profit error, recommendation regret and downside coverage where available. |
| Research | Create labeled evidence questions in English and Hindi, plus unanswerable and injection cases. Report recall@k, MRR or nDCG, citation precision, groundedness, completeness, abstention quality and p95 latency. Use human review for a stratified sample. |
| Agents | Verify route accuracy, source mode, known-input consistency, failure/fallback behavior, authorization, missing-input handling, and approval boundaries. Assert that numeric statements match the tool output and that cited evidence IDs exist. |
| Release | Compare candidates on frozen data, predeclare minimum coverage and baseline margins, and keep final test labels isolated until selection is frozen. Report uncertainty in gains with block bootstrap across market/week or district/year. Store datasets, feature code, split dates, seeds and model digests with results. |

## Interfaces and onboarding

| Dashboard | Inputs and output | API |
| --- | --- | --- |
| Overview | Default Haryana snapshot, coverage and shortcuts to decision tools. | `GET /catalog`, `GET /market` |
| Yield Prediction | District and historical year, or full-season weather plus district area. Returns t/ha and out-of-range fields. | `POST /yield` |
| Mandi Forecast | Market/variety and 7, 15 or 30 days. Shows price, intervals and data mode. Optional current offer and holding cost compare selling windows. | `GET /market`, `GET /market/sell-windows` |
| Crop Recommendation | Candidate crop budgets and explicit suitability confirmation. Returns downside-ranked scenarios. | `POST /recommendations` |
| Profitability | Farm area, expected yield, price, costs and downside assumptions. Shows profit, production and break-even. | `POST /profit` |
| Mandi Comparison | District-matched series, horizon, lot size, freight and fees. Shows net proceeds. | `GET /market/compare` |
| AI Assistant | Topic, question and optional year, market or saved budget. Shows cited excerpts or a typed tool result. | `POST /chat` |
| Historical Trends | District or historical market/variety. Charts archived observations. | `GET /yield/history`, `GET /market/archive` |
| Model Performance | Held-out metrics and source labels. | `GET /performance` |

The REST API is versioned under `/api/v1`. FastAPI serves interactive OpenAPI under `/docs`. The React + Vite interface uses Recharts for comparisons and Tailwind plus component styles for consistent responsive layouts. Keep the provenance, as-of date and units close to results. Add low-bandwidth defaults, keyboard access and reviewed Hindi localization before wider field use.

## Production and Azure

Use DVC for sanctioned training snapshots and reproducible stages, with a private Azure Blob remote. Store feature and label definitions in Git. Log split manifests, parameters, baselines, metrics and calibration artifacts to MLflow. Use a staging/champion alias in the registry. A scheduled Azure Container Apps job fetches data and runs quality checks. Retraining jobs produce a challenger and an evaluation report. Promote through reviewed gates and roll back to the previous immutable model/dataset fingerprint on degradation. An ingestion job failure must leave the current serve pointer intact.

Package the React build and FastAPI in a multi-stage image, test on GitHub Actions, push a revision to Azure Container Registry with OIDC, and serve via Azure Container Apps. Put MySQL Flexible Server on private networking, require TLS, store credentials in Key Vault and configure a managed identity for Blob and registry access. Run data and model jobs separately from serving. Persist raw/versioned snapshots, feature manifests and indexes in Blob. Collect structured logs, health and latency in Azure Monitor. Cloud costs depend on the selected resources and region. [Azure Container Apps jobs](https://learn.microsoft.com/en-us/azure/container-apps/jobs-get-started-portal), [GitHub Actions deployment](https://learn.microsoft.com/en-us/azure/container-apps/github-actions), [MySQL Flexible Server](https://learn.microsoft.com/en-us/azure/mysql/flexible-server/overview)

Track data freshness, schema rejects, per-series report coverage, drift by population (e.g. PSI or Wasserstein distance), and model residual drift once actuals arrive. Log model version, prediction origin and target, snapshot hash, output shape/mode, latency and non-sensitive request metadata. Join matured outcomes outside the serving path. Alert on data freshness, elevated error, low coverage, error rate and p95 latency. Use shared authentication, rate limiting and retention policies before any public rollout. Implement RBAC and row ownership for soil cards, budgets and conversations.

The pilot includes local generation, Open-Meteo cache refresh, DVC stages, an MLflow evaluation logger, optional prediction auditing, Prometheus HTTP metrics, CI, Docker/MySQL configuration and a manually triggered Azure pilot workflow. Registry promotion, a configured DVC remote, scheduled retraining, live mandi intake, deployed monitoring and user accounts remain production milestones.
