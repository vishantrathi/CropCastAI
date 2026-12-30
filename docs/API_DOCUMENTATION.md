# CropCast AI API

FastAPI serves the interactive OpenAPI reference at `/docs`. Versioned endpoints use the `/api/v1` prefix. All prediction outputs include provenance or source mode; missing market snapshots are not replaced with sample values.

## Price endpoints

### `GET /api/v1/price/markets`

Returns the source mode, snapshot date and available market identifiers/labels. An unavailable snapshot is represented by `source_mode: "unavailable"` and an empty market list.

### `GET /api/v1/price/history?market_id=...`

Returns observations for a market series from the historical archive, including source, unit, district, commodity and variety. Returns `503` if no archive is available and `404` if the requested series is absent.

### `POST /api/v1/price/forecast`

Request:

```json
{
  "market_id": "[market id returned by /api/v1/price/markets]",
  "horizon": 7
}
```

`horizon` must be `7`, `15` or `30` calendar days. A successful response contains the latest observed modal price/date, the stored forecast point and interval, selected model and version when recorded, holdout metrics when available, market coverage, source and limitations. Forecasts are read from a generated, validated snapshot; this endpoint does not train a model per request.

Returns `503` when no validated snapshot or suitable horizon forecast exists, and `404` when the requested market series is not present in the snapshot.

## Other pilot endpoints

| Method and path | Purpose |
| --- | --- |
| `GET /health`, `GET /ready` | Liveness and model readiness |
| `GET /api/v1/catalog` | District, yield period, market and feature catalog |
| `POST /api/v1/yield`, `GET /api/v1/yield/history` | Historical yield replay, scenario estimate and district observations |
| `GET /api/v1/market`, `GET /api/v1/market/archive` | Market forecast snapshot and historical archive |
| `GET /api/v1/market/compare`, `GET /api/v1/market/sell-windows` | User-assumption mandi comparison and sale-window scenario |
| `GET /api/v1/weather` | Fresh cached district forecast |
| `POST /api/v1/profit`, `POST /api/v1/recommendations` | User-supplied economics and suitable-crop ranking |
| `POST /api/v1/chat` | Cited research or typed service workflow |
| `GET /api/v1/performance` | Stored model metadata, comparison and price experiment |
| `GET /api/v1/models/info` | Yield model provenance and current price snapshot status |
| `GET /api/v1/models/explainability` | Existing global residual-stage SHAP artifact; not a per-prediction explanation |
| `POST /api/v1/models/explainability/local` | Local interventional Monte Carlo Shapley approximation for a yield request |
| `POST /api/v1/integrated/forecast` | Accepts a district, market ID and 7/15/30-day horizon; validates district alignment when a snapshot exists, then returns `503` with the missing-data/experiment blocker until a combined model is published |

The integrated endpoint is a guarded release gate, not a combined prediction: it returns `503` until a validated market archive and leakage-audited experiment artifact are published. Local explanations are Monte Carlo Shapley approximations over the residual Random Forest, not exact TreeSHAP; the trend contribution is reported separately. Users/authentication are not implemented.

The paired research experiment is available with `python -m ml.price_prediction.integrated` and as the `integrated_price` DVC stage. It requires Haryana wheat market reports with an `available_at` timestamp and district yield observations with their own `available_at` release timestamp. It only uses exact-date future price labels and same-district yield values released strictly before each market observation, then compares price-only and yield-augmented XGBoost models on identical chronological target-date holdouts with a horizon-sized label purge before the earliest test origin. The current checkout does not have the timestamped inputs needed to run it.
