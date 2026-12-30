# CropCast AI

A Haryana wheat decision-support pilot using observed agricultural data. The dashboard includes historical yield estimates, observed mandi prices, weather, budgets and cited research.

## Run locally

From the repository root in PowerShell, with Python 3.12

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r dashboard/requirements.txt
.\.venv\Scripts\python.exe -m streamlit run dashboard/app.py
```

Open [the Streamlit dashboard](http://localhost:8501). It uses the same prediction and data services as the API.

To run the React dashboard and API, use Node.js 22 as well

```powershell
.\.venv\Scripts\python.exe -m pip install -r backend/requirements.txt
Push-Location frontend
npm ci
npm run build
Pop-Location
.\.venv\Scripts\python.exe -m uvicorn backend.main:app
```

Open [CropCast](http://127.0.0.1:8000/) or [API documentation](http://127.0.0.1:8000/docs).

## Real market data

Repository documentation describes a CEDA / AGMARKNET export with 946 Haryana wheat price reports dated 19 April through 23 September 2025, but that raw CSV is not present in this checkout. The figure is therefore not verified against a local dataset here, and no market history or forecast snapshot is bundled. Market forecasts remain unavailable until a genuine, authorized export is refreshed and passes the validation/backtest gates.

Train the exploratory pooled XGBoost models on the real export

```powershell
.\.venv\Scripts\python.exe -m ml.price_prediction.train_real
.\.venv\Scripts\python.exe -m ml.price_prediction.audit_archive
```

The experiment writes models and holdout metrics under `artifacts/price_prediction/`. Existing project notes report that the last-observed baseline outperformed XGBoost on all three holdouts, with only ten labels in the 30-day test. The raw export and generated price artifacts are absent from this checkout, so those results cannot be reproduced here and do not support publishing current predictions.

The paired price-only versus yield-augmented experiment is available with `python -m ml.price_prediction.integrated`. It requires market reports and yield rows with point-in-time `available_at` timestamps; the CEDA export and processed yield panel in this checkout do not meet that contract, so no integrated metric or forecast is published.

## Refresh AGMARKNET

CEDA requires a bearer token. Register through [CEDA](https://ceda.ashoka.edu.in/api) and set the token in the process environment. Keep it out of Git. The [API schema](https://api.ceda.ashoka.edu.in/documentation/) documents the price and market endpoints.

```powershell
$env:CEDA_API_KEY = Read-Host "CEDA API token"
.\.venv\Scripts\python.exe -m ml.ingest.refresh_markets --days 180 --interval-hours 6
```

The worker fetches reported prices, updates the archive and trains exploratory models. API access requires your token and remains unverified until an authenticated request succeeds. It preserves the previous archive when fetching fails. Forecast publication requires sufficient recent observations and independent validation. The API does not manufacture missing prices.

## Weather

```powershell
.\.venv\Scripts\python.exe -m ml.ingest.weather
```

This fetches seven-day Open-Meteo forecasts for supported districts. Cached forecasts expire after twelve hours. The public endpoint is subject to [non-commercial terms](https://open-meteo.com/en/terms).

## MySQL schema

Set `DATABASE_URL` to a reachable MySQL database, then apply the checked-in initial schema once with `python -m backend.migrate`. The migration runner records its version and checksum and safely skips an unchanged applied migration. It does not update an existing migration; schema changes require a new versioned migration.

## Project documentation

[Technical blueprint](docs/blueprint.md) · [Data sources](docs/data-sources.md) · [API](docs/API_DOCUMENTATION.md) · [Repository audit](docs/repository-audit.md) · [Roadmap](docs/roadmap.md) · [MySQL schema](backend/schema.mysql.sql)

Run API checks with `python -m unittest discover -s tests -v` from the activated environment. Docker and Azure configuration are included for staging. Live market ingestion requires configured credentials.
