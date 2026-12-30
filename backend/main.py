from contextlib import asynccontextmanager
from typing import Annotated, Literal
import time

from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest

from backend import services, storage, workflow

REQUESTS = Counter("cropcast_http_requests", "HTTP responses", ["route", "status"])
LATENCY = Histogram("cropcast_http_duration_seconds", "HTTP response latency", ["route"])


@asynccontextmanager
async def lifespan(app):
    storage.init_store()
    yield


app = FastAPI(title="CropCast AI", version="1.0.0", lifespan=lifespan)
api = "/api/v1"


@app.middleware("http")
async def observe(request: Request, call_next):
    start = time.monotonic()
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        return response
    finally:
        route = getattr(request.scope.get("route"), "path", "unmatched")
        REQUESTS.labels(route, str(status)).inc()
        LATENCY.labels(route).observe(time.monotonic() - start)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/ready")
def ready():
    services.yield_model()
    return {"status": "ready", "price": services.price_snapshot()["source_mode"]}


@app.get("/metrics", include_in_schema=False)
def metrics():
    return Response(generate_latest(), headers={"Content-Type": CONTENT_TYPE_LATEST})


@app.get(api + "/catalog")
def catalog():
    return services.catalog()


@app.post(api + "/yield")
def predict(request: services.YieldInputs):
    result = services.estimate_yield(request)
    storage.audit("yield", result)
    return result


@app.get(api + "/yield/history")
def yields(district: str):
    return {"source_mode": "historical", "observations": services.yield_history(district)}


@app.get(api + "/weather")
def weather(district: str):
    return services.weather_forecast(district)


@app.get(api + "/market")
def market(market_id: Annotated[str, Query(max_length=300)]):
    return services.get_market(market_id)


@app.get(api + "/price/markets")
def price_markets():
    return services.price_markets()


@app.get(api + "/price/history")
def price_history(market_id: Annotated[str, Query(min_length=1, max_length=300)]):
    return services.price_history(market_id)


@app.post(api + "/price/forecast")
def price_forecast(request: services.PriceForecastInputs):
    result = services.forecast_price(request)
    storage.audit("price_forecast", result)
    return result


@app.post(api + "/integrated/forecast")
def integrated_forecast(request: services.IntegratedForecastInputs):
    return services.integrated_forecast(request)


@app.get(api + "/market/sell-windows")
def sell_windows(market_id: Annotated[str, Query(max_length=300)],
                 current_offer_inr_q: Annotated[float, Query(gt=0, le=10_000_000)],
                 holding_cost_inr_q_day: Annotated[float, Query(ge=0, le=100_000)]):
    return services.sell_windows(market_id, current_offer_inr_q, holding_cost_inr_q_day)


@app.get(api + "/market/archive")
def archive(market_id: Annotated[str | None, Query(max_length=300)] = None):
    snapshot = services.archive_snapshot()
    if market_id is None:
        return {**snapshot, "markets": [{k: v for k, v in market.items() if k != "history"}
                                         for market in snapshot["markets"]]}
    for market in snapshot["markets"]:
        if market["id"] == market_id:
            return {**market, "source_mode": "historical"}
    raise HTTPException(404, "Historical market series unavailable")


@app.get(api + "/market/compare")
def compare(district: str, crop: str, variety: str, horizon: Literal["7", "15", "30"] = "15",
            origin_market: str | None = None, distance_km: Annotated[float, Query(ge=0, le=500)] = 15,
            quantity_q: Annotated[float, Query(gt=0, le=100000)] = 10,
            transport_inr_per_km: Annotated[float, Query(ge=0, le=10000)] = 12,
            fee_inr_per_q: Annotated[float, Query(ge=0, le=100000)] = 0):
    return services.compare_market(district, int(horizon), crop, variety, origin_market,
                                   distance_km, quantity_q, transport_inr_per_km, fee_inr_per_q)


@app.post(api + "/profit")
def profit(request: services.Budget):
    result = services.budget(request)
    storage.audit("profit", result)
    return result


@app.post(api + "/recommendations")
def recommendations(request: services.Recommendation):
    result = services.recommend(request)
    storage.audit("recommendations", result)
    return result


@app.post(api + "/chat")
def chat(request: workflow.ChatInput):
    return workflow.chat(request)


@app.get(api + "/performance")
def performance():
    return services.performance()


@app.get(api + "/models/info")
def model_info():
    return services.model_info()


@app.get(api + "/models/explainability")
def explainability():
    return services.yield_explainability()


@app.post(api + "/models/explainability/local")
def local_explainability(request: services.YieldInputs):
    return services.local_yield_explainability(request)


dist = services.ROOT / "frontend/dist"
app.mount("/assets", StaticFiles(directory=dist / "assets", check_dir=False), name="assets")


@app.get("/", include_in_schema=False)
def dashboard():
    index = dist / "index.html"
    if not index.is_file():
        raise HTTPException(503, "Build the dashboard with npm run build in frontend, or run the Vite development server")
    return FileResponse(index, headers={"Cache-Control": "no-cache"})
