from typing import Literal, TypedDict

from fastapi import HTTPException
from langchain_core.tools import tool
from langgraph.graph import END, START, StateGraph
from pydantic import Field

from backend.knowledge import retrieve
from backend.services import (Budget, Inputs, YieldInputs, budget, estimate_yield, get_market,
                              historical_yields, weather_forecast)

Topic = Literal["research", "crop", "market", "weather", "profitability"]


class ChatInput(Inputs):
    question: str = Field(min_length=3, max_length=1000)
    topic: Topic = "research"
    district: str | None = None
    year: int | None = Field(default=None, ge=1981, le=2100)
    market_id: str | None = Field(default=None, max_length=300)
    budget: Budget | None = None
    weather_mode: Literal["historical", "live"] = "historical"


class State(TypedDict, total=False):
    request: ChatInput
    evidence: list[dict]
    result: dict
    answer: str
    status: str


@tool
def evidence_tool(question: str) -> list[dict]:
    """Retrieve cited passages from the local agricultural corpus."""
    return retrieve(question, limit=2)


def research(state: State) -> dict:
    evidence = evidence_tool.invoke({"question": state["request"].question})
    return {"evidence": evidence}


def crop(state: State) -> dict:
    request = state["request"]
    if not request.district or not request.year:
        return {"status": "needs_input", "answer": "Select a district and historical reference year."}
    return {"result": estimate_yield(YieldInputs(district=request.district, year=request.year))}


def market(state: State) -> dict:
    if not state["request"].market_id:
        return {"status": "needs_input", "answer": "Select a mandi series."}
    return {"result": get_market(state["request"].market_id)}


def weather(state: State) -> dict:
    request = state["request"]
    if request.weather_mode == "live":
        if not request.district:
            return {"status": "needs_input", "answer": "Select a district for the forecast."}
        return {"result": weather_forecast(request.district)}
    frame = historical_yields()
    rows = frame.loc[frame.district.eq(request.district) & frame.year.eq(request.year)]
    if rows.empty:
        return {"status": "needs_input", "answer": "Select a district and year with archived weather."}
    row = rows.iloc[0]
    return {"result": {"source_mode": "historical", "source": "NASA POWER", "year": request.year,
                       "rain_mm": float(row.rabi_precip_total_mm),
                       "temperature_c": float(row.rabi_temp_mean_c),
                       "humidity_pct": float(row.rabi_humidity_mean_pct)}}


def profitability(state: State) -> dict:
    assumptions = state["request"].budget
    if assumptions is None:
        return {"status": "needs_input", "answer": "Calculate a budget and send those assumptions with the question."}
    return {"result": budget(assumptions)}


def assemble(state: State) -> dict:
    if "status" in state:
        return {}
    if evidence := state.get("evidence"):
        return {"status": "ok", "answer": "\n\n".join(
            f"[{index}] {item['text']}" for index, item in enumerate(evidence, 1))}
    result = state.get("result")
    if result is None:
        return {"status": "insufficient_evidence", "answer": "I couldn’t find relevant evidence in the current research index."}
    topic = state["request"].topic
    if topic == "crop":
        answer = f"{result['district']} wheat yield for {result['year']}: {result['yield_t_ha']} t/ha. {result['note']}"
    elif topic == "market":
        offers = ", ".join(f"{item['horizon']} days ₹{item['price']:,.0f}/q" for item in result["forecasts"])
        answer = f"{result['name']} · {result['source_mode']} snapshot issued {result['as_of']}. {offers or 'No forecast available.'}"
    elif topic == "weather":
        if result["source_mode"] == "live":
            days = result["forecast"]
            rain = sum(item["rain_mm"] for item in days)
            answer = (f"Open-Meteo grid forecast near {result['district']} headquarters, "
                      f"{days[0]['date']} through {days[-1]['date']}. "
                      f"Seven-day forecast rain totals {rain:.1f} mm. Retrieved {result['fetched_at']}.")
        else:
            answer = (f"Archived NASA POWER Rabi weather for {result['year']}: {result['rain_mm']} mm rainfall, "
                      f"{result['temperature_c']} °C mean temperature and {result['humidity_pct']}% mean humidity.")
    else:
        answer = (f"Scenario profit ₹{result['profit_inr']:,.0f}. Downside profit "
                  f"₹{result['downside_profit_inr']:,.0f}. {result['risk']}.")
    return {"status": "ok", "answer": answer}


def guarded(handler):
    def run(state: State) -> dict:
        try:
            return handler(state)
        except HTTPException as error:
            return {"status": "unavailable", "answer": str(error.detail)}
    return run


builder = StateGraph(State)
nodes = {"research": research, "crop": crop, "market": market, "weather": weather, "profitability": profitability}
for route, handler in nodes.items():
    builder.add_node(route, guarded(handler))
    builder.add_edge(route, "assemble")
builder.add_node("assemble", assemble)
builder.add_conditional_edges(START, lambda state: state["request"].topic, {route: route for route in nodes})
builder.add_edge("assemble", END)
graph = builder.compile()


def chat(request: ChatInput) -> dict:
    state = graph.invoke({"request": request}, config={"recursion_limit": 6})
    result = state.get("result")
    citations = [{key: item[key] for key in ("title", "url", "page")} for item in state.get("evidence", [])]
    if result and result.get("source_url"):
        citations.append({"title": result["source"], "url": result["source_url"], "page": None})
    return {"answer": state["answer"], "status": state["status"], "topic": request.topic,
            "citations": citations,
            "source_mode": result["source_mode"] if result else ("research" if request.topic == "research" else None)}
