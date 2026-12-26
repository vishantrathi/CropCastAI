"""Streamlit workspace for CropCast's observed data and decision services."""
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from backend import services, workflow

st.set_page_config(page_title="CropCast | Agricultural analytics", page_icon="🌾", layout="wide")

st.markdown("""
<style>
.block-container {max-width: 1380px; padding-top: 2.4rem; padding-bottom: 3rem;}
[data-testid="stSidebar"] {border-right: 1px solid #dce4df;}
[data-testid="stMetric"] {border-top: 2px solid #527861; padding: .65rem .15rem;}
h1, h2, h3 {letter-spacing: -.035em;}
[data-testid="stCaptionContainer"] {color: #64716a;}
</style>
""", unsafe_allow_html=True)

GREEN = "#387453"
PAGES = ["Overview", "Mandi observations", "Yield analysis", "Weather", "Farm economics", "Research", "Model evaluation"]

with st.sidebar:
    st.title("CropCast")
    st.caption("Agricultural analytics · Haryana")
    st.divider()
    page = st.radio("Workspace", PAGES, label_visibility="collapsed")
    st.divider()
    st.caption("Wheat · Haryana pilot")

def chart_style(fig):
    fig.update_layout(template="plotly_white", paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", margin=dict(l=8, r=8, t=18, b=12),
                      font=dict(family="Arial, sans-serif", color="#26392e"),
                      hovermode="x unified")
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="#e3e9e5")
    return fig

def price_series():
    archive = services.archive_snapshot()
    return archive, archive.get("markets", [])

def price_plot(market):
    frame = pd.DataFrame(market["history"])
    frame["date"] = pd.to_datetime(frame["date"])
    fig = px.line(frame, x="date", y="price", markers=True,
                  labels={"date": "Report date", "price": "Modal price (₹/quintal)"})
    fig.update_traces(line_color=GREEN, marker_size=5)
    st.plotly_chart(chart_style(fig), width="stretch")

def market_picker(markets):
    return st.selectbox("Market and variety", range(len(markets)),
                        format_func=lambda i: f'{markets[i]["name"]} · {markets[i]["variety"]} · {markets[i]["district"]}')

archive, markets = price_series()
yields = services.historical_yields()

if page == "Overview":
    st.title("Agricultural overview")
    st.caption("Haryana wheat · Observed market and district yield data")
    columns = st.columns(4)
    columns[0].metric("Districts in yield panel", yields.district.nunique())
    columns[1].metric("Yield observations", f"{len(yields):,}")
    columns[2].metric("Market reports", f'{archive.get("records", 0):,}')
    columns[3].metric("Latest market report", archive.get("end", "Unavailable"))
    st.subheader("District yield over time")
    districts = st.multiselect("Districts", services.METADATA["valid_districts"], default=["Karnal", "Ambala"])
    selected = yields.loc[yields.district.isin(districts)]
    if not selected.empty:
        fig = px.line(selected, x="year", y="yield_kg_per_ha", color="district",
                      labels={"year": "Agricultural year", "yield_kg_per_ha": "Yield (kg/ha)", "district": "District"})
        st.plotly_chart(chart_style(fig), width="stretch")
    st.caption("ICRISAT district observations · 1981–2017")
    st.subheader("Latest reported mandi prices")
    if markets:
        latest = pd.DataFrame([{"Market": m["name"], "District": m["district"], "Variety": m["variety"],
                                "Report date": m["history"][-1]["date"], "₹/quintal": m["history"][-1]["price"]}
                               for m in markets if m["history"]])
        st.dataframe(latest.sort_values("Report date", ascending=False).head(12),
                     width="stretch", hide_index=True)
        st.caption("CEDA / AGMARKNET · Report dates identify the age of each observation.")
    else:
        st.info("No market archive is available.")

elif page == "Mandi observations":
    st.title("Mandi observations")
    st.caption("Reported wholesale modal prices · ₹ per quintal")
    if not markets:
        st.info("No market archive is available.")
    else:
        district = st.selectbox("District", ["All"] + sorted({m["district"] for m in markets}))
        filtered = [m for m in markets if district == "All" or m["district"] == district]
        selected = filtered[market_picker(filtered)]
        st.subheader(selected["name"])
        price_plot(selected)
        st.dataframe(pd.DataFrame(selected["history"]).sort_values("date", ascending=False),
                     width="stretch", hide_index=True)
        st.caption(f'CEDA / AGMARKNET · Latest report {selected["history"][-1]["date"]}')

elif page == "Yield analysis":
    st.title("Yield analysis")
    st.caption("District-level Rabi wheat · Historical model replay")
    left, right = st.columns([1, 2])
    with left:
        district = st.selectbox("District", services.METADATA["valid_districts"])
        year = st.selectbox("Agricultural start year", sorted(yields.year.unique(), reverse=True))
        estimate = services.estimate_yield(services.YieldInputs(district=district, year=int(year)))
        st.metric("Model estimate", f'{estimate["yield_t_ha"]:.2f} t/ha')
        st.metric("Observed yield", f'{estimate["observed_t_ha"]:.2f} t/ha')
    with right:
        frame = yields.loc[yields.district.eq(district)].copy()
        frame["Yield (t/ha)"] = frame.yield_kg_per_ha / 1000
        fig = px.line(frame, x="year", y="Yield (t/ha)")
        fig.add_vline(x=int(year), line_dash="dash", line_color="#8b6d42")
        fig.update_traces(line_color=GREEN)
        st.plotly_chart(chart_style(fig), width="stretch")
    st.caption("The model uses full-season weather. Estimates represent historical replays.")

elif page == "Weather":
    st.title("District weather")
    district = st.selectbox("District", services.METADATA["valid_districts"])
    try:
        weather = services.weather_forecast(district)
    except Exception as error:
        st.info(f"Weather unavailable. Refresh the Open-Meteo cache. {error}")
    else:
        frame = pd.DataFrame(weather["forecast"])
        st.caption(f'Open-Meteo · Retrieved {weather["fetched_at"]}')
        fig = go.Figure()
        for field, name in [("max_c", "Maximum"), ("min_c", "Minimum")]:
            fig.add_scatter(x=frame.date, y=frame[field], name=name, mode="lines+markers")
        fig.update_yaxes(title="Temperature (°C)")
        st.plotly_chart(chart_style(fig), width="stretch")
        st.bar_chart(frame.set_index("date")[["rain_mm"]])
        st.caption("Daily precipitation (mm)")
        st.dataframe(frame, hide_index=True, width="stretch")

elif page == "Farm economics":
    st.title("Farm economics")
    st.caption("Enter your own assumptions to calculate a crop budget.")
    with st.form("budget"):
        a, b = st.columns(2)
        area = a.number_input("Farm area (ha)", min_value=.01, value=None)
        yield_value = b.number_input("Expected yield (t/ha)", min_value=.01, value=None)
        price = a.number_input("Selling price (₹/quintal)", min_value=.01, value=None)
        cost = b.number_input("Cultivation cost (₹/ha)", min_value=0., value=None)
        logistics = a.number_input("Transport and fees (₹)", min_value=0., value=0.)
        downside = b.slider("Yield and price downside (%)", 0, 100, 15)
        submitted = st.form_submit_button("Calculate budget")
    if submitted:
        if None in (area, yield_value, price, cost):
            st.warning("Enter area, yield, price and cultivation cost.")
        else:
            result = services.budget(services.Budget(area_ha=area, yield_t_ha=yield_value,
                price_inr_q=price, cost_inr_ha=cost, logistics_inr=logistics, downside_pct=downside))
            cols = st.columns(3)
            cols[0].metric("Revenue", f'₹{result["revenue_inr"]:,.0f}')
            cols[1].metric("Profit", f'₹{result["profit_inr"]:,.0f}')
            cols[2].metric("Downside profit", f'₹{result["downside_profit_inr"]:,.0f}')
            st.caption(result["risk"])

elif page == "Research":
    st.title("Agricultural research")
    st.caption("Search the local collection of cited agricultural sources.")
    question = st.text_input("Research question", placeholder="What does a Soil Health Card measure?")
    if st.button("Search") and question:
        result = workflow.chat(workflow.ChatInput(question=question))
        st.write(result["answer"])
        for citation in result["citations"]:
            st.link_button(citation["title"], citation["url"])

elif page == "Model evaluation":
    st.title("Model evaluation")
    performance = services.performance()
    meta = performance["yield"]
    st.caption("Yield model · Held-out years 2013–2017")
    cols = st.columns(3)
    metrics = meta["test_metrics_2013_2017"]
    cols[0].metric("MAE (kg/ha)", f'{metrics["test_mae"]:.2f}')
    cols[1].metric("RMSE (kg/ha)", f'{metrics["test_rmse"]:.2f}')
    cols[2].metric("R²", f'{metrics["test_r2"]:.3f}')
    st.dataframe(pd.DataFrame(performance["yield_comparison"]), hide_index=True, width="stretch")
    if performance.get("real_experiment"):
        st.subheader("Market price experiments")
        st.caption("Exploratory historical holdout · CEDA / AGMARKNET")
        st.dataframe(pd.DataFrame(performance["real_experiment"]["results"]), hide_index=True, width="stretch")
