"""Structural trends: demography, technology, climate / nat cat, insurance investment."""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from mf.data import store
from mf.ui.components import footnotes

S = Path(store.ROOT) / "static"
st.title("Structural trends and reinsurance")
st.caption("Long-run forces that drive insurance demand, claims and investment returns. Focus on Europe, "
           "with the US, Switzerland and global data for comparison.")

NAMES = {"EUU": "European Union", "USA": "United States", "CHE": "Switzerland", "DEU": "Germany", "ITA": "Italy",
         "JPN": "Japan", "CHN": "China", "IND": "India", "WLD": "World", "EU27_2020": "EU27", "EA20": "Euro area"}


def wide_chart(sid, title, ytitle="", start=1990, end=2100, vline=None, rename=NAMES):
    df = store.load_frame(sid)
    if df is None:
        st.info(f"No data for {sid}. Run the data download.")
        return False
    df = df[(df.index.year >= start) & (df.index.year <= end)].rename(columns=rename)
    fig = go.Figure()
    for c in df.columns:
        d = df[c].dropna()
        fig.add_trace(go.Scatter(x=d.index.year, y=d, name=str(c)))
    if vline:
        fig.add_vline(x=vline, line_dash="dot", annotation_text="projection →")
    fig.update_layout(title=title, yaxis_title=ytitle, height=380, hovermode="x unified")
    st.plotly_chart(fig, use_container_width=True)
    return True


t_demo, t_tech, t_cat, t_inv = st.tabs(["Society and demography", "Technology and AI", "Climate and natural catastrophes",
                                        "Insurance investment and yields"])

with t_demo:
    st.markdown("""
**Why it matters.** Ageing raises demand for life, health and longevity protection, lowers potential growth
and the neutral interest rate (r*), and puts pressure on public finances (pensions, health). Fewer workers
per retiree is a key driver of the long-run macro outlook.""")
    c1, c2 = st.columns(2)
    with c1:
        wide_chart("wb_oldep_proj", "Old-age dependency ratio (65+ per 100 aged 15-64)", "%", 1960, 2060, 2025)
    with c2:
        wide_chart("wb_pop65_proj", "Population aged 65 and over (% of total)", "%", 1960, 2060, 2025)
    c1, c2 = st.columns(2)
    with c1:
        wide_chart("wb_life_exp", "Life expectancy at birth (years)", "years", 1960)
    with c2:
        wide_chart("wb_fertility", "Fertility rate (births per woman)", "", 1960)
    df = store.load_frame("wb_pop_proj")
    if df is not None:
        d = df.rename(columns=NAMES)
        base = d[d.index.year == 2025]
        if not base.empty:
            idx = (d / base.iloc[0] * 100)
            idx = idx[(idx.index.year >= 1990) & (idx.index.year <= 2060)]
            fig = go.Figure([go.Scatter(x=idx.index.year, y=idx[c], name=c) for c in idx.columns if c != "World"])
            fig.add_vline(x=2025, line_dash="dot")
            fig.update_layout(title="Total population, index 2025 = 100", height=380, hovermode="x unified")
            st.plotly_chart(fig, use_container_width=True)
    c1, c2 = st.columns(2)
    with c1:
        wide_chart("es_oldep", "Old-age dependency ratio, Eurostat (%)", "%", 2000)
    with c2:
        wide_chart("es_medage", "Median age of the population, Eurostat (years)", "years", 2000)
    footnotes(["wb_oldep_proj", "wb_pop65_proj", "wb_pop_proj", "wb_life_exp", "wb_fertility", "es_oldep", "es_medage"],
              ["World Bank projections (source 40) use the UN World Population Prospects medium variant."])

with t_tech:
    st.markdown("""
**Why it matters.** AI and digitalisation can raise productivity growth (and r*), change the risk landscape
(cyber, liability, business interruption) and change how insurers underwrite and price risk.
The equity market and the sell-side narratives (see *Macro scenarios*) depend on the AI investment boom.""")
    c1, c2 = st.columns(2)
    with c1:
        wide_chart("es_ai", "Enterprises using AI (10+ employees), % of enterprises", "%", 2018)
    with c2:
        wide_chart("es_gerd", "R&D expenditure, Eurostat (% of GDP)", "%", 2000)
    c1, c2 = st.columns(2)
    with c1:
        wide_chart("wb_rd", "R&D expenditure, World Bank (% of GDP)", "%", 2000)
    with c2:
        wide_chart("wb_internet", "Individuals using the Internet (% of population)", "%", 1995)
    footnotes(["es_ai", "es_gerd", "wb_rd", "wb_internet"])

with t_cat:
    st.markdown(r"""
**Why it matters.** Natural catastrophe losses are the core risk of a property reinsurer. Insured losses
grow because of **exposure growth** (more assets in risk-prone areas, inflation of rebuilding costs) and
**climate change** (more frequent and severe secondary perils: floods, wildfires, severe convective storms).
The **protection gap** is the uninsured part of economic losses.""")
    sig = pd.read_csv(S / "swissre_sigma.csv")
    st.markdown("**Swiss Re Institute sigma: key figures**")
    st.dataframe(sig[["metric", "period", "value", "unit"]], hide_index=True, use_container_width=True)
    st.markdown(r"""
**Trend projection (sensitivity).** If insured losses grow at a constant real rate $g$, the trend loss in year
$t$ is $L_t = L_{2026}(1+g)^{t-2026}$. Swiss Re gives $L_{2026}\approx$ USD 148bn and $g$ = 5-7%.
A peak year (modelled 1-in-many-years event set) can be about 2× the trend.""")
    c1, c2, c3 = st.columns(3)
    g = c1.slider("Real growth of insured losses g (% per year)", 0.0, 12.0, 6.0, 0.5)
    base = c2.number_input("Trend loss 2026 (USD bn)", 50.0, 400.0, 148.0, 1.0)
    peak = c3.slider("Peak-year multiple of trend", 1.0, 4.0, 320 / 148, 0.1)
    yrs = np.arange(2026, 2041)
    trend = base * (1 + g / 100) ** (yrs - 2026)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=yrs, y=trend, name="trend insured loss", line=dict(width=3)))
    fig.add_trace(go.Scatter(x=yrs, y=trend * peak, name="peak-year loss", line=dict(dash="dash")))
    for _, r in sig[sig["metric"].str.startswith("Global insured")].iterrows():
        if str(r["period"]).isdigit():
            fig.add_trace(go.Scatter(x=[int(r["period"])], y=[r["value"]], mode="markers", marker=dict(size=10),
                                     name=f"actual {r['period']}"))
    fig.update_layout(title="Global insured nat cat losses: trend projection (USD bn, constant prices)", height=400)
    st.plotly_chart(fig, use_container_width=True)
    st.caption(f"Doubling time of the trend at g = {g:.1f}%: {np.log(2) / np.log(1 + g / 100):.1f} years." if g > 0 else "")
    df = store.load_frame("es_climate_loss")
    if df is not None:
        st.markdown("**EU: economic losses from weather- and climate-related extremes (Eurostat)**")
        cols = st.multiselect("Series", list(df.columns), list(df.columns)[:4])
        d = df[cols]
        fig = go.Figure([go.Bar(x=d.index.year, y=d[c], name=c) for c in cols])
        fig.update_layout(height=380, barmode="group")
        st.plotly_chart(fig, use_container_width=True)
    footnotes(["es_climate_loss"],
              [f"Swiss Re Institute, sigma natural catastrophes, press release of 19 March 2026: [link]({sig['source_url'].iloc[0]}). "
               "Figures in USD bn at the prices of the publication year.",
               "The trend projection is an illustration, not a Swiss Re forecast beyond 2026."])

with t_inv:
    st.markdown(r"""
**Why it matters.** A reinsurer invests the premiums (the "float") mainly in high-quality bonds until claims
are paid. Higher yields raise investment income, but only slowly: the **book yield** of the portfolio moves
towards the **new-money yield** as old bonds mature. A simple model with average duration $D$ (years) and
roll-over share $1/D$ per year:

$$b_t = \left(1-\tfrac1D\right) b_{t-1} + \tfrac1D\, y^{new}_t .$$""")
    ids = []
    curves = {}
    for sid, lab in [("us_y10", "US 10y Treasury"), ("ea_y10", "Euro area AAA 10y"), ("de_y10", "Germany 10y"),
                     ("it_y10", "Italy 10y")]:
        s = store.load(sid)
        if s is not None:
            curves[lab] = store.to_freq(s, "M", "mean")
            ids.append(sid)
    chf = store.load("ch_curve", "10J")
    if chf is not None:
        curves["Switzerland 10y"] = store.to_freq(chf, "M", "mean")
        ids.append("ch_curve")
    if curves:
        df = pd.DataFrame(curves)
        df = df[df.index.year >= 2000]
        fig = go.Figure([go.Scatter(x=df.index.to_timestamp(), y=df[c], name=c) for c in df.columns])
        fig.update_layout(title="10-year government bond yields (%)", height=380, hovermode="x unified")
        st.plotly_chart(fig, use_container_width=True)
    c1, c2, c3 = st.columns(3)
    D = c1.slider("Average duration D (years)", 2.0, 15.0, 6.0, 0.5)
    b0 = c2.slider("Current book yield (%)", 0.0, 6.0, 2.5, 0.1)
    ynew = c3.slider("New-money yield (%)", 0.0, 8.0, 3.8, 0.1)
    yrs = np.arange(0, 16)
    b = [b0]
    for _ in yrs[1:]:
        b.append((1 - 1 / D) * b[-1] + ynew / D)
    fig = go.Figure([go.Scatter(x=2026 + yrs, y=b, name="book yield"),
                     go.Scatter(x=2026 + yrs, y=[ynew] * len(yrs), name="new-money yield", line=dict(dash="dash"))])
    fig.update_layout(title="Book yield convergence", yaxis_title="%", height=340)
    st.plotly_chart(fig, use_container_width=True)
    half = np.log(0.5) / np.log(1 - 1 / D)
    st.caption(f"Half of the gap closes after {half:.1f} years.")
    df = store.load_frame("ea_insurers")
    if df is not None:
        st.markdown("**Euro area insurance corporations: financial assets by instrument (EUR bn)**")
        d = df[df.index.year >= 2016] / 1000
        fig = px.area(d, x=d.index, y=d.columns, height=380)
        st.plotly_chart(fig, use_container_width=True)
        ids.append("ea_insurers")
    footnotes(ids, ["The book-yield model is a simplification (constant duration, no credit losses, no new premiums)."])
