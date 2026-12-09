"""Macro scenarios dashboard: ECB staff projections and scenarios, ECB SPF, IMF/OECD, sell-side."""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import yaml

from mf.data import store
from mf.ui.components import footnotes

S = Path(store.ROOT) / "static"
st.title("Macro scenarios: baseline and alternatives")
st.caption("Official projections and scenarios, the ECB Survey of Professional Forecasters, "
           "international institutions and the sell-side year-ahead outlooks.")

tab_ecb, tab_spf, tab_int, tab_sell, tab_model = st.tabs(
    ["ECB staff projections and scenarios", "ECB Survey of Professional Forecasters",
     "IMF and OECD", "Sell-side 2027 outlook", "Models vs official"])

# ---------------------------------------------------------------------------
with tab_ecb:
    meta = yaml.safe_load((S / "ecb_projections_meta.yaml").read_text())
    proj = pd.read_csv(S / "ecb_projections.csv")
    vint = st.selectbox("Vintage", sorted(proj["vintage"].unique(), reverse=True))
    p = proj[proj["vintage"] == vint]
    st.markdown(f"**{meta['title']}** (published {meta['published']}).")
    st.markdown("""
The baseline is the most likely path. The **alternative scenarios** show how the outlook changes when key
assumptions change (for example energy prices, trade policy, financial conditions). Read them as
"what if" paths, not probabilities.""")
    # history: annual averages of actual data
    hist = {}
    g = store.load("ea_gdp")
    if g is not None:
        ga = store.to_freq(g, "A", "mean")
        hist["Real GDP"] = (ga / ga.shift(1) - 1) * 100
    hi = store.load("ea_hicp_yoy")
    if hi is not None:
        hist["HICP"] = store.to_freq(hi, "A", "mean")
    colors = {"baseline": "#1f3b57", "mild": "#2a9d8f", "adverse": "#e9a23b", "severe": "#d1495b"}
    cols = st.columns(2)
    for col, var in zip(cols, ["Real GDP", "HICP"]):
        fig = go.Figure()
        if var in hist:
            h = hist[var]
            h = h[(h.index.year >= 2015) & (h.index.year <= 2025)]
            fig.add_trace(go.Scatter(x=h.index.year, y=h, name="actual", line=dict(color="grey", width=2)))
        for sc in ["baseline", "mild", "adverse", "severe"]:
            d = p[(p["scenario"] == sc) & (p["variable"] == var)].sort_values("year")
            if not d.empty:
                fig.add_trace(go.Scatter(x=d["year"], y=d["value"], name=sc, mode="lines+markers",
                                         line=dict(color=colors[sc], dash="solid" if sc == "baseline" else "dash")))
        fig.update_layout(title=f"Euro area {var}, annual % change", height=380, hovermode="x unified")
        col.plotly_chart(fig, use_container_width=True)
    wide = p[p["scenario"] != "assumption"].pivot_table(index=["variable", "scenario"], columns="year", values="value")
    st.markdown("**Projection table**")
    st.dataframe(wide, use_container_width=True)
    st.markdown("**Technical assumptions (baseline)**")
    st.dataframe(p[p["scenario"] == "assumption"].pivot_table(index="variable", columns="year", values="value"),
                 use_container_width=True)
    footnotes(["ea_gdp", "ea_hicp_yoy"],
              [f"Projections: {meta['title']}, [ECB website]({meta['url']}). {meta['cutoff']}."] + meta["notes"])

# ---------------------------------------------------------------------------
with tab_spf:
    st.markdown("""
The **ECB Survey of Professional Forecasters (SPF)** asks about 50-60 private-sector forecasters
(banks, research institutes) each quarter for their euro-area forecasts. It is the official ECB
source of private-sector expectations. The chart shows how the mean forecast for each target
year changed across survey rounds.""")
    topics = {"hicp": "HICP inflation", "core": "Core inflation", "rgdp": "Real GDP growth", "unem": "Unemployment rate"}
    ids = []
    latest = {}
    cols = st.columns(2)
    for i, (tk, lab) in enumerate(topics.items()):
        fig = go.Figure()
        for hz in ["2026", "2027", "2028", "lt"]:
            sid = f"spf_{tk}_{hz}"
            s = store.load(sid)
            if s is None:
                continue
            ids.append(sid)
            name = "longer term" if hz == "lt" else hz
            fig.add_trace(go.Scatter(x=s.index, y=s, name=name, mode="lines+markers"))
            latest[(lab, name)] = s.iloc[-1]
        fig.update_layout(title=f"SPF: {lab} (mean point forecast by survey round)", height=330)
        cols[i % 2].plotly_chart(fig, use_container_width=True)
    if latest:
        t = pd.Series(latest).unstack()
        st.markdown("**Latest survey round**")
        st.dataframe(t.round(2), use_container_width=True)
    footnotes(ids, ["The x-axis is the survey round (quarter), not the target period."])

# ---------------------------------------------------------------------------
with tab_int:
    st.markdown("Annual projections of the **IMF World Economic Outlook** and the **OECD Economic Outlook**.")
    ids = []
    years = st.multiselect("Years", list(range(2024, 2031)), [2025, 2026, 2027])
    for sid, lab in [("imf_gdp", "IMF: real GDP growth (%)"), ("imf_infl", "IMF: inflation (%)"),
                     ("imf_unemp", "IMF: unemployment rate (%)"), ("imf_debt", "IMF: government debt (% of GDP)"),
                     ("oecd_eo_gdp", "OECD: real GDP growth (%)"), ("oecd_eo_cpi", "OECD: CPI inflation (%)")]:
        df = store.load_frame(sid)
        if df is None:
            continue
        ids.append(sid)
        d = df[df.index.year.isin(years)].T
        d.columns = d.columns.year
        st.markdown(f"**{lab}**")
        st.dataframe(d.round(1), use_container_width=True)
    footnotes(ids, ["IMF values after the latest actual year are WEO projections. EA17 in the OECD data = euro area."])

# ---------------------------------------------------------------------------
with tab_sell:
    sm = yaml.safe_load((S / "sellside_2027_meta.yaml").read_text())
    ss = pd.read_csv(S / "sellside_2027.csv")
    st.markdown(f"**{sm['title']}**")
    st.dataframe(ss.rename(columns={
        "us_outlook": "US outlook", "row_prospects": "RoW prospects", "core_pce_end26": "Core PCE 2027Q4",
        "monetary_cycle": "Monetary cycle", "ai_boom": "The AI boom", "fed_end27": "Fed end-27",
        "ecb_end27": "ECB end-27", "boe_end27": "BoE end-27", "boj_end27": "BoJ end-27",
        "sp500_end27": "S&P 500", "ust10_end27": "UST 10y", "eurusd_end27": "EUR/USD"}),
        hide_index=True, use_container_width=True)
    cur = sm["current"]
    st.markdown("**End-2027 policy rate calls vs current rate**")
    rates = ss.melt(id_vars="institution", value_vars=["fed_end27", "ecb_end27", "boe_end27", "boj_end27"],
                    var_name="bank", value_name="rate")
    rates["rate"] = pd.to_numeric(rates["rate"], errors="coerce")
    rates["bank"] = rates["bank"].str.replace("_end27", "").str.upper().str.replace("BOE", "BoE").str.replace("BOJ", "BoJ")
    fig = px.strip(rates.dropna(), x="bank", y="rate", hover_name="institution", stripmode="overlay")
    for b, k in [("FED", "fed"), ("ECB", "ecb"), ("BoE", "boe"), ("BoJ", "boj")]:
        fig.add_trace(go.Scatter(x=[b], y=[cur[k]], mode="markers", marker=dict(symbol="line-ew-open", size=40, color="black"),
                                 name=f"current {b}", showlegend=False))
    med = rates.dropna().groupby("bank")["rate"].median()
    fig.add_trace(go.Scatter(x=med.index, y=med, mode="markers", marker=dict(symbol="diamond", size=12, color="#d1495b"), name="median"))
    fig.update_layout(height=420, yaxis_title="%", title="Dots = institutions, diamond = median, bar = current rate")
    st.plotly_chart(fig, use_container_width=True)
    c1, c2, c3 = st.columns(3)
    for col, (c, lab, now) in zip([c1, c2, c3], [("sp500_end27", "S&P 500 end-27", cur["sp500"]),
                                                 ("ust10_end27", "UST 10y end-27 (%)", cur["ust10"]),
                                                 ("eurusd_end27", "EUR/USD end-27", cur["eurusd"])]):
        v = pd.to_numeric(ss[c], errors="coerce").dropna()
        col.metric(lab, f"{v.median():,.2f}", f"{v.median() - now:+,.2f} vs current {now:,}")
        col.caption(f"range {v.min():,.2f} - {v.max():,.2f}, n = {len(v)}")
    st.markdown("**Narratives (count of institutions)**")
    c1, c2, c3 = st.columns(3)
    for col, c, lab in [(c1, "us_outlook", "US outlook"), (c2, "monetary_cycle", "Monetary cycle"), (c3, "ai_boom", "The AI boom")]:
        vc = ss[c].fillna("n.a.").str.replace('"', "").value_counts()
        col.plotly_chart(px.bar(x=vc.values, y=vc.index, orientation="h", title=lab, height=280,
                                labels={"x": "count", "y": ""}), use_container_width=True)
    footnotes([], [f"Source: {sm['source']}"] + sm["notes"])

# ---------------------------------------------------------------------------
with tab_model:
    st.markdown(r"""
Compare simple model forecasts with the official numbers for the euro area. The models are
estimated on quarterly data; the calendar-year value is the average of the four quarterly y/y rates
(an approximation of annual growth). Models: AR(2) and a 3-variable BVAR (growth, inflation, 3m Euribor).""")
    from mf.models import get_model
    from mf.topics import build_series

    @st.cache_data(show_spinner="Estimating ...")
    def model_years():
        out = {}
        specs = {"Real GDP": {"id": "ea_gdp", "transform": "yoy"}, "HICP": {"id": "ea_hicp_yoy"}}
        series = {k: build_series(v, "Q") for k, v in specs.items()}
        rate = build_series({"id": "ea_euribor3m"}, "Q")
        for var, y in series.items():
            if y is None:
                continue
            y = y[y.index.year >= 1999]
            other = [k for k in series if k != var]
            X = pd.concat([series[other[0]], rate], axis=1).reindex(y.index)
            X.columns = ["other", "rate"]
            for mk, kw in [("ar", {"p": 2}), ("bvar", {"p": 4, "n_sims": 200})]:
                r = get_model(mk).fit_forecast(y, X, 12, **kw)
                full = pd.concat([y, r.mean])
                full = full[~full.index.duplicated(keep="last")]
                ann = full.groupby(full.index.year).mean()
                out[(var, get_model(mk).name)] = ann
        return out

    try:
        res = model_years()
    except Exception as e:  # noqa: BLE001
        res = {}
        st.warning(f"Models could not run: {e}")
    proj = pd.read_csv(S / "ecb_projections.csv")
    base = proj[(proj["scenario"] == "baseline") & (proj["vintage"] == proj["vintage"].max())]
    rows = {}
    for var in ["Real GDP", "HICP"]:
        for y in [2026, 2027, 2028]:
            r = {}
            b = base[(base["variable"] == var) & (base["year"] == y)]["value"]
            r["ECB staff baseline"] = b.iloc[0] if len(b) else np.nan
            spf = store.load(f"spf_{'rgdp' if var == 'Real GDP' else 'hicp'}_{y}")
            r["SPF (latest round)"] = spf.iloc[-1] if spf is not None else np.nan
            for (v2, mname), ann in res.items():
                if v2 == var:
                    r[mname] = ann.get(y, np.nan)
            rows[(var, y)] = r
    st.dataframe(pd.DataFrame(rows).T.round(2), use_container_width=True)
    st.caption("A value for the current year mixes actual quarters and forecasts.")
    footnotes(["ea_gdp", "ea_hicp_yoy", "ea_euribor3m", "spf_rgdp_2027", "spf_hicp_2027"],
              ["ECB staff projections: see the first tab."])
