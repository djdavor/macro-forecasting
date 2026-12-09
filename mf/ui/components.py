"""Shared Streamlit components: footnotes, charts, model tabs, topic pages."""
from __future__ import annotations

import traceback

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from mf.data import store
from mf.models import BAND_LEVELS, REGISTRY, get_model
from mf.topics import build_variable, covid_interpolate, topic

COLORS = {"hist": "#1f3b57", "fit": "#8a9bb0", "fc": "#d1495b", "band": "209,73,91",
          "overlay": "#2a9d8f", "point": "#e9a23b"}
TRANSFORMS = {"ann_growth": "q/q growth, annualised (%)", "yoy": "y/y growth (%)",
              "level": "level", "diff": "first difference"}


def _x(idx) -> list:
    if isinstance(idx, pd.PeriodIndex):
        return idx.to_timestamp().tolist()
    return list(idx)


# ---------------------------------------------------------------------------
# Footnotes
# ---------------------------------------------------------------------------
def footnotes(ids: list[str], extra: list[str] | None = None) -> None:
    """Numbered source notes for the catalog ids used on a tab."""
    cat = store.catalog()
    m = store.meta().get("series", {})
    lines = []
    seen = set()
    for sid in ids:
        if sid not in cat or sid in seen:
            continue
        seen.add(sid)
        d = cat[sid]
        last = m.get(sid, {}).get("last")
        fetched = (m.get(sid, {}).get("fetched") or "")[:10]
        lines.append(f"{d['label']} ({d['unit']}). Source: {d['provider']}, "
                     f"[{d['key']}]({d['url']}). Last observation {last}; downloaded {fetched}.")
    for e in extra or []:
        lines.append(e)
    if lines:
        st.markdown("---")
        st.caption("**Sources and notes**")
        st.caption("\n".join(f"{i}. {t}" for i, t in enumerate(lines, 1)))


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------
def forecast_figure(y: pd.Series, res, title: str, start_year: int,
                    overlay: tuple[str, pd.Series] | None = None,
                    points: pd.DataFrame | None = None) -> go.Figure:
    fig = go.Figure()
    yh = y[y.index.year >= start_year]
    fig.add_trace(go.Scatter(x=_x(yh.index), y=yh, name="actual", line=dict(color=COLORS["hist"], width=2)))
    if res.fitted is not None:
        f = res.fitted.dropna()
        f = f[f.index.year >= start_year]
        fig.add_trace(go.Scatter(x=_x(f.index), y=f, name="fitted / in-sample",
                                 line=dict(color=COLORS["fit"], dash="dot", width=1)))
    fx = _x(res.mean.index)
    anchor_x = _x(y.index[-1:]) if res.mean.index[0] > y.index[-1] else []
    anchor_y = [y.iloc[-1]] if anchor_x else []
    if res.bands is not None:
        for lo, hi, a in [(BAND_LEVELS[0], BAND_LEVELS[3], 0.15), (BAND_LEVELS[1], BAND_LEVELS[2], 0.3)]:
            fig.add_trace(go.Scatter(x=anchor_x + fx + fx[::-1] + anchor_x,
                                     y=anchor_y + list(res.bands[hi]) + list(res.bands[lo])[::-1] + anchor_y,
                                     fill="toself", fillcolor=f"rgba({COLORS['band']},{a})", mode="lines",
                                     line=dict(width=0), hoverinfo="skip",
                                     name=f"{int(round((hi - lo) * 100))}% band"))
    fig.add_trace(go.Scatter(x=anchor_x + fx, y=anchor_y + list(res.mean), name="forecast",
                             line=dict(color=COLORS["fc"], width=2.5), mode="lines+markers"))
    if overlay is not None:
        lab, o = overlay
        o = o[o.index.year >= start_year]
        fig.add_trace(go.Scatter(x=_x(o.index), y=o, name=lab, line=dict(color=COLORS["overlay"], dash="dash")))
    if points is not None and not points.empty:
        fig.add_trace(go.Scatter(x=points["x"], y=points["y"], mode="markers", text=points["label"],
                                 name="sell-side end-2027", marker=dict(color=COLORS["point"], size=8, symbol="diamond"),
                                 hovertemplate="%{text}: %{y}<extra></extra>"))
    fig.update_layout(title=title, height=440, hovermode="x unified", margin=dict(t=50, b=10),
                      legend=dict(orientation="h", y=-0.15))
    return fig


def data_figure(df: pd.DataFrame, title: str, start_year: int) -> go.Figure:
    fig = go.Figure()
    df = df[df.index.year >= start_year]
    for c in df.columns:
        fig.add_trace(go.Scatter(x=_x(df.index), y=df[c], name=str(c)))
    fig.update_layout(title=title, height=380, hovermode="x unified", margin=dict(t=50, b=10))
    return fig


# ---------------------------------------------------------------------------
# Model parameters
# ---------------------------------------------------------------------------
def param_widgets(model, prefix: str) -> dict:
    """Render the sensitivity controls of a model; return the values."""
    vals = {}
    ps = model.params()
    if not ps:
        return vals
    cols = st.columns(min(3, len(ps)))
    for i, p in enumerate(ps):
        k = f"{prefix}:{p.name}"
        with cols[i % len(cols)]:
            if p.kind == "int":
                vals[p.name] = st.slider(p.label, int(p.min), int(p.max), int(p.default), int(p.step or 1), key=k, help=p.help)
            elif p.kind == "float":
                vals[p.name] = st.slider(p.label, float(p.min), float(p.max), float(p.default), float(p.step or 0.1), key=k, help=p.help)
            elif p.kind == "bool":
                vals[p.name] = st.checkbox(p.label, p.default, key=k, help=p.help)
            else:
                vals[p.name] = st.selectbox(p.label, p.options, index=p.options.index(p.default), key=k, help=p.help)
    return vals


def current_params(model, prefix: str) -> dict:
    """Parameter values from the session (set in the model tabs) or the defaults."""
    return {p.name: st.session_state.get(f"{prefix}:{p.name}", p.default) for p in model.params()}


# ---------------------------------------------------------------------------
# Cached model run
# ---------------------------------------------------------------------------
def _inputs(topic_name, var_key, transform, sample_start, use_exog, covid=False):
    y, X, ctx, ids = build_variable(topic_name, var_key, transform)
    if y is None:
        return None, None, ctx, ids
    if covid:
        freq = topic(topic_name)["freq"]
        y = covid_interpolate(y, freq)
        if X is not None:
            X = X.apply(lambda c: covid_interpolate(c, freq))
    y = y[y.index.year >= sample_start]
    if X is not None:
        X = X.loc[X.index.year >= sample_start]
        X = X[[c for c in X.columns if c in use_exog]] if use_exog is not None else X
        if X.empty:
            X = None
    if "curve" in ctx:
        ctx["curve"] = ctx["curve"][ctx["curve"].index.year >= sample_start]
    return y, X, ctx, ids


@st.cache_data(show_spinner="Estimating the model ...", max_entries=200)
def run_model(topic_name, var_key, transform, model_key, params_items, h, sample_start, use_exog, covid=False):
    y, X, ctx, _ = _inputs(topic_name, var_key, transform, sample_start, use_exog, covid)
    m = get_model(model_key)
    return m.fit_forecast(y, X if m.uses_exog else X, h, ctx=ctx, **dict(params_items))


@st.cache_data(show_spinner="Running the pseudo out-of-sample back-test ...", max_entries=50)
def run_backtest(topic_name, var_key, transform, model_key, params_items, h, sample_start, use_exog, n_origins, covid=False):
    from mf.evaluation import backtest

    y, X, ctx, _ = _inputs(topic_name, var_key, transform, sample_start, use_exog, covid)
    return backtest(model_key, y, X, h, n_origins=n_origins, params=dict(params_items), ctx=ctx)


# ---------------------------------------------------------------------------
# Sell-side points for policy rates
# ---------------------------------------------------------------------------
def sellside_points(bank: str) -> pd.DataFrame:
    from pathlib import Path

    p = Path(store.ROOT) / "static" / "sellside_2027.csv"
    df = pd.read_csv(p)
    col = {"Fed": "fed_end27", "ECB": "ecb_end27", "BoE": "boe_end27", "BoJ": "boj_end27"}[bank]
    d = df[["institution", col]].dropna()
    d[col] = pd.to_numeric(d[col], errors="coerce")
    d = d.dropna()
    x = pd.Timestamp("2027-10-01")
    out = pd.DataFrame({"x": [x] * len(d), "y": d[col], "label": d["institution"]})
    med = pd.DataFrame({"x": [x], "y": [d[col].median()], "label": ["median"]})
    return pd.concat([out, med])


# ---------------------------------------------------------------------------
# Topic page
# ---------------------------------------------------------------------------
def render_topic(topic_name: str) -> None:
    t = topic(topic_name)
    st.title(t["title"])
    st.caption(t.get("intro", ""))
    if not store.meta():
        st.error("No data snapshot found. Run `python scripts/fetch_data.py` first.")
        return
    labels = {v["key"]: v["label"] for v in t["variables"]}
    with st.sidebar:
        st.header("Settings")
        var_key = st.selectbox("Variable", list(labels), format_func=labels.get, key=f"{topic_name}:var")
        v = next(v for v in t["variables"] if v["key"] == var_key)
        transform = None
        if v["y"].get("transform") in ("ann_growth", "yoy"):
            transform = st.radio("Transform", ["ann_growth", "yoy"], format_func=TRANSFORMS.get,
                                 index=["ann_growth", "yoy"].index(v["y"]["transform"]), key=f"{topic_name}:tr")
        h = st.slider("Forecast horizon (periods)", 1, 3 * t["horizon"], t["horizon"], key=f"{topic_name}:h")
        y_full, X_full, ctx_full, ids = build_variable(topic_name, var_key, transform)
        if y_full is None:
            st.error("The data for this variable is missing. Run the data download.")
            return
        y0 = int(y_full.index.year.min())
        y1 = int(y_full.index.year.max())
        default_start = max(y0, 1985 if t["freq"] != "A" else 1995)
        sample_start = st.slider("Estimation sample starts in", y0, y1 - 5, min(default_start, y1 - 5), key=f"{topic_name}:ss",
                                 help="Exclude old data (structural breaks, other policy regimes).")
        show_from = st.slider("Chart starts in", y0, y1, max(y0, y1 - 15), key=f"{topic_name}:show")
        covid = False
        if t["freq"] in ("Q", "M"):
            covid = st.checkbox("Interpolate the 2020 pandemic quarters", t.get("covid_default", False),
                                key=f"{topic_name}:covid",
                                help="Replace 2020Q1-2020Q4 by a straight line before estimation. "
                                     "The extreme pandemic swings otherwise dominate variances and coefficients.")
        exog_all = list(X_full.columns) if X_full is not None else []
        use_exog = st.multiselect("Other variables (for VAR, BVAR and ML)", exog_all, exog_all, key=f"{topic_name}:{var_key}:ex")
        st.caption("Structural models use fixed inputs (slack, gap, inflation, FCI).")
    extra_notes = list(v.get("notes", []))
    model_keys = [k for k in v["models"] if k in REGISTRY]
    tabs = st.tabs(["Data"] + [REGISTRY[k].name for k in model_keys] + ["Compare models"])
    use_exog_t = tuple(use_exog)

    with tabs[0]:
        _data_tab(y_full, X_full, ctx_full, v, show_from, ids, extra_notes)

    for tab, mk in zip(tabs[1:-1], model_keys):
        with tab:
            m = get_model(mk)
            prefix = f"{topic_name}:{var_key}:{mk}"
            with st.expander("Model description", expanded=True):
                st.markdown(m.description)
            st.markdown("**Sensitivity controls**")
            params = param_widgets(m, prefix)
            ex = use_exog_t if mk in ("var", "bvar", "enet", "rf", "gbm", "qrf") else None
            try:
                res = run_model(topic_name, var_key, transform, mk, tuple(sorted(params.items())), h, sample_start, ex, covid)
            except Exception as e:  # noqa: BLE001
                st.error(f"The model failed: {e}")
                with st.expander("Details"):
                    st.code(traceback.format_exc())
                continue
            pts = sellside_points(v["sellside"]) if v.get("sellside") else None
            y_plot = y_full
            st.plotly_chart(forecast_figure(y_plot, res, f"{v['label']}: {m.name}", show_from,
                                            ctx_full.get("overlay"), pts), use_container_width=True)
            for n in res.notes:
                st.caption(n)
            fc = pd.concat([res.mean.rename("forecast"), res.bands], axis=1) if res.bands is not None else res.mean.to_frame("forecast")
            fc.columns = [c if isinstance(c, str) else f"q{int(round(c * 100))}" for c in fc.columns]
            fc.index = fc.index.astype(str)
            c1, c2 = st.columns([1, 1])
            with c1:
                st.markdown("**Forecast**")
                st.dataframe(fc.round(2), use_container_width=True)
            with c2:
                for name, tab_df in res.tables.items():
                    st.markdown(f"**{name}**")
                    d = tab_df.copy()
                    d.index = d.index.astype(str)
                    st.dataframe(d.round(3), use_container_width=True)
            for name, fig in res.figures.items():
                st.plotly_chart(fig, use_container_width=True, key=f"{prefix}:{name}")
            refs = [f"Reference: {r}" for r in m.references]
            cv = ["The 2020 pandemic quarters are replaced by a linear interpolation before estimation."] if covid else []
            footnotes(ids, extra_notes + refs + cv + _sample_note(sample_start, t["freq"]))

    with tabs[-1]:
        _compare_tab(topic_name, var_key, transform, model_keys, h, sample_start, use_exog_t, y_full, show_from, ids, extra_notes, covid)


def _sample_note(start: int, freq: str) -> list[str]:
    return [f"Estimation sample starts in {start}. Frequency: {dict(Q='quarterly', M='monthly', A='annual')[freq]}; "
            "higher-frequency data are averaged over the period. Data are the latest vintage (not real-time)."]


def _data_tab(y, X, ctx, v, show_from, ids, notes):
    st.plotly_chart(data_figure(y.to_frame(v["label"]), v["label"], show_from), use_container_width=True)
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Summary statistics (full sample)**")
        stats = pd.DataFrame({"value": [y.index[0], y.index[-1], len(y), y.mean(), y.std(), y.min(), y.max(),
                                        y.autocorr(1), y.iloc[-1]]},
                             index=["first", "last", "observations", "mean", "s.d.", "min", "max",
                                    "autocorrelation(1)", "latest value"])
        stats["value"] = [str(v) if not isinstance(v, float) else f"{v:.2f}" for v in stats["value"]]
        st.dataframe(stats, use_container_width=True)
    with c2:
        from statsmodels.tsa.stattools import adfuller

        st.markdown("**Unit-root test (ADF, constant, AIC lags)**")
        try:
            a = adfuller(y.dropna(), autolag="AIC")
            st.write(f"ADF statistic {a[0]:.2f}, p-value {a[1]:.3f}. "
                     + ("Reject a unit root at 5%: the series looks stationary." if a[1] < 0.05
                        else "Cannot reject a unit root at 5%: consider differences (d = 1) or a random-walk prior."))
        except Exception as e:  # noqa: BLE001
            st.write(str(e))
    if X is not None:
        st.plotly_chart(data_figure(X, "Other variables (model inputs)", show_from), use_container_width=True)
        st.markdown("**Correlation with the target**")
        st.dataframe(pd.concat([y.rename("target"), X], axis=1).corr().round(2), use_container_width=True)
    if "curve" in ctx:
        c = ctx["curve"].dropna(how="all")
        fig = go.Figure()
        for lab, row in [(str(c.index[-1]), c.iloc[-1]), (str(c.index[-5]), c.iloc[-5]),
                         (str(c.index[-21]) if len(c) > 21 else str(c.index[0]), c.iloc[-21] if len(c) > 21 else c.iloc[0])]:
            fig.add_trace(go.Scatter(x=row.dropna().index, y=row.dropna(), name=lab, mode="lines+markers"))
        fig.update_layout(title="Yield curve (quarterly average)", xaxis_title="maturity (years)", yaxis_title="%", height=360)
        st.plotly_chart(fig, use_container_width=True)
    footnotes(ids, notes)


def _compare_tab(topic_name, var_key, transform, model_keys, h, sample_start, use_exog, y, show_from, ids, notes, covid=False):
    st.markdown(r"""
**Pseudo out-of-sample comparison.** For each origin $T$ in the last $N$ periods, each model is
estimated with data up to $T$ only and forecasts $T+1,\dots,T+h$. The table shows the root mean
squared error $\text{RMSE}_h = \sqrt{\frac1N\sum_T (y_{T+h}-\hat y_{T+h|T})^2}$ and the ratio to the
random walk (< 1 = better than the random walk). The Diebold-Mariano test checks whether the
difference to the random walk is significant. The models use the settings from their tabs.
""")
    default = [k for k in ["rw", "ar", "bvar", "rf", "taylor", "dns", "debt"] if k in model_keys][:4]
    sel = st.multiselect("Models", model_keys, default, format_func=lambda k: REGISTRY[k].name, key=f"{topic_name}:{var_key}:cmp")
    n_origins = st.slider("Number of forecast origins N", 8, 60, 20, 4, key=f"{topic_name}:{var_key}:no")
    if not st.button("Run back-test", key=f"{topic_name}:{var_key}:run"):
        st.info("Back-tests re-estimate each model N times. Press the button to start.")
        footnotes(ids, notes)
        return
    from mf.evaluation import diebold_mariano, rmse_table

    errs = {}
    for mk in sel:
        m = get_model(mk)
        prm = current_params(m, f"{topic_name}:{var_key}:{mk}")
        ex = use_exog if mk in ("var", "bvar", "enet", "rf", "gbm", "qrf") else None
        e = run_backtest(topic_name, var_key, transform, mk, tuple(sorted(prm.items())), h, sample_start, ex, n_origins, covid)
        if len(e):
            errs[REGISTRY[mk].name] = e
    if not errs:
        st.warning("No model produced forecasts.")
        return
    bench = REGISTRY["rw"].name if "rw" in sel else None
    tab, rel = rmse_table(errs, bench)
    st.markdown("**RMSE by horizon**")
    st.dataframe(tab.round(3), use_container_width=True)
    if rel is not None:
        st.markdown("**Relative RMSE (model / random walk)**")
        st.dataframe(rel.round(2).style.background_gradient(cmap="RdYlGn_r", vmin=0.6, vmax=1.4), use_container_width=True)
        rows = {}
        for name, e in errs.items():
            if name == bench:
                continue
            rows[name] = {f"h={hh}": "{:.2f} (p={:.2f})".format(*diebold_mariano(e[hh], errs[bench][hh], hh))
                          for hh in [1, min(4, h), h]}
        if rows:
            st.markdown("**Diebold-Mariano statistic vs random walk** (negative = model better)")
            st.dataframe(pd.DataFrame(rows).T, use_container_width=True)
    fig = go.Figure()
    for name, e in errs.items():
        r = np.sqrt((e**2).mean())
        fig.add_trace(go.Scatter(x=list(r.index), y=r, name=name, mode="lines+markers"))
    fig.update_layout(title="RMSE by forecast horizon", xaxis_title="horizon", height=360)
    st.plotly_chart(fig, use_container_width=True)
    footnotes(ids, notes + ["Back-test uses the latest data vintage, not real-time data; results are slightly optimistic."])
