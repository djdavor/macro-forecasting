"""Public debt dynamics (debt sustainability analysis)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from .base import ForecastResult, Model, Param, future_index, register, sim_bands


def debt_path(d0: float, i: np.ndarray, g: np.ndarray, pb: np.ndarray,
              sfa: np.ndarray | float = 0.0) -> np.ndarray:
    """d_t = d_{t-1} (1+i_t)/(1+g_t) - pb_t + sfa_t. Rates in %, ratios in % of GDP."""
    h = len(i)
    sfa = np.broadcast_to(sfa, (h,))
    out = np.zeros(h)
    d = d0
    for t in range(h):
        d = d * (1 + i[t] / 100) / (1 + g[t] / 100) - pb[t] + sfa[t]
        out[t] = d
    return out


@register
class DebtDynamics(Model):
    key = "debt"
    name = "Debt dynamics (DSA)"
    family = "Structural"
    description = r"""
**Government debt accumulation equation** (as in IMF and European Commission debt
sustainability analysis). With $d_t$ the debt-to-GDP ratio, $i_t$ the effective
nominal interest rate on debt, $g_t$ nominal GDP growth, $pb_t$ the primary balance
(% of GDP, surplus > 0) and $sfa_t$ stock-flow adjustments:

$$d_t = \frac{1+i_t}{1+g_t}\,d_{t-1} - pb_t + sfa_t
\quad\Longrightarrow\quad
\Delta d_t \approx (i_t-g_t)\,d_{t-1} - pb_t + sfa_t .$$

The **snowball effect** $(i-g)\,d$ makes debt rise without primary surpluses when
$i>g$. The **debt-stabilising primary balance** is
$pb^* = \dfrac{i-g}{1+g}\,d$.

**Baseline**: $i$, $g$ and $pb$ are the averages of the last 3 years
($i_t = \text{interest}_t(1+g_t)/d_{t-1}$, with interest = primary balance − overall balance).
The sliders shift these values. **Stochastic fan chart**: joint normal shocks to
$(i,g,pb)$ with the historical covariance (half the covariance of the annual changes),
multiplied by the shock-scale slider. The deviations are persistent,
$e_t=\rho e_{t-1}+u_t$; 1000 simulated paths.
"""
    references = [
        "IMF (2022). Staff guidance note on the sovereign risk and debt sustainability framework.",
        "Blanchard, O. (2019). Public debt and low interest rates. AER 109(4).",
    ]

    def params(self):
        return [
            Param("di", "Shift in interest rate i (pp)", "float", 0.0, -3.0, 5.0, 0.25),
            Param("dg", "Shift in nominal growth g (pp)", "float", 0.0, -5.0, 3.0, 0.25),
            Param("dpb", "Shift in primary balance pb (pp of GDP)", "float", 0.0, -5.0, 5.0, 0.25),
            Param("sfa", "Stock-flow adjustment (pp of GDP per year)", "float", 0.0, -2.0, 2.0, 0.1),
            Param("shock_scale", "Shock scale (0 = deterministic)", "float", 1.0, 0.0, 3.0, 0.25),
            Param("rho", "Shock persistence ρ", "float", 0.5, 0.0, 0.95, 0.05),
        ]

    def fit_forecast(self, y, X, h, di=0.0, dg=0.0, dpb=0.0, sfa=0.0, shock_scale=1.0, rho=0.5, ctx=None, **_):
        _ = ctx
        if X is None or not {"pb", "interest", "g_nom"} <= set(X.columns):
            raise ValueError("Debt dynamics needs X columns pb, interest, g_nom.")
        df = pd.concat([y.rename("d"), X[["pb", "interest", "g_nom"]]], axis=1).dropna()
        df["i_eff"] = df["interest"] * (1 + df["g_nom"] / 100) / df["d"].shift(1) * 100
        df = df.dropna()
        base = df.iloc[-3:][["i_eff", "g_nom", "pb"]].mean()
        i0, g0, pb0 = base["i_eff"] + di, base["g_nom"] + dg, base["pb"] + dpb
        i = np.full(h, i0)
        g = np.full(h, g0)
        pb = np.full(h, pb0)
        d0 = df["d"].iloc[-1]
        mean = debt_path(d0, i, g, pb, sfa)
        idx = future_index(df.index, h)
        # Innovations: first differences have variance 2*sigma^2 if levels are i.i.d.
        # around a slowly moving mean, so halve the covariance of the differences.
        shocks = df[["i_eff", "g_nom", "pb"]].diff().dropna()
        cov = shocks.cov().to_numpy() / 2 * shock_scale**2
        rng = np.random.default_rng(0)
        paths = np.zeros((1000, h))
        if shock_scale > 0:
            L = np.linalg.cholesky(cov + 1e-9 * np.eye(3))
            for k in range(1000):
                u = rng.standard_normal((h, 3)) @ L.T
                # persistent deviations from the baseline: e_t = rho e_{t-1} + u_t
                e = np.zeros_like(u)
                for t in range(h):
                    e[t] = (rho * e[t - 1] if t else 0) + u[t]
                paths[k] = debt_path(d0, i + e[:, 0], g + e[:, 1], pb + e[:, 2], sfa)
        else:
            paths[:] = mean
        pb_star = (i0 - g0) / (1 + g0 / 100) * d0 / 100
        tab = pd.DataFrame({"value": [d0, i0, g0, i0 - g0, pb0, pb_star, mean[-1]]},
                           index=["debt last year (% GDP)", "i (effective, %)", "g (nominal, %)",
                                  "i − g (pp)", "primary balance (% GDP)",
                                  "debt-stabilising pb* (% GDP)", f"debt in {idx[-1]}"])
        hist = df[["i_eff", "g_nom"]].copy()
        hist["i - g"] = hist["i_eff"] - hist["g_nom"]
        fig = go.Figure()
        for c in hist.columns:
            fig.add_trace(go.Scatter(x=hist.index.astype(str), y=hist[c], name=c))
        fig.add_hline(y=0, line_color="grey")
        fig.update_layout(title="Effective interest rate, nominal growth and i − g (%)", height=320)
        dec = pd.DataFrame({
            "snowball (i−g)d/(1+g)": (df["i_eff"] - df["g_nom"]) / (100 + df["g_nom"]) * df["d"].shift(1),
            "− primary balance": -df["pb"],
            "change in debt": df["d"].diff()}).dropna()
        dec["residual (sfa)"] = dec["change in debt"] - dec.iloc[:, 0] - dec.iloc[:, 1]
        fig2 = go.Figure()
        for c in ["snowball (i−g)d/(1+g)", "− primary balance", "residual (sfa)"]:
            fig2.add_trace(go.Bar(x=dec.index.astype(str), y=dec[c], name=c))
        fig2.add_trace(go.Scatter(x=dec.index.astype(str), y=dec["change in debt"], name="change in debt",
                                  mode="lines+markers", line=dict(color="black")))
        fig2.update_layout(barmode="relative", title="Decomposition of the annual change in debt (pp of GDP)", height=340)
        return ForecastResult(pd.Series(mean, idx), sim_bands(paths, idx), None,
                              tables={"Assumptions": tab},
                              figures={"i − g": fig, "Debt decomposition": fig2})
