"""Yield-curve models: Nelson-Siegel cross-section and dynamic Nelson-Siegel."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from .base import ForecastResult, Model, Param, future_index, register, sim_bands


def ns_loadings(tau: np.ndarray, lam: float) -> np.ndarray:
    """Nelson-Siegel loadings (len(tau) x 3) for maturities tau in years."""
    tau = np.asarray(tau, float)
    x = lam * tau
    slope = (1 - np.exp(-x)) / x
    curv = slope - np.exp(-x)
    return np.column_stack([np.ones_like(tau), slope, curv])


def fit_ns_factors(curve: pd.DataFrame, lam: float) -> pd.DataFrame:
    """OLS of each cross-section on the NS loadings (Diebold-Li step 1).

    Rows with missing maturities use the available ones (at least 4)."""
    tau = np.array([float(c) for c in curve.columns])
    out = {}
    for t, row in curve.iterrows():
        m = row.notna().to_numpy()
        if m.sum() < 4:
            continue
        L = ns_loadings(tau[m], lam)
        beta, *_ = np.linalg.lstsq(L, row.to_numpy(float)[m], rcond=None)
        out[t] = beta
    return pd.DataFrame(out, index=["level", "slope", "curvature"]).T


@register
class DynamicNelsonSiegel(Model):
    key = "dns"
    name = "Dynamic Nelson-Siegel"
    family = "Yield curve"
    description = r"""
**Dynamic Nelson-Siegel** (Nelson and Siegel, 1987; Diebold and Li, 2006). The yield
of maturity $\tau$ (years) at time $t$ is

$$y_t(\tau) = \beta_{1t} + \beta_{2t}\,\frac{1-e^{-\lambda\tau}}{\lambda\tau} + \beta_{3t}\left(\frac{1-e^{-\lambda\tau}}{\lambda\tau}-e^{-\lambda\tau}\right) + \varepsilon_t(\tau).$$

$\beta_1$ is the **level** (long rate), $\beta_2$ the **slope** ($y(0)-y(\infty)=\beta_2$,
negative slope coefficient = upward-sloping curve) and $\beta_3$ the **curvature**.
$\lambda$ sets where the curvature loading peaks, at $\tau^*\approx 1.79/\lambda$
(Diebold-Li: $\lambda = 0.0609$ per month $=0.73$ per year, peak near 2.5 years).

**Two steps.** (1) For each date, OLS of the observed yields on the three loadings gives
$\hat\beta_t$. (2) The factors follow an AR(1) each (Diebold-Li) or a VAR(1):
$\hat\beta_{t+h|t} = \hat c + \hat\Phi^h\ldots$ (iterated). The forecast curve is the loadings
times the forecast factors. The chart shows the selected maturity; the other charts
show the factors and today's and the forecast curves.
"""
    references = [
        "Nelson, C. and Siegel, A. (1987). Parsimonious modeling of yield curves. Journal of Business 60(4).",
        "Diebold, F. and Li, C. (2006). Forecasting the term structure of government bond yields. J. Econometrics 130(2).",
    ]

    def params(self):
        return [
            Param("lam", "Decay λ (per year)", "float", 0.73, 0.1, 2.0, 0.01),
            Param("dynamics", "Factor dynamics", "select", "AR(1) each",
                  options=["AR(1) each", "VAR(1)", "Random walk"]),
            Param("maturity", "Maturity to forecast (years)", "select", 10.0,
                  options=[1.0, 2.0, 5.0, 10.0, 30.0]),
        ]

    def fit_forecast(self, y, X, h, lam=0.73, dynamics="AR(1) each", maturity=10.0, ctx=None, **_):
        curve: pd.DataFrame = (ctx or {}).get("curve")
        if curve is None:
            raise ValueError("This model needs a yield curve panel (config key 'curve').")
        curve = curve.dropna(how="all")
        tau = np.array([float(c) for c in curve.columns])
        F = fit_ns_factors(curve, lam)
        Fv = F.to_numpy()
        n = 3
        Z = np.column_stack([np.ones(len(Fv) - 1), Fv[:-1]])
        if dynamics == "VAR(1)":
            B, *_ = np.linalg.lstsq(Z, Fv[1:], rcond=None)  # 4 x 3
        elif dynamics == "AR(1) each":
            B = np.zeros((4, 3))
            for j in range(n):
                b, *_ = np.linalg.lstsq(Z[:, [0, 1 + j]], Fv[1:, j], rcond=None)
                B[0, j], B[1 + j, j] = b
        else:
            B = np.vstack([np.zeros(3), np.eye(3)])
        resid = Fv[1:] - Z @ B
        Sig = np.cov(resid.T)
        rng = np.random.default_rng(0)
        Lm = ns_loadings(np.array([maturity]), lam)[0]
        mean_f = np.zeros((h, n))
        f = Fv[-1].copy()
        for s in range(h):
            f = np.r_[1.0, f] @ B
            mean_f[s] = f
        paths = np.zeros((1000, h))
        chol = np.linalg.cholesky(Sig + 1e-10 * np.eye(3))
        for k in range(1000):
            f = Fv[-1].copy()
            for s in range(h):
                f = np.r_[1.0, f] @ B + chol @ rng.standard_normal(3)
                paths[k, s] = Lm @ f
        idx = future_index(F.index, h)
        mean = mean_f @ Lm
        fitted = pd.Series(Fv @ Lm, F.index)
        # figures
        ff = go.Figure()
        for j, c in enumerate(F.columns):
            ff.add_trace(go.Scatter(x=F.index.astype(str), y=F[c], name=c))
        ff.update_layout(title="Estimated Nelson-Siegel factors", height=320)
        grid = np.linspace(0.25, 30, 120)
        cf = go.Figure()
        cf.add_trace(go.Scatter(x=tau, y=curve.iloc[-1], mode="markers", name=f"observed {curve.index[-1]}"))
        cf.add_trace(go.Scatter(x=grid, y=ns_loadings(grid, lam) @ Fv[-1], name="fitted today"))
        for s in sorted({min(3, h - 1), h - 1}):
            cf.add_trace(go.Scatter(x=grid, y=ns_loadings(grid, lam) @ mean_f[s],
                                    name=f"forecast {idx[s]}", line=dict(dash="dash")))
        cf.update_layout(title="Yield curve: today and forecast", xaxis_title="maturity (years)",
                         yaxis_title="%", height=360)
        rmse = np.sqrt(np.nanmean((curve.loc[F.index].to_numpy() - Fv @ ns_loadings(tau, lam).T) ** 2))
        coef = pd.DataFrame(B, index=["const", "level(t-1)", "slope(t-1)", "curvature(t-1)"],
                            columns=F.columns)
        return ForecastResult(pd.Series(mean, idx), sim_bands(paths, idx), fitted,
                              tables={"Factor dynamics": coef,
                                      "Forecast factors": pd.DataFrame(mean_f, idx, F.columns)},
                              figures={"Factors": ff, "Curve": cf},
                              notes=[f"In-sample fit RMSE across maturities: {rmse:.3f} pp",
                                     f"Curvature loading peaks at {1.7933 / lam:.1f} years"])
