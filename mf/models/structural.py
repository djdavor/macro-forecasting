"""Economic (structural / semi-structural) models: Phillips curve, Taylor rules,
growth-at-risk.

These models need named "roles" in X. The variable config maps each role to a
series, for example ``exog: {slack: us_unemp_gap, inflation: us_core_pce_yoy}``.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from .base import (
    BAND_LEVELS,
    ForecastResult,
    Model,
    Param,
    future_index,
    normal_bands,
    register,
    sim_bands,
)


def _need(X: pd.DataFrame | None, *roles: str) -> None:
    missing = [r for r in roles if X is None or r not in X.columns]
    if missing:
        raise ValueError(f"This model needs the input(s): {', '.join(missing)}. "
                         "Add them under 'exog' in the variable config.")


def ar_path(s: pd.Series, h: int, p: int = 2) -> np.ndarray:
    """Simple AR(p) OLS forecast used to project the drivers of a model."""
    from statsmodels.tsa.ar_model import AutoReg

    v = s.dropna().to_numpy(float)
    res = AutoReg(v, lags=p, trend="c").fit()
    return np.asarray(res.predict(start=len(v), end=len(v) + h - 1))


# ---------------------------------------------------------------------------
# Phillips curve
# ---------------------------------------------------------------------------
@register
class PhillipsCurve(Model):
    key = "phillips"
    name = "Phillips curve"
    family = "Structural"
    uses_exog = True
    description = r"""
**Backward-looking ("triangle") Phillips curve** (Gordon, 1982; Stock and Watson, 1999):

$$\pi_t = c + \sum_{i=1}^{p}\alpha_i\,\pi_{t-i} + \gamma\, x_{t-1} + \varepsilon_t,$$

where $\pi_t$ is inflation and $x_t$ is the measure of slack (unemployment gap
$u_t-u_t^*$ or the output gap). $\gamma<0$ for the unemployment gap: a tight labour
market raises inflation. If $\sum\alpha_i = 1$ the curve is "accelerationist";
if $\sum\alpha_i<1$ inflation returns to the anchor $c/(1-\sum\alpha_i)$
(the anchored-expectations view, Blanchard 2016).

To forecast, the slack path comes from an AR(2) model. The **slack scenario** slider
adds a constant shift to that path, so you see the effect of a tighter or looser
labour market. The table shows the **slope** $\gamma$: in many countries the slope
became very small after 1990 ("flat Phillips curve") and steeper again in 2021-22.
"""
    references = [
        "Stock, J. and Watson, M. (1999). Forecasting inflation. JME 44(2).",
        "Blanchard, O. (2016). The Phillips curve: back to the '60s? AER P&P 106(5).",
        "Bernanke, B. and Blanchard, O. (2025). What caused the US pandemic-era inflation? AEJ: Macroeconomics 17(3).",
    ]

    def params(self):
        return [
            Param("p", "Inflation lags p", "int", 4, 1, 8, 1),
            Param("shift", "Slack scenario: shift of slack path (pp)", "float", 0.0, -3.0, 3.0, 0.25),
            Param("sample_start", "Sample start year", "int", 1990, 1960, 2015, 1),
        ]

    def fit_forecast(self, y, X, h, p=4, shift=0.0, sample_start=1990, **_):
        import statsmodels.api as sm

        _need(X, "slack")
        df = pd.concat([y.rename("pi"), X["slack"]], axis=1).dropna()
        df = df[df.index.year >= sample_start]
        reg = pd.concat({f"pi(t-{i})": df["pi"].shift(i) for i in range(1, p + 1)}, axis=1)
        reg["slack(t-1)"] = df["slack"].shift(1)
        reg = sm.add_constant(reg)
        data = pd.concat([df["pi"], reg], axis=1).dropna()
        res = sm.OLS(data["pi"], data.drop(columns="pi")).fit(cov_type="HAC", cov_kwds={"maxlags": 4})
        b = res.params
        slack_path = ar_path(df["slack"], h) + shift
        pi_hist = list(df["pi"].to_numpy())
        slack_hist = list(df["slack"].to_numpy()) + list(slack_path)
        T = len(df)
        mean = np.zeros(h)
        for s in range(h):
            val = b["const"] + b["slack(t-1)"] * slack_hist[T + s - 1]
            val += sum(b[f"pi(t-{i})"] * pi_hist[-i] for i in range(1, p + 1))
            mean[s] = val
            pi_hist.append(val)
        # Bands: simulate with residual shocks (parameter uncertainty ignored)
        rng = np.random.default_rng(0)
        sig = np.sqrt(res.scale)
        paths = np.zeros((1000, h))
        for k in range(1000):
            ph = list(df["pi"].to_numpy())
            for s in range(h):
                v = b["const"] + b["slack(t-1)"] * slack_hist[T + s - 1]
                v += sum(b[f"pi(t-{i})"] * ph[-i] for i in range(1, p + 1)) + sig * rng.standard_normal()
                paths[k, s] = v
                ph.append(v)
        idx = future_index(df.index, h)
        sum_a = sum(b[f"pi(t-{i})"] for i in range(1, p + 1))
        anchor = b["const"] / (1 - sum_a) if abs(1 - sum_a) > 1e-6 else np.nan
        coef = pd.DataFrame({"coef": b, "HAC s.e.": res.bse, "t": res.tvalues})
        diag = pd.DataFrame({"value": [sum_a, anchor, res.rsquared, len(data)]},
                            index=["sum of alpha", "implied anchor", "R²", "T"])
        fitted = res.fittedvalues.reindex(y.index)
        return ForecastResult(
            pd.Series(mean, idx), sim_bands(paths, idx), fitted,
            tables={"Coefficients": coef, "Diagnostics": diag,
                    "Slack path used": pd.DataFrame({"slack": slack_path}, index=idx)})


# ---------------------------------------------------------------------------
# Taylor rule (calibrated)
# ---------------------------------------------------------------------------
@register
class TaylorRule(Model):
    key = "taylor"
    name = "Taylor rule (calibrated)"
    family = "Structural"
    uses_exog = True
    description = r"""
**Taylor (1993) rule with interest-rate smoothing**:

$$i_t = \rho\, i_{t-1} + (1-\rho)\Big[\,r^* + \pi_t + a_\pi(\pi_t-\pi^*) + a_y\, \tilde y_t\Big],$$

with $i_t$ the policy rate, $r^*$ the neutral real rate, $\pi_t$ inflation (y/y),
$\pi^*$ the target, and $\tilde y_t$ the output gap. Taylor (1993): $r^*=2$,
$\pi^*=2$, $a_\pi=a_y=0.5$, $\rho=0$. Yellen's "balanced-approach" rule uses $a_y=1$.
The coefficient on inflation is $1+a_\pi>1$: the **Taylor principle** (the real rate
rises when inflation rises).

The chart shows the historical **prescription** (with $\rho=0$, i.e. the "notional"
rate) against the actual rate, and the forecast. The forecast uses AR(2) paths for
$\pi_t$ and $\tilde y_t$, plus the scenario shifts. Bands treat the rule residual
$e_t = i_t-\rho i_{t-1}-(1-\rho)i^{\text{rule}}_t$, with $i^{\text{rule}}_t$ the
notional rate (s.d. $\sigma_e$ over the last 40
periods) as a shock: $\operatorname{Var}_h=\sigma_e^2\sum_{j=0}^{h-1}\rho^{2j}$.
Rules ignore the effective lower bound; prescriptions below zero in 2009-2021 show how much unconventional policy
(QE, forward guidance) had to do.
"""
    references = [
        "Taylor, J. (1993). Discretion versus policy rules in practice. Carnegie-Rochester Conference Series 39.",
        "Holston, K., Laubach, T. and Williams, J. (2017). Measuring the natural rate of interest. JIE 108.",
    ]

    def params(self):
        return [
            Param("r_star", "Neutral real rate r* (%)", "float", 0.5, -1.0, 3.0, 0.25),
            Param("pi_star", "Inflation target π* (%)", "float", 2.0, 0.0, 4.0, 0.25),
            Param("a_pi", "Weight on inflation gap a_π", "float", 0.5, 0.0, 2.0, 0.1),
            Param("a_y", "Weight on output gap a_y", "float", 0.5, 0.0, 2.0, 0.1),
            Param("rho", "Smoothing ρ (forecast)", "float", 0.8, 0.0, 0.95, 0.05),
            Param("pi_shift", "Scenario: inflation shift (pp)", "float", 0.0, -3.0, 3.0, 0.25),
            Param("gap_shift", "Scenario: output-gap shift (pp)", "float", 0.0, -5.0, 5.0, 0.25),
        ]

    def fit_forecast(self, y, X, h, r_star=0.5, pi_star=2.0, a_pi=0.5, a_y=0.5, rho=0.8,
                     pi_shift=0.0, gap_shift=0.0, **_):
        _need(X, "inflation", "gap")
        df = pd.concat([y.rename("i"), X[["inflation", "gap"]]], axis=1).dropna()
        notional = r_star + df["inflation"] + a_pi * (df["inflation"] - pi_star) + a_y * df["gap"]
        pi_f = ar_path(df["inflation"], h) + pi_shift
        gap_f = ar_path(df["gap"], h) + gap_shift
        not_f = r_star + pi_f + a_pi * (pi_f - pi_star) + a_y * gap_f
        mean = np.zeros(h)
        prev = df["i"].iloc[-1]
        for s in range(h):
            prev = rho * prev + (1 - rho) * not_f[s]
            mean[s] = prev
        idx = future_index(df.index, h)
        # Residual of the smoothed rule e_t = i_t - rho i_{t-1} - (1-rho) notional_t
        # (last 40 periods); its h-step variance is sigma_e^2 sum_{j<h} rho^(2j).
        dev = (df["i"] - rho * df["i"].shift(1) - (1 - rho) * notional).dropna()
        sd = dev.iloc[-40:].std() * np.sqrt(np.cumsum(rho ** (2 * np.arange(h)))) + 1e-9
        tab = pd.DataFrame({"inflation path": pi_f, "gap path": gap_f,
                            "notional rate": not_f, "smoothed forecast": mean}, index=idx)
        return ForecastResult(
            pd.Series(mean, idx), normal_bands(mean, sd, idx), notional.reindex(y.index),
            tables={"Forecast inputs": tab,
                    "Last values": pd.DataFrame({"value": [df['i'].iloc[-1], notional.iloc[-1],
                                                           df['inflation'].iloc[-1], df['gap'].iloc[-1]]},
                                                index=["actual rate", "rule prescription",
                                                       "inflation", "output gap"])},
            notes=["Fitted line = rule prescription with ρ = 0 (notional rate)."])


# ---------------------------------------------------------------------------
# Estimated policy reaction function
# ---------------------------------------------------------------------------
@register
class EstimatedRule(Model):
    key = "reaction"
    name = "Estimated reaction function"
    family = "Structural"
    uses_exog = True
    description = r"""
**Estimated policy reaction function** (Clarida, Galí and Gertler, 2000), OLS:

$$i_t = c + \rho\, i_{t-1} + \beta_\pi\, \pi_t + \beta_y\, \tilde y_t + \varepsilon_t .$$

The long-run responses are $\beta_\pi^{LR}=\beta_\pi/(1-\rho)$ and
$\beta_y^{LR}=\beta_y/(1-\rho)$; $\beta_\pi^{LR}>1$ means the central bank follows the
Taylor principle in the sample. The implied neutral nominal rate is
$c/(1-\rho)$ plus the inflation term. Change the sample window to see how the reaction
of the central bank changed over time (for example before and after 2008, or with
the 2022 hiking cycle). The forecast uses AR(2) paths for inflation and the gap.
"""
    references = ["Clarida, R., Galí, J. and Gertler, M. (2000). Monetary policy rules and macroeconomic stability. QJE 115(1)."]

    def params(self):
        return [
            Param("sample_start", "Sample start year", "int", 1999, 1960, 2018, 1),
            Param("pi_shift", "Scenario: inflation shift (pp)", "float", 0.0, -3.0, 3.0, 0.25),
            Param("gap_shift", "Scenario: output-gap shift (pp)", "float", 0.0, -5.0, 5.0, 0.25),
        ]

    def fit_forecast(self, y, X, h, sample_start=1999, pi_shift=0.0, gap_shift=0.0, **_):
        import statsmodels.api as sm

        _need(X, "inflation", "gap")
        df = pd.concat([y.rename("i"), X[["inflation", "gap"]]], axis=1).dropna()
        df = df[df.index.year >= sample_start]
        reg = sm.add_constant(pd.DataFrame({"i(t-1)": df["i"].shift(1),
                                            "inflation": df["inflation"], "gap": df["gap"]}))
        data = pd.concat([df["i"], reg], axis=1).dropna()
        res = sm.OLS(data["i"], data.drop(columns="i")).fit(cov_type="HAC", cov_kwds={"maxlags": 4})
        b = res.params
        pi_f = ar_path(df["inflation"], h) + pi_shift
        gap_f = ar_path(df["gap"], h) + gap_shift
        mean = np.zeros(h)
        prev = df["i"].iloc[-1]
        for s in range(h):
            prev = b["const"] + b["i(t-1)"] * prev + b["inflation"] * pi_f[s] + b["gap"] * gap_f[s]
            mean[s] = prev
        rho = b["i(t-1)"]
        psi = rho ** np.arange(h)
        sd = np.sqrt(res.scale * np.cumsum(psi**2))
        idx = future_index(df.index, h)
        lr = pd.DataFrame({"value": [rho, b["inflation"] / (1 - rho), b["gap"] / (1 - rho), res.rsquared, len(data)]},
                          index=["smoothing ρ", "long-run β_π", "long-run β_y", "R²", "T"])
        coef = pd.DataFrame({"coef": b, "HAC s.e.": res.bse, "t": res.tvalues})
        return ForecastResult(pd.Series(mean, idx), normal_bands(mean, sd, idx),
                              res.fittedvalues.reindex(y.index),
                              tables={"Coefficients": coef, "Long-run responses": lr})


# ---------------------------------------------------------------------------
# Growth-at-risk
# ---------------------------------------------------------------------------
@register
class GrowthAtRisk(Model):
    key = "gar"
    name = "Growth-at-risk (quantile regression)"
    family = "Structural"
    uses_exog = True
    description = r"""
**Growth-at-risk** (Adrian, Boyarchenko and Giannone, 2019). For each horizon $h$ and
quantile $\tau$, a linear quantile regression of average future growth on current
growth and financial conditions:

$$Q_\tau\!\left(\bar y_{t+1:t+h}\mid \mathcal I_t\right) = \beta_0^{\tau,h} + \beta_y^{\tau,h}\, y_t + \beta_f^{\tau,h}\, f_t ,
\qquad \bar y_{t+1:t+h}=\frac1h\sum_{j=1}^{h} y_{t+j},$$

estimated by minimising the check loss $\sum_t \rho_\tau(u_t)$,
$\rho_\tau(u)=u(\tau-\mathbb 1\{u<0\})$. $f_t$ is a financial conditions index
(Chicago Fed NFCI for the US, ECB CISS for the euro area). The key finding:
$\beta_f$ is strongly negative for low quantiles and close to zero for the median,
so **tight financial conditions fatten the left tail** of growth. The 5% quantile is
the "growth at risk". This is the same idea as a VaR or a return-period loss in
(re)insurance. The slider moves $f_t$ to show the effect on the tail.
"""
    references = ["Adrian, T., Boyarchenko, N. and Giannone, D. (2019). Vulnerable growth. AER 109(4)."]

    def params(self):
        return [
            Param("fci_shift", "Scenario: shift in financial conditions (index points)", "float", 0.0, -1.0, 3.0, 0.1),
            Param("sample_start", "Sample start year", "int", 1975, 1960, 2010, 1),
        ]

    def fit_forecast(self, y, X, h, fci_shift=0.0, sample_start=1975, **_):
        import statsmodels.api as sm
        import warnings

        _need(X, "fci")
        df = pd.concat([y.rename("y"), X["fci"]], axis=1).dropna()
        df = df[df.index.year >= sample_start]
        qs = sorted(set(BAND_LEVELS) | {0.5})
        out = {q: np.zeros(h) for q in qs}
        coef_rows = []
        x_now = np.array([1.0, df["y"].iloc[-1], df["fci"].iloc[-1] + fci_shift])
        for hh in range(1, h + 1):
            target = df["y"][::-1].rolling(hh).mean()[::-1].shift(-1)  # mean of y_{t+1..t+hh}
            data = pd.concat([target.rename("t"), df["y"], df["fci"]], axis=1).dropna()
            Xr = sm.add_constant(data[["y", "fci"]])
            for q in qs:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    r = sm.QuantReg(data["t"], Xr).fit(q=q, max_iter=5000)
                out[q][hh - 1] = x_now @ r.params.to_numpy()
                if hh == min(4, h):
                    coef_rows.append({"quantile": q, "const": r.params["const"],
                                      "beta_y": r.params["y"], "beta_fci": r.params["fci"]})
        # Quantile curves can cross: sort them at each horizon (rearrangement).
        arr = np.sort(np.vstack([out[q] for q in qs]), axis=0)
        out = {q: arr[i] for i, q in enumerate(qs)}
        idx = future_index(df.index, h)
        bands = pd.DataFrame({q: out[q] for q in BAND_LEVELS}, index=idx)
        fig = go.Figure()
        for q in qs:
            fig.add_trace(go.Scatter(x=[str(i) for i in idx], y=out[q], name=f"q{int(q*100)}"))
        fig.update_layout(title="Quantiles of average growth over the next h quarters", height=320)
        tab = pd.DataFrame(coef_rows).set_index("quantile")
        return ForecastResult(
            pd.Series(out[0.5], idx), bands, None,
            tables={f"Quantile coefficients (h = {min(4, h)})": tab,
                    "Growth-at-risk (5% quantile)": pd.DataFrame({"GaR 5%": out[0.05]}, index=idx)},
            figures={"Quantile paths": fig},
            notes=["Forecast and bands are for the AVERAGE growth over quarters 1..h, not single-quarter growth."])
