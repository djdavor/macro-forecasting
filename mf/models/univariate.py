"""Univariate benchmark and time-series models."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from .base import (
    ForecastResult,
    Model,
    Param,
    future_index,
    normal_bands,
    register,
)


@register
class RandomWalk(Model):
    key = "rw"
    name = "Random walk"
    family = "Benchmark"
    description = r"""
**Random walk (no-change) forecast.** The forecast for all horizons is the
average of the last $k$ observations:

$$\hat y_{T+h|T} = \frac{1}{k}\sum_{j=0}^{k-1} y_{T-j}, \qquad h = 1,\dots,H.$$

With $k=1$ this is the pure random walk $y_t = y_{t-1} + \varepsilon_t$,
$\varepsilon_t \sim \mathcal N(0,\sigma^2)$. With $k=4$ on quarterly inflation it is the
Atkeson-Ohanian (2001) benchmark. The forecast error variance grows linearly in $h$:
$\operatorname{Var}(y_{T+h}-\hat y_{T+h|T}) = h\,\sigma^2$, with $\sigma$ estimated
from the first differences. A random walk is the standard benchmark: a good model
must have a smaller out-of-sample error than this forecast.
"""
    references = [
        "Atkeson, A. and Ohanian, L. (2001). Are Phillips curves useful for forecasting inflation? FRB Minneapolis Quarterly Review 25(1)."
    ]

    def params(self):
        return [
            Param("k", "Average over last k periods", "int", 1, 1, 12, 1,
                  help="k = 1 is the pure random walk. k = 4 is Atkeson-Ohanian."),
            Param("drift", "Include drift", "bool", False,
                  help="Add the mean historical change per period."),
        ]

    def fit_forecast(self, y, X, h, k=1, drift=False, **_):
        y = y.dropna()
        idx = future_index(y.index, h)
        level = y.iloc[-k:].mean()
        d = y.diff().dropna()
        mu = d.mean() if drift else 0.0
        steps = np.arange(1, h + 1)
        mean = level + mu * steps
        sd = d.std(ddof=1) * np.sqrt(steps)
        fitted = y.rolling(k).mean().shift(1)
        return ForecastResult(
            pd.Series(mean, idx), normal_bands(mean, sd, idx), fitted,
            notes=[f"sigma of first differences = {d.std():.3f}"],
        )


@register
class HistoricalMean(Model):
    key = "mean"
    name = "Historical mean"
    family = "Benchmark"
    description = r"""
**Historical (rolling) mean.** The forecast is the mean over the last $W$ periods:

$$\hat y_{T+h|T} = \bar y_W = \frac{1}{W}\sum_{j=0}^{W-1} y_{T-j}.$$

This is the optimal forecast if $y_t = \mu + \varepsilon_t$ with i.i.d. errors. For
stationary series such as GDP growth, it is a strong benchmark at long horizons,
because forecasts of stationary models converge to the unconditional mean.
"""

    def params(self):
        return [Param("window", "Window W (periods)", "int", 40, 8, 200, 4)]

    def fit_forecast(self, y, X, h, window=40, **_):
        y = y.dropna()
        idx = future_index(y.index, h)
        w = y.iloc[-window:]
        mean = np.repeat(w.mean(), h)
        sd = np.repeat(w.std(ddof=1) * np.sqrt(1 + 1 / len(w)), h)
        return ForecastResult(pd.Series(mean, idx), normal_bands(mean, sd, idx),
                              y.rolling(window).mean().shift(1))


@register
class AR(Model):
    key = "ar"
    name = "AR(p)"
    family = "Time series"
    description = r"""
**Autoregressive model of order $p$**, estimated by OLS:

$$y_t = c + \sum_{i=1}^{p} \phi_i\, y_{t-i} + \varepsilon_t,\qquad \varepsilon_t \sim \text{i.i.d.}(0,\sigma^2).$$

Forecasts are **iterated**: $\hat y_{T+h|T} = \hat c + \sum_i \hat\phi_i \hat y_{T+h-i|T}$, with
$\hat y_{T+j|T}=y_{T+j}$ for $j\le 0$. The model is stationary if all roots of
$1-\phi_1 z-\dots-\phi_p z^p$ lie outside the unit circle; then the forecast converges to
$\mu = c/(1-\sum\phi_i)$. Bands use the MA($\infty$) weights $\psi_j$:
$\operatorname{Var}_h = \sigma^2\sum_{j=0}^{h-1}\psi_j^2$ (parameter uncertainty ignored).
Use the lag slider to see how $p$ changes the forecast; the table shows AIC and BIC
for model selection.
"""

    def params(self):
        return [
            Param("p", "Lags p", "int", 2, 1, 12, 1),
            Param("ic", "Select p by criterion (overrides slider)", "select", "none",
                  options=["none", "aic", "bic"]),
        ]

    def fit_forecast(self, y, X, h, p=2, ic="none", **_):
        from statsmodels.tsa.ar_model import AutoReg, ar_select_order

        y = y.dropna()
        v = y.to_numpy(float)
        if ic != "none":
            sel = ar_select_order(v, maxlag=12, ic=ic, trend="c")
            p = max(sel.ar_lags) if sel.ar_lags else 1
        res = AutoReg(v, lags=p, trend="c").fit()
        idx = future_index(y.index, h)
        mean = res.predict(start=len(v), end=len(v) + h - 1)
        phi = res.params[1:]
        psi = _ma_weights(phi, h)
        sd = np.sqrt(res.sigma2 * np.cumsum(psi**2))
        fitted = pd.Series(np.r_[np.full(p, np.nan), res.fittedvalues], y.index)
        roots = np.abs(res.roots)
        coef = pd.DataFrame({"coef": res.params, "std err": res.bse, "t": res.tvalues},
                            index=["const"] + [f"y(t-{i})" for i in range(1, p + 1)])
        diag = pd.DataFrame({"value": [p, res.aic, res.bic, np.sqrt(res.sigma2),
                                       roots.min(), len(v)]},
                            index=["p", "AIC", "BIC", "sigma", "min |root| (>1 = stationary)", "T"])
        return ForecastResult(pd.Series(mean, idx), normal_bands(mean, sd, idx), fitted,
                              tables={"Coefficients": coef, "Diagnostics": diag})


def _ma_weights(phi: np.ndarray, h: int) -> np.ndarray:
    """psi_0..psi_{h-1} of an AR(p) with coefficients phi."""
    psi = np.zeros(h)
    psi[0] = 1.0
    for j in range(1, h):
        psi[j] = sum(phi[i] * psi[j - 1 - i] for i in range(min(len(phi), j)))
    return psi


@register
class ARIMA(Model):
    key = "arima"
    name = "ARIMA(p,d,q)"
    family = "Time series"
    description = r"""
**ARIMA$(p,d,q)$** (Box-Jenkins), estimated by maximum likelihood (state space,
Kalman filter):

$$\phi(L)\,(1-L)^d\, y_t = c + \theta(L)\,\varepsilon_t,\quad
\phi(L)=1-\sum_{i=1}^{p}\phi_iL^i,\quad \theta(L)=1+\sum_{j=1}^{q}\theta_jL^j,$$

with $\varepsilon_t\sim\mathcal N(0,\sigma^2)$ and $L$ the lag operator. $d=1$ models a
unit root (shocks are permanent; $c$ is then a drift; $c=0$ when $d=2$); $d=0$
models a stationary series that returns to its mean. The MA part captures short-lived shocks with few parameters. Bands are the
Gaussian prediction intervals from the state-space model.
"""

    def params(self):
        return [
            Param("p", "AR order p", "int", 1, 0, 8, 1),
            Param("d", "Differences d", "int", 0, 0, 2, 1),
            Param("q", "MA order q", "int", 1, 0, 8, 1),
        ]

    def fit_forecast(self, y, X, h, p=1, d=0, q=1, **_):
        from statsmodels.tsa.statespace.sarimax import SARIMAX

        y = y.dropna()
        v = y.to_numpy(float)
        # SARIMAX applies the trend to the differenced series: "c" is a mean for
        # d = 0 and a drift for d = 1 ("t" would give a quadratic trend in levels).
        trend = "c" if d <= 1 else "n"
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = SARIMAX(v, order=(p, d, q), trend=trend).fit(disp=False)
        fc = res.get_forecast(h)
        idx = future_index(y.index, h)
        mean = fc.predicted_mean
        sd = np.sqrt(fc.var_pred_mean)
        fitted = pd.Series(res.fittedvalues, y.index)
        fitted.iloc[: max(p, d)] = np.nan
        coef = pd.DataFrame({"coef": res.params, "std err": res.bse},
                            index=res.model.param_names)
        diag = pd.DataFrame({"value": [res.aic, res.bic, res.llf, len(v)]},
                            index=["AIC", "BIC", "log-likelihood", "T"])
        return ForecastResult(pd.Series(mean, idx), normal_bands(mean, sd, idx), fitted,
                              tables={"Coefficients": coef, "Diagnostics": diag})


@register
class ETS(Model):
    key = "ets"
    name = "Exponential smoothing"
    family = "Time series"
    description = r"""
**Exponential smoothing (Holt, additive damped trend)**, the ETS(A,Ad,N) state-space model:

$$\begin{aligned}
y_t &= \ell_{t-1} + \phi b_{t-1} + \varepsilon_t\\
\ell_t &= \ell_{t-1} + \phi b_{t-1} + \alpha\varepsilon_t\\
b_t &= \phi b_{t-1} + \beta\varepsilon_t
\end{aligned}
\qquad \hat y_{T+h|T} = \ell_T + (\phi+\phi^2+\dots+\phi^h)\, b_T.$$

$\alpha,\beta,\phi$ are estimated by maximum likelihood. Without trend the model is
simple exponential smoothing, which equals an ARIMA(0,1,1). The damping $\phi<1$
stops the trend at long horizons.
"""

    def params(self):
        return [
            Param("trend", "Trend", "select", "damped", options=["none", "linear", "damped"]),
        ]

    def fit_forecast(self, y, X, h, trend="damped", **_):
        from statsmodels.tsa.exponential_smoothing.ets import ETSModel

        y = y.dropna()
        v = pd.Series(y.to_numpy(float))  # RangeIndex avoids date handling issues
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = ETSModel(v, error="add", trend=None if trend == "none" else "add",
                         damped_trend=(trend == "damped"))
            res = m.fit(disp=False)
        idx = future_index(y.index, h)
        pr = res.get_prediction(start=len(v), end=len(v) + h - 1)
        mean = np.asarray(pr.predicted_mean)
        sd = np.sqrt(np.asarray(pr.var_pred_mean))
        coef = pd.DataFrame({"value": np.asarray(res.params)}, index=res.param_names)
        return ForecastResult(pd.Series(mean, idx), normal_bands(mean, sd, idx),
                              pd.Series(np.asarray(res.fittedvalues), y.index),
                              tables={"Parameters": coef})
