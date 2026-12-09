"""Vector autoregressions: classical VAR (OLS) and Bayesian VAR (Minnesota prior)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .base import (
    ForecastResult,
    Model,
    Param,
    future_index,
    normal_bands,
    register,
    sim_bands,
)


def _system(y: pd.Series, X: pd.DataFrame | None) -> pd.DataFrame:
    if X is None or X.empty:
        raise ValueError("This model needs at least one other variable.")
    df = pd.concat([y.rename(y.name or "target"), X], axis=1).dropna()
    return df


def _lagged(Y: np.ndarray, p: int):
    """Regressor matrix [1, y_{t-1}', ..., y_{t-p}'] and target matrix."""
    T, n = Y.shape
    Z = np.ones((T - p, 1 + n * p))
    for i in range(1, p + 1):
        Z[:, 1 + (i - 1) * n: 1 + i * n] = Y[p - i: T - i]
    return Z, Y[p:]


def _iterate(B: np.ndarray, Y: np.ndarray, p: int, h: int, shocks=None) -> np.ndarray:
    """Iterate y_t = B' z_t forward. B is (1+n*p) x n. shocks is h x n or None."""
    n = Y.shape[1]
    hist = list(Y[-p:])
    out = np.zeros((h, n))
    for s in range(h):
        z = np.r_[1.0, np.concatenate([hist[-i] for i in range(1, p + 1)])]
        yn = z @ B
        if shocks is not None:
            yn = yn + shocks[s]
        out[s] = yn
        hist.append(yn)
    return out


def _irf_figure(irf: np.ndarray, names: list[str], shock: int, title: str):
    """irf: (h+1) x n x n array, response[i] to shock[j]."""
    n = len(names)
    fig = make_subplots(rows=1, cols=n, subplot_titles=[f"{v}" for v in names])
    for i in range(n):
        fig.add_trace(go.Scatter(y=irf[:, i, shock], mode="lines", showlegend=False),
                      row=1, col=i + 1)
        fig.add_hline(y=0, line_width=1, line_color="grey", row=1, col=i + 1)
    fig.update_layout(title=title, height=300, margin=dict(t=60, b=20))
    return fig


@register
class VAR(Model):
    key = "var"
    name = "VAR(p)"
    family = "Multivariate"
    uses_exog = True
    description = r"""
**Vector autoregression** (Sims, 1980). For the vector $\mathbf y_t\in\mathbb R^n$
(target plus the selected other variables):

$$\mathbf y_t = \mathbf c + \sum_{i=1}^{p} A_i\,\mathbf y_{t-i} + \mathbf u_t,\qquad
\mathbf u_t\sim\mathcal N(\mathbf 0,\Sigma_u).$$

Each equation is estimated by OLS (this is efficient because all equations have the
same regressors). Forecasts are iterated. The forecast error covariance at horizon $h$
is $\sum_{j=0}^{h-1}\Phi_j\Sigma_u\Phi_j'$ with $\Phi_j$ the MA weights. The
**impulse responses** use a Cholesky decomposition $\Sigma_u = PP'$: the order of the
variables is the identification assumption (the first variable does not react to the
others in the same quarter). The number of parameters is $n(1+np)$, so a VAR
overfits quickly: compare with the Bayesian VAR.
"""
    references = ["Sims, C. (1980). Macroeconomics and reality. Econometrica 48(1)."]

    def params(self):
        return [
            Param("p", "Lags p", "int", 2, 1, 8, 1),
            Param("irf_h", "Impulse response horizon", "int", 16, 4, 40, 4),
        ]

    def fit_forecast(self, y, X, h, p=2, irf_h=16, **_):
        from statsmodels.tsa.api import VAR as SMVAR

        df = _system(y, X)
        names = list(df.columns)
        res = SMVAR(df.to_numpy(float)).fit(p)
        idx = future_index(df.index, h)
        mean, lo, hi = res.forecast_interval(df.to_numpy(float)[-p:], h, alpha=0.32)
        mse = res.forecast_cov(h)
        sd = np.sqrt(mse[:, 0, 0])
        fitted = pd.Series(np.r_[np.full(p, np.nan), res.fittedvalues[:, 0]], df.index)
        irf = res.irf(irf_h).orth_irfs
        figs = {f"Response to a 1-s.d. shock in {v}": _irf_figure(
            irf, names, j, f"Orthogonalised impulse responses: shock to {v}")
            for j, v in enumerate(names)}
        coef = pd.DataFrame(res.params[:, 0], index=["const"] + [
            f"{v}(t-{i})" for i in range(1, p + 1) for v in names], columns=[names[0]])
        stab = np.abs(np.linalg.eigvals(_companion(res.params[1:].T, len(names), p))).max()
        diag = pd.DataFrame({"value": [p, res.aic, res.bic, stab, len(df)]},
                            index=["p", "AIC", "BIC", "max |eigenvalue| (<1 = stable)", "T"])
        others = pd.DataFrame(mean[:, 1:], index=idx, columns=names[1:])
        return ForecastResult(
            pd.Series(mean[:, 0], idx), normal_bands(mean[:, 0], sd, idx), fitted,
            tables={"Target equation": coef, "Diagnostics": diag,
                    "Forecasts of the other variables": others},
            figures=figs)


def _companion(A: np.ndarray, n: int, p: int) -> np.ndarray:
    """A is n x (n*p) = [A_1 ... A_p]."""
    C = np.zeros((n * p, n * p))
    C[:n] = A
    if p > 1:
        C[n:, :-n] = np.eye(n * (p - 1))
    return C


@register
class BVAR(Model):
    key = "bvar"
    name = "Bayesian VAR (Minnesota)"
    family = "Multivariate"
    uses_exog = True
    description = r"""
**Bayesian VAR with a Minnesota prior** (Litterman, 1986; Bańbura, Giannone and
Reichlin, 2010). Same model as the VAR, but the coefficients get a Gaussian prior that
shrinks each equation towards a simple benchmark:

$$\mathbb E[(A_i)_{jk}] = \begin{cases}\delta_j & i=1,\ j=k\\ 0 & \text{otherwise}\end{cases},\qquad
\operatorname{Var}[(A_i)_{jk}] = \begin{cases}\left(\dfrac{\lambda_1}{i^{\lambda_3}}\right)^2 & j=k\\[2mm]
\left(\dfrac{\lambda_1\lambda_2\,\sigma_j}{i^{\lambda_3}\,\sigma_k}\right)^2 & j\neq k\end{cases}$$

$\delta_j=1$ is a random-walk prior (levels), $\delta_j=0$ is a white-noise prior
(growth rates). $\lambda_1$ is the overall tightness: $\lambda_1\to 0$ gives the prior
benchmark, $\lambda_1\to\infty$ gives OLS. $\lambda_2<1$ shrinks the other variables
more than own lags; $\lambda_3$ shrinks distant lags more. $\sigma_j$ are residual
standard deviations of univariate AR($p$) models. With a fixed diagonal $\Sigma$,
equation $j$ has the posterior

$$\beta_j\mid y \sim \mathcal N\!\left(\bar V_j\big(V_j^{-1}\beta_{0j} + \sigma_j^{-2}Z'y_j\big),\ \bar V_j\right),
\qquad \bar V_j = \big(V_j^{-1}+\sigma_j^{-2}Z'Z\big)^{-1}.$$

Fan charts come from simulation: draw $\beta$ from the posterior and shocks from
$\mathcal N(0,\hat\Sigma_u)$, then iterate. Shrinkage lets you use more lags and
variables without overfitting.
"""
    references = [
        "Litterman, R. (1986). Forecasting with Bayesian vector autoregressions: five years of experience. JBES 4(1).",
        "Bańbura, M., Giannone, D. and Reichlin, L. (2010). Large Bayesian vector auto regressions. JAE 25(1).",
    ]

    def params(self):
        return [
            Param("p", "Lags p", "int", 4, 1, 12, 1),
            Param("lambda1", "Overall tightness λ1", "float", 0.2, 0.01, 2.0, 0.01),
            Param("lambda2", "Cross-variable tightness λ2", "float", 0.5, 0.05, 1.0, 0.05),
            Param("lambda3", "Lag decay λ3", "float", 1.0, 0.0, 3.0, 0.25),
            Param("prior_mean", "Prior mean of own first lag δ", "select", "0 (white noise)",
                  options=["0 (white noise)", "1 (random walk)", "0.8 (persistent)"]),
            Param("n_sims", "Simulations", "int", 500, 100, 3000, 100),
        ]

    def fit_forecast(self, y, X, h, p=4, lambda1=0.2, lambda2=0.5, lambda3=1.0,
                     prior_mean="0 (white noise)", n_sims=500, seed=0, **_):
        df = _system(y, X)
        names = list(df.columns)
        Y = df.to_numpy(float)
        n = Y.shape[1]
        delta = float(prior_mean.split()[0])
        B, Vbar, sigma, U = bvar_posterior(Y, p, lambda1, lambda2, lambda3, delta)
        Sigma_u = np.cov(U.T, ddof=1 + n * p) if U.shape[0] > n * p + 1 else np.cov(U.T)
        idx = future_index(df.index, h)
        mean = _iterate(B, Y, p, h)
        rng = np.random.default_rng(seed)
        L = np.linalg.cholesky(Sigma_u + 1e-12 * np.eye(n))
        paths = np.zeros((n_sims, h))
        for s in range(n_sims):
            Bd = np.column_stack([
                rng.multivariate_normal(B[:, j], Vbar[j]) for j in range(n)])
            shocks = rng.standard_normal((h, n)) @ L.T
            paths[s] = _iterate(Bd, Y, p, h, shocks)[:, 0]
        Z, _ = _lagged(Y, p)
        fitted = pd.Series(np.r_[np.full(p, np.nan), Z @ B[:, 0]], df.index)
        coef = pd.DataFrame({"posterior mean": B[:, 0],
                             "posterior s.d.": np.sqrt(np.diag(Vbar[0]))},
                            index=["const"] + [f"{v}(t-{i})" for i in range(1, p + 1) for v in names])
        others = pd.DataFrame(mean[:, 1:], index=idx, columns=names[1:])
        return ForecastResult(pd.Series(mean[:, 0], idx), sim_bands(paths, idx), fitted,
                              tables={"Target equation": coef,
                                      "Forecasts of the other variables": others},
                              notes=[f"AR residual s.d. used in the prior: "
                                     + ", ".join(f"{v}={s:.2f}" for v, s in zip(names, sigma))])


def bvar_posterior(Y: np.ndarray, p: int, lambda1: float, lambda2: float,
                   lambda3: float, delta: float):
    """Equation-by-equation Minnesota posterior with fixed residual variances.

    Returns B (k x n posterior means), list of k x k posterior covariances,
    the AR sigmas and the posterior-mean residuals.
    """
    from statsmodels.tsa.ar_model import AutoReg

    T, n = Y.shape
    Z, Yt = _lagged(Y, p)
    k = Z.shape[1]
    sigma = np.array([np.sqrt(AutoReg(Y[:, j], lags=p, trend="c").fit().sigma2)
                      for j in range(n)])
    B = np.zeros((k, n))
    Vbar = []
    for j in range(n):
        b0 = np.zeros(k)
        v0 = np.zeros(k)
        v0[0] = 1e6  # flat prior on the constant
        for i in range(1, p + 1):
            for m in range(n):
                pos = 1 + (i - 1) * n + m
                if m == j:
                    v0[pos] = (lambda1 / i**lambda3) ** 2
                    if i == 1:
                        b0[pos] = delta
                else:
                    v0[pos] = (lambda1 * lambda2 * sigma[j] / (i**lambda3 * sigma[m])) ** 2
        V0inv = np.diag(1.0 / v0)
        Vb = np.linalg.inv(V0inv + Z.T @ Z / sigma[j] ** 2)
        Vb = (Vb + Vb.T) / 2
        B[:, j] = Vb @ (V0inv @ b0 + Z.T @ Yt[:, j] / sigma[j] ** 2)
        Vbar.append(Vb)
    U = Yt - Z @ B
    return B, Vbar, sigma, U
