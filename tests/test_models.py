import numpy as np
import pandas as pd
import pytest

from mf.models import BAND_LEVELS, REGISTRY, get_model
from mf.models.fiscal import debt_path
from mf.models.multivariate import bvar_posterior, _lagged
from mf.models.univariate import _ma_weights
from mf.models.yield_curve import fit_ns_factors, ns_loadings

H = 8


def _check(res, h=H):
    assert len(res.mean) == h
    assert np.isfinite(res.mean.to_numpy()).all()
    if res.bands is not None:
        b = res.bands[list(BAND_LEVELS)].to_numpy()
        assert np.isfinite(b).all()
        assert (np.diff(b, axis=1) >= -1e-9).all(), "bands must be ordered"


@pytest.mark.parametrize("key", ["rw", "mean", "ar", "arima", "ets"])
def test_univariate_run(key, ar_data):
    y, _ = ar_data
    _check(get_model(key).fit_forecast(y, None, H))


@pytest.mark.parametrize("key", ["var", "bvar", "enet", "rf", "gbm", "qrf"])
def test_multivariate_run(key, ar_data):
    y, X = ar_data
    kw = {"n_sims": 100} if key == "bvar" else {}
    if key in ("rf", "qrf"):
        kw["n_estimators"] = 50
    _check(get_model(key).fit_forecast(y, X, H, **kw))


def test_ar_recovers_coefficients():
    rng = np.random.default_rng(3)
    v = np.zeros(600)
    for t in range(2, 600):
        v[t] = 0.5 + 0.6 * v[t - 1] - 0.2 * v[t - 2] + rng.standard_normal()
    y = pd.Series(v, pd.period_range("1900Q1", periods=600, freq="Q"))
    res = get_model("ar").fit_forecast(y, None, H, p=2)
    c = res.tables["Coefficients"]["coef"]
    assert abs(c.iloc[1] - 0.6) < 0.1 and abs(c.iloc[2] + 0.2) < 0.1


def test_ar_forecast_converges_to_mean(ar_data):
    y, _ = ar_data
    res = get_model("ar").fit_forecast(y, None, 60, p=2)
    c = res.tables["Coefficients"]["coef"].to_numpy()
    mu = c[0] / (1 - c[1:].sum())
    assert abs(res.mean.iloc[-1] - mu) < 1e-3


def test_ma_weights_ar1():
    psi = _ma_weights(np.array([0.5]), 5)
    np.testing.assert_allclose(psi, 0.5 ** np.arange(5))


def test_rw_is_last_value(ar_data):
    y, _ = ar_data
    res = get_model("rw").fit_forecast(y, None, H)
    assert np.allclose(res.mean, y.iloc[-1])


def test_bvar_loose_prior_equals_ols(ar_data):
    y, X = ar_data
    Y = pd.concat([y, X], axis=1).to_numpy()
    B, *_ = bvar_posterior(Y, 2, lambda1=1e4, lambda2=1.0, lambda3=0.0, delta=0.0)
    Z, Yt = _lagged(Y, 2)
    B_ols = np.linalg.lstsq(Z, Yt, rcond=None)[0]
    np.testing.assert_allclose(B, B_ols, atol=1e-4)


def test_bvar_tight_prior_equals_prior(ar_data):
    y, X = ar_data
    Y = pd.concat([y, X], axis=1).to_numpy()
    B, *_ = bvar_posterior(Y, 2, lambda1=1e-6, lambda2=1.0, lambda3=1.0, delta=1.0)
    # own first lag -> 1, others -> 0
    assert abs(B[1, 0] - 1) < 1e-3 and abs(B[2, 1] - 1) < 1e-3
    assert abs(B[2, 0]) < 1e-3 and abs(B[3, 0]) < 1e-3


def test_var_matches_statsmodels_ols(ar_data):
    y, X = ar_data
    res = get_model("var").fit_forecast(y, X, H, p=2)
    Y = pd.concat([y, X], axis=1).to_numpy()
    Z, Yt = _lagged(Y, 2)
    b = np.linalg.lstsq(Z, Yt, rcond=None)[0][:, 0]
    np.testing.assert_allclose(res.tables["Target equation"].iloc[:, 0].to_numpy(), b, atol=1e-8)


def test_ns_exact_recovery():
    tau = np.array([0.25, 0.5, 1, 2, 3, 5, 7, 10, 20, 30])
    beta = np.array([4.0, -2.0, 1.5])
    lam = 0.73
    idx = pd.period_range("2020Q1", periods=3, freq="Q")
    curve = pd.DataFrame([ns_loadings(tau, lam) @ beta] * 3, idx, tau)
    F = fit_ns_factors(curve, lam)
    np.testing.assert_allclose(F.iloc[0].to_numpy(), beta, atol=1e-10)


def test_dns_runs():
    tau = np.array([0.25, 1, 2, 5, 10, 30])
    rng = np.random.default_rng(0)
    T = 80
    f = np.cumsum(rng.standard_normal((T, 3)) * 0.2, axis=0) + [4, -1, 0]
    idx = pd.period_range("2000Q1", periods=T, freq="Q")
    curve = pd.DataFrame(f @ ns_loadings(tau, 0.73).T, idx, tau)
    y = curve[10.0]
    for dyn in ["AR(1) each", "VAR(1)", "Random walk"]:
        _check(get_model("dns").fit_forecast(y, None, H, dynamics=dyn, ctx={"curve": curve}))


def test_debt_path_identity():
    # i == g and pb == 0: debt constant
    p = debt_path(100.0, np.full(5, 3.0), np.full(5, 3.0), np.zeros(5))
    np.testing.assert_allclose(p, 100.0)
    # one step by hand
    p = debt_path(100.0, np.array([4.0]), np.array([2.0]), np.array([1.0]))
    assert abs(p[0] - (100 * 1.04 / 1.02 - 1)) < 1e-12


def test_debt_model_runs():
    idx = pd.period_range("2000", periods=25, freq="Y")
    rng = np.random.default_rng(0)
    d = pd.Series(80 + np.cumsum(rng.standard_normal(25)), idx)
    X = pd.DataFrame({"pb": rng.normal(0, 1, 25), "interest": rng.normal(2.5, .2, 25),
                      "g_nom": rng.normal(3.5, 1, 25)}, idx)
    _check(get_model("debt").fit_forecast(d, X, 10), 10)


def test_taylor_rule_formula():
    idx = pd.period_range("2000Q1", periods=40, freq="Q")
    i = pd.Series(3.0, idx)
    X = pd.DataFrame({"inflation": 2.0, "gap": 0.0}, idx)
    res = get_model("taylor").fit_forecast(i + np.linspace(0, .1, 40), X + np.linspace(0, .01, 40)[:, None], 4,
                                           r_star=1.0, pi_star=2.0, a_pi=0.5, a_y=0.5, rho=0.0)
    # notional = r* + pi + 0.5(pi - 2) + 0.5 gap at the first date = 1 + 2 = 3
    assert abs(res.fitted.iloc[0] - 3.0) < 1e-9


def test_structural_run(ar_data):
    y, X = ar_data
    Xr = pd.DataFrame({"slack": X["x"], "inflation": y.shift(1).bfill(), "gap": X["x"], "fci": X["x"]})
    for key in ["phillips", "taylor", "reaction", "gar"]:
        kw = {"sample_start": 1960} if key in ("phillips", "reaction", "gar") else {}
        _check(get_model(key).fit_forecast(y, Xr, H, **kw))


def test_registry_has_descriptions():
    for k, cls in REGISTRY.items():
        assert cls.description.strip(), k
        assert cls.name, k


def test_descriptions_render_as_latex():
    """A line inside $$...$$ must not start with + or - (Markdown would make a list)."""
    import re

    for k, cls in REGISTRY.items():
        for blk in re.findall(r"\$\$(.*?)\$\$", cls.description, re.S):
            for ln in blk.split("\n")[1:]:
                assert not re.match(r"\s*([+\-*>#]|\d+\.)\s", ln), (k, ln)


def test_arima_d1_drift_is_linear():
    """With d = 1 the constant is a drift: forecast increments are constant,
    not growing (SARIMAX trend 't' would give a quadratic trend)."""
    rng = np.random.default_rng(1)
    idx = pd.period_range("1950Q1", periods=300, freq="Q")
    y = pd.Series(np.cumsum(0.5 + rng.standard_normal(300)), idx)
    m = get_model("arima").fit_forecast(y, None, 40, p=0, d=1, q=0).mean.to_numpy()
    steps = np.diff(m)
    assert abs(steps[-1] - steps[0]) < 1e-6
    assert 0.3 < steps[0] < 0.7


def test_taylor_bands_do_not_depend_on_horizon(ar_data):
    y, X = ar_data
    Xr = pd.DataFrame({"inflation": y.shift(1).bfill(), "gap": X["x"]})
    b4 = get_model("taylor").fit_forecast(y, Xr, 4).bands
    b12 = get_model("taylor").fit_forecast(y, Xr, 12).bands
    np.testing.assert_allclose(b4.to_numpy(), b12.iloc[:4].to_numpy())


def test_backtest_horizons_count_from_origin():
    """A model whose sample ends before the origin (exog ends earlier) must not
    get its 'h = 1' error from an in-sample period."""
    from mf.evaluation import backtest

    idx = pd.period_range("1990Q1", periods=60, freq="Q")
    y = pd.Series(np.arange(60.0), idx)
    X = pd.DataFrame({"x": np.random.default_rng(0).standard_normal(60)}, idx)
    X.iloc[-7:] = np.nan  # exog ends before every origin (last 4 origins: idx[-7..-4])
    e = backtest("var", y, X, 3, n_origins=4, params={"p": 1})
    # var sample ends at or before T-1: its 3-step forecast never reaches T+3
    e_rw = backtest("rw", y, None, 3, n_origins=4)
    assert len(e) == 4 and list(e.columns) == [1, 2, 3]
    assert e[3].isna().all() and e.iloc[0, :2].notna().all()
    np.testing.assert_allclose(e_rw[1], 1.0)  # rw: y_{T+1} - y_T


def test_dm_hac_variance_uses_full_T():
    from mf.evaluation import diebold_mariano

    rng = np.random.default_rng(0)
    e1, e2 = pd.Series(rng.standard_normal(50)), pd.Series(rng.standard_normal(50))
    d = (e1**2 - e2**2).to_numpy()
    T, dbar = len(d), d.mean()
    g1 = np.sum((d[1:] - dbar) * (d[:-1] - dbar)) / T
    var = (np.var(d) + 2 * g1) / T
    stat = dbar / np.sqrt(var) * np.sqrt((T + 1 - 4 + 2 / T) / T)
    assert abs(diebold_mariano(e1, e2, 2)[0] - stat) < 1e-10
