"""Pseudo out-of-sample evaluation (rolling origin, expanding window)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .models import get_model
from .models.base import future_index


def backtest(model_key: str, y: pd.Series, X: pd.DataFrame | None, h: int,
             n_origins: int = 20, params: dict | None = None, ctx: dict | None = None,
             step: int = 1) -> pd.DataFrame:
    """Return a DataFrame of forecast errors: rows = origins, columns = horizons 1..h.

    At each origin T, the model sees only data up to T (expanding window).
    The ctx (e.g. yield curve) is also cut at T. Data revisions are ignored:
    we use the latest vintage, so results are slightly optimistic.
    """
    params = params or {}
    y = y.dropna()
    m = get_model(model_key)
    origins = y.index[-(n_origins * step + h): -h: step] if n_origins else []
    rows = {}
    for T in origins:
        ys = y.loc[:T]
        Xs = X.loc[:T] if X is not None else None
        cs = {k: v.loc[:T] for k, v in (ctx or {}).items()}
        try:
            res = m.fit_forecast(ys, Xs, h, ctx=cs, **params)
        except Exception:  # noqa: BLE001 - a failed origin is skipped
            continue
        # Horizons count from the origin T. A model whose sample ends before T
        # (exogenous data end earlier) forecasts from an earlier date: align on
        # dates so that column h is always the error for period T + h.
        fut = future_index(ys.index, h)
        rows[T] = (y.reindex(fut) - res.mean.reindex(fut)).to_numpy()
    return pd.DataFrame(rows, index=range(1, h + 1)).T


def rmse_table(errors: dict[str, pd.DataFrame], benchmark: str | None = None) -> pd.DataFrame:
    """RMSE by model and horizon; optional ratio to a benchmark model."""
    tab = pd.DataFrame({k: np.sqrt((e**2).mean()) for k, e in errors.items()}).T
    tab.columns = [f"h={c}" for c in tab.columns]
    if benchmark and benchmark in tab.index:
        rel = tab / tab.loc[benchmark]
        rel.index = [f"{i} / {benchmark}" for i in rel.index]
        return tab, rel
    return tab, None


def diebold_mariano(e1: pd.Series, e2: pd.Series, h: int = 1) -> tuple[float, float]:
    """DM test of equal squared-error loss, HAC variance with h-1 lags,
    Harvey-Leybourne-Newbold small-sample correction. Returns (stat, p-value)."""
    from scipy.stats import t as tdist

    d = (e1**2 - e2**2).dropna().to_numpy()
    T = len(d)
    if T < 5:
        return np.nan, np.nan
    dbar = d.mean()
    gam = [np.sum((d[k:] - dbar) * (d[: T - k] - dbar)) / T for k in range(h)]
    var = (gam[0] + 2 * sum(gam[1:])) / T
    if var <= 0:
        return np.nan, np.nan
    stat = dbar / np.sqrt(var)
    stat *= np.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T)
    p = 2 * (1 - tdist.cdf(abs(stat), df=T - 1))
    return float(stat), float(p)
