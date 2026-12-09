"""Common interface and registry for all forecasting models.

To add a model:
1. Create a subclass of ``Model`` in any module of ``mf.models``.
2. Decorate it with ``@register``.
3. Add its ``key`` to the ``models`` list of a variable in ``config/variables/*.yaml``.

The app reads ``params()`` to build the sensitivity controls (sliders, select
boxes) and shows ``description`` (Markdown + LaTeX) at the top of the model tab.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
import pandas as pd

REGISTRY: dict[str, type["Model"]] = {}

# Quantile levels used for all fan charts: 68% and 90% bands.
BAND_LEVELS = (0.05, 0.16, 0.84, 0.95)


def register(cls: type["Model"]) -> type["Model"]:
    """Class decorator: add the model to the global registry."""
    if cls.key in REGISTRY:
        raise ValueError(f"Duplicate model key: {cls.key}")
    REGISTRY[cls.key] = cls
    return cls


def get_model(key: str) -> "Model":
    return REGISTRY[key]()


@dataclass
class Param:
    """One sensitivity control. ``kind`` is int, float, select or bool."""

    name: str
    label: str
    kind: str
    default: Any
    min: float | None = None
    max: float | None = None
    step: float | None = None
    options: list | None = None
    help: str | None = None


@dataclass
class ForecastResult:
    """Output of ``Model.fit_forecast``.

    mean    -- point forecast, index = future periods
    bands   -- DataFrame with one column per quantile level in BAND_LEVELS
    fitted  -- in-sample fitted values (optional)
    tables  -- named DataFrames to show (coefficients, diagnostics ...)
    figures -- extra plotly figures (impulse responses ...)
    notes   -- short text lines shown under the chart
    """

    mean: pd.Series
    bands: pd.DataFrame | None = None
    fitted: pd.Series | None = None
    tables: dict[str, pd.DataFrame] = field(default_factory=dict)
    figures: dict[str, Any] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)


class Model:
    """Base class. Subclasses set the class attributes and implement fit_forecast."""

    key: str = ""
    name: str = ""
    family: str = ""  # Benchmark, Time series, Multivariate, Structural, Machine learning
    description: str = ""  # Markdown with LaTeX
    references: list[str] = []
    uses_exog: bool = False  # True if the model uses the other variables (X)

    def params(self) -> list[Param]:
        return []

    def default_params(self) -> dict:
        return {p.name: p.default for p in self.params()}

    def fit_forecast(
        self, y: pd.Series, X: pd.DataFrame | None, h: int, **kw
    ) -> ForecastResult:
        raise NotImplementedError


# --------------------------------------------------------------------------
# Helpers shared by models
# --------------------------------------------------------------------------

def future_index(index: pd.Index, h: int) -> pd.Index:
    """Return the next ``h`` periods after the last element of a PeriodIndex
    or DatetimeIndex."""
    if isinstance(index, pd.PeriodIndex):
        return pd.period_range(index[-1] + 1, periods=h, freq=index.freq)
    freq = pd.infer_freq(index) or "QS"
    return pd.date_range(index[-1], periods=h + 1, freq=freq)[1:]


def normal_bands(mean: np.ndarray, sd: np.ndarray, index) -> pd.DataFrame:
    """Gaussian bands for BAND_LEVELS."""
    from scipy.stats import norm

    return pd.DataFrame(
        {q: mean + norm.ppf(q) * sd for q in BAND_LEVELS}, index=index
    )


def sim_bands(paths: np.ndarray, index) -> pd.DataFrame:
    """Empirical bands from simulated paths (n_sims x h)."""
    return pd.DataFrame(
        {q: np.quantile(paths, q, axis=0) for q in BAND_LEVELS}, index=index
    )


def lag_matrix(s: pd.Series, p: int) -> pd.DataFrame:
    """Columns L1..Lp of a series."""
    return pd.concat({f"L{i}": s.shift(i) for i in range(1, p + 1)}, axis=1)


PostFn = Callable[[ForecastResult], ForecastResult]
