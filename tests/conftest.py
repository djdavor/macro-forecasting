import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def ar_data():
    """AR(2) process y_t = 0.5 + 0.6 y_{t-1} - 0.2 y_{t-2} + e, plus a related x."""
    rng = np.random.default_rng(1)
    T = 240
    y = np.zeros(T)
    x = np.zeros(T)
    for t in range(2, T):
        x[t] = 0.7 * x[t - 1] + rng.standard_normal()
        y[t] = 0.5 + 0.6 * y[t - 1] - 0.2 * y[t - 2] + 0.3 * x[t - 1] + rng.standard_normal() * 0.5
    idx = pd.period_range("1966Q1", periods=T, freq="Q")
    return pd.Series(y, idx, name="y"), pd.DataFrame({"x": x}, idx)
