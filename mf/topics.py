"""Build model inputs (y, X, ctx) from the topic configs in config/topics/*.yaml."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .data import store

TOPICS = Path(__file__).resolve().parents[1] / "config" / "topics"
PPY = {"Q": 4, "M": 12, "A": 1}


@lru_cache
def topic(name: str) -> dict:
    return yaml.safe_load((TOPICS / f"{name}.yaml").read_text())


def list_topics() -> list[str]:
    return sorted(p.stem for p in TOPICS.glob("*.yaml"))


def apply_transform(s: pd.Series, how: str, freq: str) -> pd.Series:
    k = PPY[freq]
    if how in (None, "level"):
        return s
    if how == "ann_growth":  # annualised period growth
        return ((s / s.shift(1)) ** k - 1) * 100
    if how == "yoy":
        return (s / s.shift(k) - 1) * 100
    if how == "pct":
        return (s / s.shift(1) - 1) * 100
    if how == "diff":
        return s.diff()
    if how == "log100":
        return 100 * np.log(s)
    if how in ("hp_gap", "hp_cycle"):
        from statsmodels.tsa.filters.hp_filter import hpfilter

        lam = {"Q": 1600, "M": 129600, "A": 100}[freq]
        x = s.dropna()
        x = 100 * np.log(x) if how == "hp_gap" else x
        cycle, _ = hpfilter(x, lamb=lam)
        return pd.Series(np.asarray(cycle), x.index)
    raise ValueError(f"unknown transform {how}")


COVID_WINDOW = {"Q": ("2020Q1", "2020Q4"), "M": ("2020-03", "2020-12")}


def covid_interpolate(s: pd.Series, freq: str) -> pd.Series:
    """Replace the 2020 pandemic observations by a linear interpolation.

    A simple way to stop a few extreme quarters from dominating the estimates
    (compare Carriero, Clark, Marcellino and Mertens, 2024, for a model-based way).
    """
    if s is None or freq not in COVID_WINDOW:
        return s
    a, b = (pd.Period(x, freq=freq) for x in COVID_WINDOW[freq])
    out = s.copy()
    mask = (out.index >= a) & (out.index <= b)
    if not mask.any() or out.index[-1] <= b:
        return s
    out[mask] = np.nan
    return out.interpolate(limit_area="inside")


def build_series(spec: dict, freq: str) -> pd.Series | None:
    """Turn a series spec into a PeriodIndex series at the topic frequency."""
    try:
        if "combine" in spec:
            parts = [build_series(s, freq) for s in spec["of"]]
            if spec["combine"] == "growth_product":
                out = ((1 + parts[0] / 100) * (1 + parts[1] / 100) - 1) * 100
            else:
                raise ValueError(spec["combine"])
        else:
            raw = store.load(spec["id"], spec.get("column"))
            if raw is None or raw.empty:
                raise KeyError(spec["id"])
            s = store.to_freq(raw, freq, spec.get("agg", "mean"))
            out = apply_transform(s, spec.get("transform"), freq)
        if "minus" in spec:
            out = out - build_series(spec["minus"], freq)
        for extra in spec.get("plus", []):
            out = out + build_series(extra, freq)
        if "scale" in spec:
            out = out * spec["scale"]
        return out.dropna()
    except (KeyError, ValueError, TypeError):
        if "fallback" in spec:
            return build_series(spec["fallback"], freq)
        return None


def series_ids(spec: dict) -> list[str]:
    """All catalog ids used by a spec (for the footnotes)."""
    ids = [spec["id"]] if "id" in spec else []
    for s in spec.get("of", []) + spec.get("plus", []):
        ids += series_ids(s)
    for k in ("minus", "fallback"):
        if k in spec:
            ids += series_ids(spec[k])
    return ids


def build_curve(spec: dict, freq: str) -> pd.DataFrame | None:
    cols = {}
    if "group" in spec:
        for sid, d in store.catalog().items():
            if d.get("group") == spec["group"]:
                s = store.load(sid)
                if s is not None:
                    cols[d["maturity"]] = store.to_freq(s, freq, "mean")
    else:
        df = store.load_frame(spec["id"])
        if df is None:
            return None
        for c in df.columns:
            try:
                m = float(str(c).rstrip("JYM"))
            except ValueError:
                continue
            cols[m] = store.to_freq(df[c].dropna(), freq, "mean")
    if not cols:
        return None
    out = pd.DataFrame(cols).sort_index(axis=1)
    return out.dropna(thresh=4)


def build_variable(topic_name: str, var_key: str, transform: str | None = None):
    """Return y, X, ctx, used catalog ids for one variable of a topic."""
    t = topic(topic_name)
    v = next(v for v in t["variables"] if v["key"] == var_key)
    freq = t["freq"]
    yspec = dict(v["y"])
    if transform:
        yspec["transform"] = transform
    y = build_series(yspec, freq)
    if y is not None:
        y.name = v["label"]
    ids = series_ids(v["y"])
    X = {}
    for role, spec in v.get("exog", {}).items():
        s = build_series(spec, freq)
        ids += series_ids(spec)
        if s is not None and len(s) > 8:
            X[role] = s
    X = pd.DataFrame(X) if X else None
    actual_until = t.get("actual_until")
    if actual_until and y is not None:
        y = y[y.index.year <= actual_until]
        if X is not None:
            X = X[X.index.year <= actual_until]
    if X is not None and y is not None:
        X = X.reindex(y.index)
    ctx = {}
    if "curve" in v:
        c = build_curve(v["curve"], freq)
        if c is not None:
            ctx["curve"] = c
            ids += [sid for sid, d in store.catalog().items()
                    if d.get("group") == v["curve"].get("group")] or [v["curve"].get("id")]
    if "overlay" in v:
        o = build_series(v["overlay"], freq)
        if o is not None:
            ctx["overlay"] = (v["overlay"].get("label", "overlay"), o)
            ids += series_ids(v["overlay"])
    return y, X, ctx, list(dict.fromkeys(i for i in ids if i))
