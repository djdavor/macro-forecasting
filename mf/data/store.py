"""Local data snapshot: download (fetch_all) and read (load, quarterly ...).

Each catalog entry is stored as data/snapshot/<id>.parquet (always a DataFrame;
single series have one column 'value'). data/snapshot/_meta.json keeps the time
of download and errors.
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
SNAP = ROOT / "data" / "snapshot"
CATALOG = ROOT / "config" / "catalog.yaml"


@lru_cache
def catalog() -> dict[str, dict]:
    return {d["id"]: d for d in yaml.safe_load(CATALOG.read_text())}


def meta() -> dict:
    p = SNAP / "_meta.json"
    return json.loads(p.read_text()) if p.exists() else {}


def fetch_one(sid: str) -> pd.DataFrame:
    from .sources import SOURCES

    spec = catalog()[sid]
    obj = SOURCES[spec["source"]](spec)
    df = obj.to_frame("value") if isinstance(obj, pd.Series) else obj
    df.index.name = "date"
    df.columns = [str(c) for c in df.columns]
    return df


def fetch_all(ids: list[str] | None = None, verbose: bool = True) -> dict:
    SNAP.mkdir(parents=True, exist_ok=True)
    m = meta()
    m.setdefault("series", {})
    ids = ids or list(catalog())
    for sid in ids:
        t0 = time.time()
        try:
            df = fetch_one(sid)
            df.to_parquet(SNAP / f"{sid}.parquet")
            last = str(df.dropna(how="all").index.max().date()) if len(df) else None
            m["series"][sid] = {"ok": True, "rows": len(df), "cols": df.shape[1], "last": last,
                                "fetched": datetime.now(timezone.utc).isoformat(timespec="seconds")}
            msg = f"OK   {sid:22s} rows={len(df):6d} cols={df.shape[1]:3d} last={last}"
        except Exception as e:  # noqa: BLE001
            m["series"].setdefault(sid, {})
            m["series"][sid].update({"ok": False, "error": repr(e)[:300]})
            msg = f"FAIL {sid:22s} {repr(e)[:150]}"
        if verbose:
            print(f"{msg}  ({time.time() - t0:.1f}s)", flush=True)
    m["updated"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    (SNAP / "_meta.json").write_text(json.dumps(m, indent=1, sort_keys=True))
    load_frame.cache_clear()
    return m


@lru_cache(maxsize=256)
def load_frame(sid: str) -> pd.DataFrame | None:
    p = SNAP / f"{sid}.parquet"
    if not p.exists():
        return None
    df = pd.read_parquet(p)
    df.index = pd.DatetimeIndex(df.index)
    return df


def load(sid: str, column: str | None = None) -> pd.Series | None:
    """Load one series (raw frequency). For wide datasets pass the column."""
    df = load_frame(sid)
    if df is None:
        return None
    if column is None:
        if df.shape[1] != 1:
            raise ValueError(f"{sid} has columns {list(df.columns)[:10]}...; pass column=")
        column = df.columns[0]
    if column not in df.columns:
        return None
    s = df[column].dropna()
    s.name = sid if column == "value" else f"{sid}:{column}"
    return s


def to_freq(s: pd.Series, freq: str = "Q", how: str = "mean", min_coverage: float = 0.7) -> pd.Series:
    """Aggregate to Q, M or A and return a PeriodIndex series.

    The last period is dropped when the data cover less than ``min_coverage``
    of it (for example a quarter with only one month of data): a partial
    average is not comparable with full periods.
    """
    if s is None or s.empty:
        return s
    freq = {"A": "Y"}.get(freq, freq)  # pandas >= 2.2 uses 'Y' for annual
    p = s.index.to_period(freq)
    g = s.groupby(p)
    out = {"mean": g.mean, "last": g.last, "sum": g.sum}[how]()
    out.index = pd.PeriodIndex(out.index, freq=freq)
    if len(s) > 2 and len(out) > 1:
        step = pd.Series(s.index).diff().median()
        last = out.index[-1]
        covered = (s.index[-1] + step - last.start_time) / (last.end_time - last.start_time)
        if covered < min_coverage:
            out = out.iloc[:-1]
    return out


def available(sid: str) -> bool:
    return (SNAP / f"{sid}.parquet").exists()
