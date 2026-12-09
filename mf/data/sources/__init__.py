"""Connectors to public statistical APIs.

Each connector is a function ``fetch(spec: dict) -> pd.Series | pd.DataFrame``
registered in ``SOURCES``. ``spec`` is one entry of ``config/catalog.yaml``.
To add a provider: write a function, decorate it with ``@source("name")``,
and use ``source: name`` in the catalog.
"""
from __future__ import annotations

import io
import json
from typing import Callable

import pandas as pd
import requests

SOURCES: dict[str, Callable] = {}
TIMEOUT = 60


def source(name: str):
    def deco(fn):
        SOURCES[name] = fn
        return fn
    return deco


_LAST_CALL: dict[str, float] = {}


def _get(url: str, params=None, min_interval: float = 0.0, retries: int = 5, **kw) -> requests.Response:
    """GET with per-host throttling and exponential back-off on 429/5xx."""
    import time
    from urllib.parse import urlparse

    host = urlparse(url).netloc
    for attempt in range(retries + 1):
        wait = _LAST_CALL.get(host, 0) + min_interval - time.time()
        if wait > 0:
            time.sleep(wait)
        _LAST_CALL[host] = time.time()
        # imf.org and FRED reject or stall on custom User-Agent strings:
        # use the requests default everywhere
        headers = {}
        try:
            r = requests.get(url, params=params, headers=headers, timeout=TIMEOUT)
        except (requests.ConnectionError, requests.Timeout):
            if attempt >= retries:
                raise
            time.sleep(min(30, 2 * 2**attempt))
            continue
        if r.status_code in (429, 500, 502, 503, 504) and attempt < retries:
            time.sleep(min(60, 3 * 2**attempt))
            continue
        r.raise_for_status()
        return r
    raise RuntimeError("unreachable")


def parse_period(s: pd.Series) -> pd.DatetimeIndex:
    """Parse SDMX/ISO periods: 2024, 2024-Q1, 2024Q1, 2024-01, 2024-M01, 2024-01-15, 2024-W05."""
    s = s.astype(str).str.strip()
    out = pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns]")
    q = s.str.match(r"^\d{4}-?Q[1-4]$")
    out[q] = pd.PeriodIndex(s[q].str.replace("-", ""), freq="Q").to_timestamp()
    m = s.str.match(r"^\d{4}-M\d{2}$")
    out[m] = pd.to_datetime(s[m].str.replace("-M", "-"), format="%Y-%m")
    y = s.str.match(r"^\d{4}$")
    out[y] = pd.to_datetime(s[y], format="%Y")
    w = s.str.match(r"^\d{4}-W\d{2}$")
    if w.any():
        out[w] = pd.to_datetime(s[w] + "-1", format="%G-W%V-%u")
    rest = out.isna()
    out[rest] = pd.to_datetime(s[rest], errors="coerce", format="ISO8601")
    return pd.DatetimeIndex(out)


# ---------------------------------------------------------------------------
@source("fred")
def fred(spec: dict) -> pd.Series:
    """FRED graph CSV (no API key needed)."""
    r = _get("https://fred.stlouisfed.org/graph/fredgraph.csv", {"id": spec["key"]})
    df = pd.read_csv(io.StringIO(r.text), na_values=["."])
    s = pd.Series(pd.to_numeric(df.iloc[:, 1], errors="coerce").to_numpy(),
                  index=pd.to_datetime(df.iloc[:, 0]))
    return s.dropna()


@source("ecb")
def ecb(spec: dict) -> pd.Series:
    """ECB Data Portal SDMX REST API, key like 'ICP/M.U2.N.000000.4.ANR'."""
    out = None
    # 'splice' = older keys used for dates before the main key starts
    # (e.g. the ECB ICP dataset was replaced by HICP in February 2026)
    for full in [spec["key"]] + spec.get("splice", []):
        flow, key = full.split("/", 1)
        try:
            df = _ecb_frame(flow, key)
        except Exception:  # noqa: BLE001
            if full == spec["key"] and not spec.get("splice"):
                raise
            continue
        if df["KEY"].nunique() > 1:
            raise ValueError(f"key matches {df['KEY'].nunique()} series; use source ecb_multi")
        s = pd.Series(pd.to_numeric(df["OBS_VALUE"], errors="coerce").to_numpy(),
                      index=parse_period(df["TIME_PERIOD"])).dropna().sort_index()
        out = s if out is None else out.combine_first(s)
    if out is None:
        raise ValueError("no data for any key")
    return out


ECB_INTERVAL = 3.0  # seconds between ECB calls: the ECB API returns 503 when called too fast


def _ecb_frame(flow: str, key: str, detail: str = "dataonly") -> pd.DataFrame:
    r = _get(f"https://data-api.ecb.europa.eu/service/data/{flow}/{key}",
             {"format": "csvdata", "detail": detail}, min_interval=ECB_INTERVAL)
    df = pd.read_csv(io.StringIO(r.text))
    if df.empty:
        raise ValueError("empty response")
    return df


@source("ecb_multi")
def ecb_multi(spec: dict) -> pd.DataFrame:
    """ECB key with a wildcard; returns wide DataFrame, one column per series KEY.
    Column names are shortened to the key parts that differ between series."""
    flow, key = spec["key"].split("/", 1)
    df = _ecb_frame(flow, key)
    df["date"] = parse_period(df["TIME_PERIOD"])
    df["OBS_VALUE"] = pd.to_numeric(df["OBS_VALUE"], errors="coerce")
    parts = df["KEY"].str.split(".", expand=True)
    vary = [c for c in parts.columns if parts[c].nunique() > 1]
    df["name"] = parts[vary].agg(".".join, axis=1) if vary else df["KEY"]
    return df.pivot_table(index="date", columns="name", values="OBS_VALUE").sort_index()


def jsonstat_to_frame(js: dict) -> pd.DataFrame:
    """Eurostat JSON-stat 2.0 response -> long DataFrame with one column per dimension."""
    ids = js["id"]
    sizes = js["size"]
    dims = js["dimension"]
    labels = []
    for d in ids:
        cat = dims[d]["category"]["index"]
        order = sorted(cat, key=cat.get) if isinstance(cat, dict) else cat
        labels.append(order)
    vals = js["value"]
    items = vals.items() if isinstance(vals, dict) else enumerate(vals)
    rows = []
    for k, v in items:
        if v is None:
            continue
        k = int(k)
        pos = []
        for sz in reversed(sizes):
            pos.append(k % sz)
            k //= sz
        pos.reverse()
        rows.append([labels[i][p] for i, p in enumerate(pos)] + [v])
    return pd.DataFrame(rows, columns=ids + ["value"])


@source("eurostat")
def eurostat(spec: dict) -> pd.DataFrame | pd.Series:
    """Eurostat dissemination API. spec: key = dataset code, filters = dict.
    Returns a Series if only time varies, else a wide DataFrame (columns = geo)."""
    params = [("format", "JSON"), ("lang", "EN")]
    for k, v in spec.get("filters", {}).items():
        for x in (v if isinstance(v, list) else [v]):
            params.append((k, x))
    r = _get(f"https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/{spec['key']}", params)
    df = jsonstat_to_frame(r.json())
    df["date"] = parse_period(df["time"])
    vary = [c for c in df.columns if c not in ("time", "date", "value") and df[c].nunique() > 1]
    if not vary:
        return df.set_index("date")["value"].sort_index()
    out = df.pivot_table(index="date", columns=vary, values="value").sort_index()
    if isinstance(out.columns, pd.MultiIndex):
        out.columns = ["|".join(map(str, c)) for c in out.columns]
    return out


@source("snb")
def snb(spec: dict) -> pd.DataFrame | pd.Series:
    """SNB data portal cube CSV. spec: key = cube id, select = {dim col: value}.
    The CSV has a few header lines, then 'Date;D0;...;Value'."""
    r = _get(f"https://data.snb.ch/api/cube/{spec['key']}/data/csv/en")
    lines = r.text.splitlines()
    start = next(i for i, ln in enumerate(lines) if ln.replace('"', "").startswith("Date;"))
    df = pd.read_csv(io.StringIO("\n".join(lines[start:])), sep=";")
    df["date"] = parse_period(df["Date"])
    for col, val in spec.get("select", {}).items():
        df = df[df[col].astype(str) == str(val)]
    dims = [c for c in df.columns if c not in ("Date", "date", "Value")]
    df["Value"] = pd.to_numeric(df["Value"], errors="coerce")
    if not dims or all(df[c].nunique() == 1 for c in dims):
        return df.set_index("date")["Value"].dropna().sort_index()
    out = df.pivot_table(index="date", columns=dims, values="Value").sort_index()
    if isinstance(out.columns, pd.MultiIndex):
        out.columns = ["|".join(map(str, c)) for c in out.columns]
    return out


@source("bis")
def bis(spec: dict) -> pd.DataFrame | pd.Series:
    """BIS SDMX API v1, key like 'WS_CBPOL/M.CH+US+XM'. Returns wide by REF_AREA."""
    flow, key = spec["key"].split("/", 1)
    r = _get(f"https://stats.bis.org/api/v1/data/{flow}/{key}/all", {"format": "csv"})
    df = pd.read_csv(io.StringIO(r.text))
    df["date"] = parse_period(df["TIME_PERIOD"])
    df["OBS_VALUE"] = pd.to_numeric(df["OBS_VALUE"], errors="coerce")
    if df["REF_AREA"].nunique() == 1:
        return df.set_index("date")["OBS_VALUE"].dropna().sort_index()
    return df.pivot_table(index="date", columns="REF_AREA", values="OBS_VALUE").sort_index()


@source("worldbank")
def worldbank(spec: dict) -> pd.DataFrame:
    """World Bank API v2. spec: key = indicator, countries = list of ISO3, source_id optional
    (40 = Population estimates and projections)."""
    ctry = ";".join(spec.get("countries", ["WLD"]))
    params = {"format": "json", "per_page": 20000}
    if "source_id" in spec:
        params["source"] = spec["source_id"]
    if "date" in spec:
        params["date"] = spec["date"]
    r = _get(f"https://api.worldbank.org/v2/country/{ctry}/indicator/{spec['key']}", params)
    js = r.json()
    if len(js) < 2 or js[1] is None:
        raise ValueError(f"no data: {js[0]}")
    rows = [(d["countryiso3code"] or d["country"]["id"], d["date"], d["value"]) for d in js[1]]
    df = pd.DataFrame(rows, columns=["country", "date", "value"]).dropna()
    df["date"] = parse_period(df["date"])
    return df.pivot_table(index="date", columns="country", values="value").sort_index()


@source("imf")
def imf(spec: dict) -> pd.DataFrame:
    """IMF DataMapper API (WEO, includes projections). key = indicator, countries = ISO3 list."""
    ctry = "/".join(spec.get("countries", []))
    r = _get(f"https://www.imf.org/external/datamapper/api/v1/{spec['key']}/{ctry}")
    vals = r.json()["values"][spec["key"]]
    want = spec.get("countries")
    df = pd.DataFrame({c: pd.Series(v) for c, v in vals.items() if not want or c in want})
    df.index = pd.to_datetime(df.index, format="%Y")
    return df.sort_index().astype(float)


@source("oecd")
def oecd(spec: dict) -> pd.DataFrame:
    """OECD SDMX API. key = 'AGENCY,DSD@DF,VERSION/filter'. Wide by REF_AREA."""
    flow, key = spec["key"].split("/", 1)
    params = {"format": "csvfilewithlabels"}
    params.update(spec.get("params", {}))
    r = _get(f"https://sdmx.oecd.org/public/rest/data/{flow}/{key}", params)
    df = pd.read_csv(io.StringIO(r.text))
    df["date"] = parse_period(df["TIME_PERIOD"])
    return df.pivot_table(index="date", columns="REF_AREA", values="OBS_VALUE").sort_index()


def to_json(obj) -> str:  # small helper for debugging
    return json.dumps(obj, indent=1, default=str)[:2000]
