"""Run every model on every variable with default settings and report problems.

Usage: python scripts/check_all_models.py [topic ...]
"""
import sys
import time
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.simplefilter("ignore")

import numpy as np  # noqa: E402

from mf.models import get_model  # noqa: E402
from mf.topics import build_variable, list_topics, topic  # noqa: E402

topics = sys.argv[1:] or list_topics()
bad = 0
for tn in topics:
    t = topic(tn)
    for v in t["variables"]:
        y, X, ctx, _ = build_variable(tn, v["key"])
        if y is None:
            print(f"MISSING {tn}/{v['key']}")
            bad += 1
            continue
        start = 1985 if t["freq"] != "A" else 1995
        y = y[y.index.year >= start]
        X = X[X.index.year >= start] if X is not None else None
        if "curve" in ctx:
            ctx["curve"] = ctx["curve"][ctx["curve"].index.year >= start]
        print(f"--- {tn}/{v['key']}: T={len(y)} {y.index[0]}..{y.index[-1]} last={y.iloc[-1]:.2f} "
              f"X={list(X.columns) if X is not None else None}")
        for mk in v["models"]:
            t0 = time.time()
            try:
                r = get_model(mk).fit_forecast(y, X, t["horizon"], ctx=ctx)
                m = r.mean.to_numpy()
                flag = "" if np.isfinite(m).all() else "  NON-FINITE"
                print(f"  {mk:9s} {time.time() - t0:5.1f}s  start={r.mean.index[0]} h1={m[0]:7.2f} hH={m[-1]:7.2f}"
                      f"  band90=[{r.bands.iloc[-1, 0]:.2f},{r.bands.iloc[-1, -1]:.2f}]{flag}" if r.bands is not None else "")
            except Exception as e:  # noqa: BLE001
                bad += 1
                print(f"  {mk:9s} FAIL {e!r}"[:300])
print(f"\nproblems: {bad}")
