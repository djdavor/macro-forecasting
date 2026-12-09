"""Download all public data into data/snapshot.

Usage:  python scripts/fetch_data.py            # all series
        python scripts/fetch_data.py ea_gdp us_gdp   # some series
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mf.data.store import fetch_all  # noqa: E402

if __name__ == "__main__":
    m = fetch_all(sys.argv[1:] or None)
    bad = [k for k, v in m["series"].items() if not v.get("ok")]
    print(f"\n{len(m['series']) - len(bad)} OK, {len(bad)} failed: {bad}")
