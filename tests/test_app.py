"""Smoke tests of the Streamlit pages (need the data snapshot)."""
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(not (ROOT / "data/snapshot/_meta.json").exists(), reason="no data snapshot")

PAGES = ["overview", "data_status", "growth", "inflation", "rates", "policy", "fiscal", "scenarios", "trends", "papers"]


@pytest.mark.parametrize("page", PAGES)
def test_page_runs(page):
    from streamlit.testing.v1 import AppTest

    src = f"""
import sys
sys.path.insert(0, {str(ROOT)!r})
exec(open({str(ROOT / 'app' / 'views' / (page + '.py'))!r}).read())
"""
    at = AppTest.from_string(src, default_timeout=600).run()
    assert not at.exception, [e.value for e in at.exception]
    errors = [e.value for e in at.error]
    assert not errors, errors
