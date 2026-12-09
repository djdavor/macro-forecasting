"""Streamlit entry point:  streamlit run app/main.py"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

st.set_page_config(page_title="Macro forecasting lab", layout="wide", page_icon="📈")

V = ROOT / "app" / "views"
pages = {
    "Overview": [st.Page(V / "overview.py", title="Overview", default=True),
                 st.Page(V / "data_status.py", title="Data status")],
    "Forecasting": [st.Page(V / "growth.py", title="Growth"),
                    st.Page(V / "inflation.py", title="Inflation"),
                    st.Page(V / "rates.py", title="Rates and markets"),
                    st.Page(V / "policy.py", title="Central bank policy"),
                    st.Page(V / "fiscal.py", title="Fiscal policy")],
    "Dashboards": [st.Page(V / "scenarios.py", title="Macro scenarios"),
                   st.Page(V / "trends.py", title="Structural trends and reinsurance")],
    "Learn": [st.Page(V / "papers.py", title="Papers to implement")],
}
st.navigation(pages, position="top").run()
