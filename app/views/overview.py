import pandas as pd
import streamlit as st

from mf.data import store
from mf.models import REGISTRY

st.title("Macro forecasting lab")
st.markdown("""
This app downloads **public** macroeconomic and financial data and estimates common forecasting
models for the **euro area, the United States and Switzerland**.

**How to use it**
1. Select a page in the top bar (*Growth*, *Inflation*, *Rates and markets*, *Central bank policy*, *Fiscal policy*).
2. In the sidebar, select the variable, the forecast horizon and the estimation sample.
3. Each model has its own tab: a formal description, sensitivity controls (lags, priors, scenario shifts),
   the forecast with 68% and 90% bands, estimation tables and the data sources.
4. The *Compare models* tab runs a pseudo out-of-sample back-test (RMSE, Diebold-Mariano test).
5. The *Dashboards* show official projections and scenarios (ECB, SPF, IMF, OECD, sell-side) and long-term
   structural trends (demography, technology, climate, insurance investment).
""")
st.subheader("Models in the registry")
rows = [{"model": c.name, "key": k, "family": c.family, "uses other variables": c.uses_exog}
        for k, c in REGISTRY.items()]
st.dataframe(pd.DataFrame(rows).sort_values(["family", "model"]), hide_index=True, use_container_width=True)
st.subheader("How to extend the project")
st.markdown("""
* **New data series:** add an entry to `config/catalog.yaml` (source, key, label, unit, provider, url) and run
  `python scripts/fetch_data.py <id>`. A new provider is one function in `mf/data/sources/__init__.py`.
* **New variable:** add an item under `variables:` in `config/topics/<topic>.yaml` (target series, transform,
  other variables with their *roles*, list of model keys).
* **New topic page:** add `config/topics/<name>.yaml` and a 3-line file in `app/views/`, then one line in `app/main.py`.
* **New model:** subclass `Model` in `mf/models/`, decorate it with `@register`, declare its `params()`
  (they become the sliders) and write `description` in Markdown/LaTeX. Add a test in `tests/`.
""")
m = store.meta()
st.caption(f"Data snapshot: {m.get('updated', 'not downloaded yet')}. See *Data status* for each series.")
