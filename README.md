# Macro forecasting lab

A Streamlit app to learn macroeconomic forecasting with **public data** for the
**euro area, the United States and Switzerland**: growth, inflation, rates and markets,
central bank policy and fiscal policy, plus dashboards for official scenarios
(ECB staff projections, ECB SPF, IMF, OECD, sell-side 2027 outlooks) and long-run
structural trends (demography, technology, climate / nat cat, insurance investment).

Every model tab has a formal description (LaTeX), sensitivity controls (lags, priors,
scenario shifts), fan charts and numbered source footnotes.

## Quick start (macOS / Linux)

```bash
git clone https://github.com/djdavor/macro-forecasting.git
cd macro-forecasting
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/fetch_data.py        # optional: refresh the data snapshot (about 5 minutes)
streamlit run app/main.py
```

A data snapshot is in `data/snapshot/`, so the app works without the download step.
On a python.org Python for macOS, if downloads fail with `CERTIFICATE_VERIFY_FAILED`,
run `export SSL_CERT_FILE=$(python -m certifi)` first.

## Project structure

```
app/main.py               Streamlit entry point (navigation)
app/views/                one file per page (topic pages are 3 lines each)
config/catalog.yaml       every downloaded series: provider, key, unit, URL (used for footnotes)
config/topics/*.yaml      variables per topic page: target, transform, inputs ("roles"), model list
mf/data/sources/          API connectors: FRED, ECB, Eurostat, SNB, BIS, World Bank, IMF, OECD
mf/data/store.py          download to / read from data/snapshot (parquet)
mf/models/                model registry: base.py (interface) + one module per model family
mf/evaluation.py          rolling-origin back-test, RMSE, Diebold-Mariano test
mf/ui/components.py       generic topic page: Data tab, one tab per model, Compare tab
static/                   hand-entered data: sell-side 2027 table (TS Lombard), ECB projections, Swiss Re sigma
scripts/fetch_data.py     download data
scripts/check_all_models.py  run every model on every variable (smoke test with real data)
tests/                    unit tests of the models and smoke tests of the pages
```

## Models

| Family | Models |
|---|---|
| Benchmark | random walk (incl. Atkeson-Ohanian), historical mean |
| Time series | AR(p), ARIMA(p,d,q), exponential smoothing (ETS) |
| Multivariate | VAR(p) with impulse responses, Bayesian VAR (Minnesota prior) |
| Structural | Phillips curve, Taylor rule, estimated reaction function, growth-at-risk, debt dynamics (DSA) |
| Yield curve | dynamic Nelson-Siegel (Diebold-Li) |
| Machine learning | elastic net, random forest, gradient boosting, quantile random forest |

## Extend

* **Series:** add to `config/catalog.yaml`, run `python scripts/fetch_data.py <id>`.
* **Variable:** add to `config/topics/<topic>.yaml`.
* **Model:** subclass `mf.models.base.Model`, add `@register`, define `params()` and `description`.
  The app shows it automatically when its key is in a variable's `models` list.
* **Page:** new YAML in `config/topics/` + a 3-line view + one line in `app/main.py`.

## Data sources

FRED (Federal Reserve Bank of St. Louis), ECB Data Portal, Eurostat, Swiss National Bank,
BIS, World Bank, IMF DataMapper, OECD. The sell-side table is from TS Lombard
("A guide to sellside year-ahead publications - 2027 edition"), hand-transcribed.
All data are public. Check each provider's terms before you redistribute data.
