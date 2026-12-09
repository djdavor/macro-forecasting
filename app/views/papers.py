import streamlit as st

st.title("Recent forecasting papers to implement")
st.markdown("""
Each entry: the idea, why it is relevant for a (re)insurer, and how it fits into this project.
Items marked ✅ already have a simple version in the app.

| # | Paper | Idea | Relevance | Status |
|---|---|---|---|---|
| 1 | Adrian, Boyarchenko and Giannone (2019), *Vulnerable Growth*, American Economic Review 109(4) | Quantile regressions of future growth on financial conditions: the left tail moves, the median does not. | Tail-risk view of the macro outlook, similar to a VaR. | ✅ Growth-at-risk tab |
| 2 | Lenza, Moutachaker and Paredes (2023), *Density forecasts of inflation: a quantile random forest approach*, ECB Working Paper 2830 | Quantile regression forests give asymmetric inflation density forecasts. | Inflation risk for claims (social and economic inflation) and reserves. | ✅ Quantile random forest tab |
| 3 | Goulet Coulombe (2024), *The Macroeconomy as a Random Forest*, Journal of Applied Econometrics 39(3) | Random forest whose leaves hold time-varying linear coefficients ("generalised time-varying parameters"). | Interpretable non-linear forecasts; regime changes. | Next: extend `rf` |
| 4 | Goulet Coulombe, Leroux, Stevanovic and Surprenant (2022), *How is machine learning useful for macroeconomic forecasting?*, Journal of Applied Econometrics 37(5) | Decomposes the ML gains: non-linearity helps most, especially in uncertain periods; K-fold CV is fine. | Guide to which ML features to use. | Partly (ML tabs) |
| 5 | Carriero, Clark, Marcellino and Mertens (2024), *Addressing COVID-19 outliers in BVARs with stochastic volatility*, Review of Economics and Statistics 106(5) | BVAR with stochastic volatility and outlier states, so that 2020 does not distort the estimates. | Robust scenario models after large shocks (pandemic, nat cat). | Next: extend `bvar` |
| 6 | Clark, Huber, Koop, Marcellino and Pfarrhofer (2023), *Tail forecasting with multivariate Bayesian additive regression trees*, International Economic Review 64(3) | BART inside a VAR: flexible conditional mean and heteroskedastic errors improve tail forecasts. | Tail scenarios for capital models. | Planned |
| 7 | Bernanke and Blanchard (2025), *What caused the US pandemic-era inflation?*, AEJ: Macroeconomics 17(3) | Small structural model: wages, prices, short- and long-run expectations; energy, food and shortage shocks. | Structural inflation scenarios. | Next: extend Phillips curve |
| 8 | Ansari et al. (2024), *Chronos: learning the language of time series*, TMLR; Das et al. (2024), *A decoder-only foundation model for time-series forecasting (TimesFM)*, ICML | Pre-trained "foundation" models forecast any series zero-shot. | Cheap benchmark; test against BVAR on macro data. | Planned (needs PyTorch) |
| 9 | Faria-e-Castro and Leibovici (2024), *Artificial intelligence and inflation forecasts*, Federal Reserve Bank of St. Louis Review 106(12) | LLM (PaLM) inflation forecasts vs the SPF. | LLMs as forecasters: what they can and cannot do. | Planned |
| 10 | Diebold and Li (2006), *Forecasting the term structure of government bond yields*, Journal of Econometrics 130(2) | Dynamic Nelson-Siegel with AR(1) factors. | Reinvestment yields, ALM. | ✅ Dynamic Nelson-Siegel tab |

*Check each citation against the journal page before you quote it.*
""")
