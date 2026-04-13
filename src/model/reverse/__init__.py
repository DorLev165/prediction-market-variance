"""
reverse — Reverse ARDL model: predict Polymarket movements from stock data.

This package mirrors ``src.model`` but swaps the causal direction:

* **Forward model** (``src.model.ardl``):  RV ~ f(lagged RV, NewsVar, Entropy, EV)
* **Reverse model** (``src.model.reverse``): ΔEV ~ g(lagged ΔEV, RV, log_return, abs_return)

The reverse model reuses the shared OLS core (``ardl._fit_ols_core``)
for estimation, robust SEs, and diagnostics.
"""
