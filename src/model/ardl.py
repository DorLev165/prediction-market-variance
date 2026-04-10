"""
ardl — ARDL specification, OLS estimation, and diagnostics.

Role
----
Estimates the Autoregressive Distributed Lag (ARDL) model:

    RealizedVar_t = alpha
                  + sum_{i=1}^{p} beta_i  * RealizedVar_{t-i}
                  + sum_{j=0}^{q} gamma_j * NewsVar_{t-j}
                  + sum_{k=0}^{r} delta_k * H_{t-k}
                  + epsilon_t

where p, q, r are the lag orders selected by src/model/lag_select.py.

Produces:
- OLS coefficient table with standard errors, t-statistics, and p-values.
- Model diagnostics: R-squared, adjusted R-squared, AIC, BIC, DW statistic,
  Breusch-Godfrey LM test for residual autocorrelation,
  White's test for heteroskedasticity.
- Residual plots (optional, saved to outputs/).

Config is injected explicitly (not a global singleton) to support unit testing
with synthetic data where the true DGP is known.

Implemented in: Phase 3
"""
