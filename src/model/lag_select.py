"""
lag_select — AIC / BIC lag-order selection for the ARDL model.

Role
----
Searches over the grid of candidate lag orders (p, q, r) up to the configured
maximum values and selects the combination that minimises the chosen information
criterion (AIC, BIC, or both).

Additionally supports t-test pruning: after selecting the optimal lag order via
information criteria, individual lag coefficients with |t| < t_critical (at
significance level t_test_alpha) are dropped and the model is re-estimated on the
reduced specification.

Returns the selected (p, q, r) tuple and a comparison table of all candidate models
ordered by the selection criterion.

Implemented in: Phase 3
"""
