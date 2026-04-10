"""
realised_var — Realised variance of stock returns on non-overlapping 1-minute intervals.

Role
----
Aggregates 1-second log-returns (from src/data/stock.py) into realised variance
estimates indexed at 1-minute model resolution. For each interval k defined by the
shared TimeGrid:

    RealizedVar_k = sum(r_j^2  for j in ((k-1)*dt_model_s, k*dt_model_s])

where r_j is the log-return at second j. Each 1-minute interval contains exactly
dt_model_s / dt_stock_s = 60 non-overlapping 1-second return observations.

The TimeGrid instance is the sole authority on interval boundaries; this module
never constructs its own time cuts.

Inputs are validated (no NaN returns, correct number of observations per interval)
before computation. Data gaps are logged and handled per the validation policy.

Implemented in: Phase 2
"""
