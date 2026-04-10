"""
news_var — Bin-corrected news variance NewsVar_t from Polymarket probabilities.

Role
----
Computes the uniform-within-bin corrected news variance for each 1-minute model
interval t, given a snapshot of Polymarket outcome probabilities and bin edges:

    x_i    = (a_i + b_i) / 2              # bin midpoint
    mu     = sum(p_i * x_i)               # probability-weighted mean
    NewsVar_t = sum(p_i * [(x_i - mu)^2 + (b_i - a_i)^2 / 12])

The second term corrects for discretisation bias (within-bin variance under the
assumption of a uniform distribution within each bin).

Open-ended bins (e.g. "above $220") are handled via the smart-cap policy:
    cap = (a_i + max(P95_analyst_forecast, a_i)) / 2
with a configurable fallback multiplier when no forecast is available (OD-009).

Inputs are validated (probabilities sum to 1, no NaN bin edges) before computation.

Implemented in: Phase 2
"""
