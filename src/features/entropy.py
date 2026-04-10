"""
entropy — Shannon entropy H_t from Polymarket outcome distributions.

Role
----
Computes Shannon entropy for each 1-minute model interval t, given a snapshot of
Polymarket outcome probabilities:

    H_t = -sum(p_i * log(p_i))

Log base is configurable (default: natural log, nats). Zero-probability bins are
handled gracefully via a probability floor (p_floor) or by dropping them silently,
per the config setting.

Inputs are validated (probabilities sum to 1, no NaN values) before computation.

Implemented in: Phase 2
"""
