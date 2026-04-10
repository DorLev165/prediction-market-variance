"""
validation — Input / output sanity checks for every pipeline stage.

Role
----
Provides reusable validation functions called at the start of each pipeline stage
to enforce fail-fast behaviour before any computation begins. Checks include:

- Probability vectors: sum to 1 (within tolerance), no NaN values, all p_i >= 0.
- Bin edges: contiguous (b_i == a_{i+1}), no NaN edges, no negative widths.
- Return series: no NaN values, correct length (matches TimeGrid interval count * 60).
- DataFrame schemas: required columns present and correctly typed.
- Config: required keys present, values in valid ranges (e.g. dt_stock_s divides dt_model_s).

All validation failures raise a descriptive ValueError immediately.
Warnings (e.g. open-ended bins detected) are logged but do not raise.

Implemented in: Phase 2
"""
