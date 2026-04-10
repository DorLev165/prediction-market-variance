"""
time_grid — Shared non-overlapping interval partitioner.

Role
----
Defines the TimeGrid class, which is the single source of truth for how the 24-hour
event observation window is divided into non-overlapping model intervals of width
dt_model_s seconds (default: 60 seconds = 1 minute).

TimeGrid is constructed once from config and passed explicitly to every downstream
module (realised_var, news_var, entropy, ardl). No module may construct its own
interval boundaries independently.

Key responsibilities:
- Compute interval boundaries [t_start, t_end) for each model interval k.
- Map a raw timestamp to its containing interval index k.
- Provide a boolean mask for the 1-second stock return series corresponding to
  each interval (used by realised_var to enforce non-overlapping aggregation).
- Validate that the window duration is an exact multiple of dt_model_s.

Implemented in: Phase 2
"""
