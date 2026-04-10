"""
Utility subpackage.

Modules
-------
time_grid  : Shared TimeGrid object that partitions the 24-hour event window into
             non-overlapping 1-minute model intervals (dt_model_s=60). All feature
             modules reference the same TimeGrid instance; no module constructs its
             own intervals independently.
validation : Input / output sanity checks applied at every pipeline stage
             (probability sums, no NaN returns, schema enforcement).
"""
