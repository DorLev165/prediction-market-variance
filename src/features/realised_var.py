"""
realised_var — Realised variance per non-overlapping model interval.

Role
----
Computes ``RealizedVar_k = Σ r_j²`` over all log returns ``r_j`` whose
timestamp falls inside the ``(model_edges[k], model_edges[k+1]]``
interval of the shared :class:`TimeGrid`. In production this is 60
1-second returns per 1-minute interval; in dev mode (D-013) it is 60
1-minute returns per 1-hour interval. The expected count per interval
is derived from ``grid.ratio`` — never hard-coded.

Design decisions
----------------
- **D-016** — RealizedVar is the plain sum of squared log returns (not
  deviations from the mean), matching the high-frequency econometrics
  convention. Interval membership uses the shared TimeGrid's
  ``(left, right]`` convention, which is consistent with how
  :func:`src.data.stock.compute_log_returns` timestamps each return.
- **D-017** — Empty intervals (overnight, weekend, pre-market) are
  forward-filled from the previous non-NaN interval, with a WARNING log
  naming the filled count and the filled-to-total ratio. Leading
  intervals with no prior data remain ``NaN`` and are flagged by the
  downstream validator.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from src.utils.time_grid import TimeGrid
from src.utils.validation import validate_log_return_series

logger = logging.getLogger(__name__)

_SUPPORTED_GAP_POLICIES = frozenset({"ffill"})


def compute_realised_variance(
    log_returns: pd.Series,
    grid: TimeGrid,
    *,
    gap_policy: str = "ffill",
) -> pd.Series:
    """Sum squared log returns inside each ``(left, right]`` model interval.

    Implements ``RealizedVar_k = Σ r_j²`` where the sum runs over every
    log return ``r_j`` whose index falls inside interval ``k`` of
    ``grid`` (D-016). Empty intervals are forward-filled per D-017.

    Args:
        log_returns: Output of :func:`src.data.stock.compute_log_returns`.
            Must be a ``pd.Series`` named ``"log_return"`` with a UTC
            tz-aware ``DatetimeIndex``.
        grid: The shared :class:`TimeGrid` instance.
        gap_policy: How to handle intervals with zero returns. Phase 2
            supports ``"ffill"`` only (D-017). ``"nan"`` and ``"drop"``
            are reserved for future extension and raise
            :class:`NotImplementedError`.

    Returns:
        A ``pd.Series`` named ``"realized_var"``, indexed by
        ``grid.right_edges`` (length ``grid.n_intervals``). Leading
        intervals before the first observed return remain ``NaN``.

    Raises:
        ValueError: If the input is malformed per
            :func:`validate_log_return_series`.
        NotImplementedError: If ``gap_policy`` is not ``"ffill"``.
    """
    if gap_policy not in _SUPPORTED_GAP_POLICIES:
        raise NotImplementedError(
            f"gap_policy={gap_policy!r} is not implemented; "
            f"supported: {sorted(_SUPPORTED_GAP_POLICIES)}"
        )
    validate_log_return_series(log_returns)

    buckets = grid.align_returns(log_returns)

    values = np.full(grid.n_intervals, np.nan, dtype=float)
    empty_count = 0
    total_returns = 0
    for k in range(grid.n_intervals):
        arr = buckets[k]
        if arr.size == 0:
            empty_count += 1
            continue
        values[k] = float(np.sum(arr * arr))
        total_returns += int(arr.size)

    expected_per_interval = grid.ratio
    logger.info(
        "RealizedVar: %d returns over %d intervals (expected ~%d/interval); "
        "empty intervals %d/%d (%.1f%%)",
        total_returns,
        grid.n_intervals,
        expected_per_interval,
        empty_count,
        grid.n_intervals,
        100.0 * empty_count / max(grid.n_intervals, 1),
    )
    if empty_count > grid.n_intervals // 2:
        logger.warning(
            "RealizedVar: %d/%d intervals (%.1f%%) were empty before ffill — "
            "this is a pathological window and the gap policy is load-bearing.",
            empty_count,
            grid.n_intervals,
            100.0 * empty_count / grid.n_intervals,
        )

    series = pd.Series(values, index=grid.right_edges, name="realized_var")
    series.index.name = "timestamp"
    if gap_policy == "ffill":
        filled_mask_before = series.isna()
        series = series.ffill()
        filled_mask_after = series.isna()
        n_filled = int((filled_mask_before & ~filled_mask_after).sum())
        if n_filled > 0:
            logger.warning(
                "RealizedVar: forward-filled %d empty interval(s) from the "
                "previous non-NaN value (D-017).",
                n_filled,
            )

    return series
