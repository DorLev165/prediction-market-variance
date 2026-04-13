"""
stock_features — Interval-level stock features from 1-second bars.

Role
----
Computes three series from raw 1-second stock bars, aggregated to a
configurable interval (default 180 s = 3 minutes for the reverse model):

* **log_return** — log-return of the last close in each interval vs the
  previous interval's last close.
* **abs_return** — absolute value of the interval log-return.
* **realized_var** — sum of squared 1-second log-returns within each
  interval (standard RV estimator).

All three are indexed by the interval's right-edge timestamp (UTC), so
they align naturally with Polymarket features resampled to the same grid.

Design decisions
----------------
- The interval size is parameterised (``interval_s``) so the reverse model
  can use 3-minute buckets while the forward model keeps its 1-minute
  aggregation via :func:`experiment.compute_minute_rv_from_second_bars`.
- Boundary-minute drops (09:31 ET open-gap, 16:00 ET close-auction) are
  handled by the caller, not here — this module is resolution-agnostic.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from src.data.stock import compute_log_returns

logger = logging.getLogger(__name__)


def compute_interval_log_return(
    bars: pd.DataFrame,
    interval_s: int = 180,
) -> pd.Series:
    """Aggregate 1-sec bars into interval-level log-returns.

    For each non-overlapping interval of ``interval_s`` seconds, the last
    ``close`` price is taken. The log-return is then
    ``log(close_t / close_{t-1})`` between consecutive interval endpoints.

    Args:
        bars: DataFrame with ``timestamp`` (UTC tz-aware) and ``close``
            columns, sorted ascending.
        interval_s: Interval width in seconds (default 180 = 3 minutes).

    Returns:
        A ``pd.Series`` named ``"log_return"`` indexed by interval right-
        edges (UTC tz-aware). Length is ``n_intervals - 1`` because the
        first interval has no prior close to diff against.

    Raises:
        ValueError: If ``bars`` is empty or missing required columns.
    """
    if bars is None or bars.empty:
        raise ValueError("compute_interval_log_return: empty bar frame")

    required = {"timestamp", "close"}
    missing = required - set(bars.columns)
    if missing:
        raise ValueError(f"bars missing required columns: {sorted(missing)}")

    ts = pd.DatetimeIndex(bars["timestamp"])
    close = bars["close"].to_numpy(dtype=float)

    # Right-edge of each interval: ceil to interval_s boundary.
    freq = f"{interval_s}s"
    bucket = ts.ceil(freq)

    # Last close per interval bucket.
    tmp = pd.DataFrame({"close": close}, index=bucket)
    last_close = tmp.groupby(level=0)["close"].last()
    last_close.index.name = "timestamp"

    # Log-return between consecutive interval endpoints.
    vals = last_close.to_numpy(dtype=float)
    log_ret = np.log(vals[1:] / vals[:-1])

    return pd.Series(
        log_ret,
        index=last_close.index[1:],
        name="log_return",
    )


def compute_interval_abs_return(log_returns: pd.Series) -> pd.Series:
    """Absolute value of interval log-returns.

    Args:
        log_returns: Series of log-returns (output of
            :func:`compute_interval_log_return`).

    Returns:
        A ``pd.Series`` named ``"abs_return"`` with the same index.
    """
    return log_returns.abs().rename("abs_return")


def compute_interval_rv(
    bars: pd.DataFrame,
    interval_s: int = 180,
) -> pd.Series:
    """Sum of squared 1-sec log-returns per interval.

    This is the standard realised-variance estimator ``RV_k = Σ r_j²``
    aggregated at a configurable interval width, rather than the fixed
    1-minute width used by the forward model.

    Args:
        bars: DataFrame with ``timestamp`` (UTC tz-aware) and ``close``
            columns, sorted ascending.
        interval_s: Interval width in seconds (default 180 = 3 minutes).

    Returns:
        A ``pd.Series`` named ``"realized_var"`` indexed by interval
        right-edges (UTC tz-aware).

    Raises:
        ValueError: If ``bars`` is empty or has fewer than 2 rows.
    """
    if bars is None or bars.empty:
        raise ValueError("compute_interval_rv: empty bar frame")
    if len(bars) < 2:
        raise ValueError("compute_interval_rv: need at least 2 bars")

    log_ret = compute_log_returns(bars)
    sq = log_ret ** 2

    freq = f"{interval_s}s"
    rv = sq.groupby(sq.index.ceil(freq)).sum().rename("realized_var")
    rv.index.name = "timestamp"

    logger.info(
        "interval RV (%ds): %d buckets, median=%.3e, max=%.3e",
        interval_s,
        len(rv),
        float(np.nanmedian(rv.values)) if len(rv) else float("nan"),
        float(np.nanmax(rv.values)) if len(rv) else float("nan"),
    )
    return rv
