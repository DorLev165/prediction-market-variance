"""
validation — Input / output sanity checks for every pipeline stage.

Role
----
Small, focused validators called at module boundaries to enforce
fail-fast behaviour. Every function either returns ``None`` on success
or raises :class:`ValueError` with a descriptive message. No logging,
no retries, no silent fixes — validation is a predicate, not a repair.

Called from:
    - ``src/features/realised_var.py`` — ``validate_log_return_series``
    - ``src/features/news_var.py`` — ``validate_probability_frame``
    - ``src/features/entropy.py`` — ``validate_probability_frame``
    - ``src/features/expected_value.py`` — ``validate_probability_frame``
    - ``src/utils/time_grid.py`` (indirectly via ``from_config``) —
      ``validate_time_grid_config``

Implemented in: Phase 2
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

if TYPE_CHECKING:  # pragma: no cover - typing only
    from src.utils.time_grid import TimeGrid


def validate_probability_frame(
    df: pd.DataFrame,
    *,
    required_cols: tuple[str, ...] = ("p_yes", "p_no"),
    sum_tolerance: float = 0.05,
    allow_nan: bool = False,
) -> None:
    """Validate a resampled probability frame.

    Args:
        df: The probability frame to validate. Expected to carry the
            columns in ``required_cols``.
        required_cols: Column names that must be present.
        sum_tolerance: Maximum absolute deviation from 1 allowed for the
            median of ``sum(required_cols, axis=1)``. Only checked when
            ``allow_nan`` is ``False`` (otherwise NaNs would pollute the
            sum).
        allow_nan: If ``True``, ``NaN`` entries in the required columns
            are permitted (used by the intermediate pre-fill call inside
            :meth:`TimeGrid.resample_last`). If ``False``, any ``NaN``
            raises.

    Raises:
        ValueError: On missing columns, out-of-range values, forbidden
            NaNs, or excessive drift in the row sum.
    """
    if not isinstance(df, pd.DataFrame):
        raise ValueError(f"df must be a pandas DataFrame, got {type(df).__name__}")

    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(
            f"probability frame missing required columns: {missing}; "
            f"got columns {list(df.columns)}"
        )

    sub = df[list(required_cols)]
    nan_count = int(sub.isna().sum().sum())
    if nan_count > 0 and not allow_nan:
        raise ValueError(
            f"probability frame contains {nan_count} NaN values in "
            f"{list(required_cols)}; NaNs are not allowed here"
        )

    # Range check on the non-NaN entries.
    non_nan = sub.to_numpy(dtype=float)
    finite_mask = np.isfinite(non_nan)
    finite_vals = non_nan[finite_mask]
    if finite_vals.size > 0:
        lo = float(np.min(finite_vals))
        hi = float(np.max(finite_vals))
        if lo < 0.0 or hi > 1.0:
            raise ValueError(
                f"probability values out of range [0, 1]: "
                f"min={lo:.6f}, max={hi:.6f}"
            )

    # Sum-drift check is only meaningful when NaNs are absent.
    if not allow_nan and len(required_cols) >= 2:
        row_sum = sub.sum(axis=1, skipna=False)
        if row_sum.notna().any():
            median_drift = float((row_sum - 1.0).abs().median())
            if median_drift > sum_tolerance:
                raise ValueError(
                    f"probability row sums drift from 1 by median "
                    f"{median_drift:.4f}, exceeding tolerance {sum_tolerance:.4f}"
                )


def validate_log_return_series(s: pd.Series) -> None:
    """Validate the output of :func:`src.data.stock.compute_log_returns`.

    Args:
        s: A ``pd.Series`` expected to carry log returns.

    Raises:
        ValueError: If the series is not named ``"log_return"``, does not
            have a UTC tz-aware ``DatetimeIndex``, or contains non-finite
            values.
    """
    if not isinstance(s, pd.Series):
        raise ValueError(f"expected pd.Series, got {type(s).__name__}")
    if s.name != "log_return":
        raise ValueError(
            f"log-return Series must be named 'log_return', got name={s.name!r}"
        )
    if not isinstance(s.index, pd.DatetimeIndex):
        raise ValueError(
            f"log-return Series must be indexed by DatetimeIndex, "
            f"got {type(s.index).__name__}"
        )
    if s.index.tz is None:
        raise ValueError("log-return Series index must be UTC tz-aware")
    if len(s) == 0:
        return  # empty is allowed; feature modules handle it
    values = s.to_numpy(dtype=float)
    if not np.all(np.isfinite(values)):
        n_bad = int(np.sum(~np.isfinite(values)))
        raise ValueError(
            f"log-return Series contains {n_bad} non-finite values (NaN/inf)"
        )


def validate_realized_var_series(
    s: pd.Series,
    *,
    allow_leading_nan: bool = True,
) -> None:
    """Validate a realised-variance series produced by the feature layer.

    Args:
        s: A ``pd.Series`` of RV values.
        allow_leading_nan: If ``True``, a contiguous run of leading NaNs
            (e.g. before the first non-empty interval when the gap policy
            cannot forward-fill) is permitted. Any interior NaN still
            raises.

    Raises:
        ValueError: If the series is not a DatetimeIndex, contains
            negative values, or has interior NaNs when
            ``allow_leading_nan`` is ``True`` / any NaN when ``False``.
    """
    if not isinstance(s, pd.Series):
        raise ValueError(f"expected pd.Series, got {type(s).__name__}")
    if not isinstance(s.index, pd.DatetimeIndex):
        raise ValueError(
            f"realised-variance Series must be indexed by DatetimeIndex, "
            f"got {type(s.index).__name__}"
        )
    if len(s) == 0:
        return

    values = s.to_numpy(dtype=float)
    nan_mask = np.isnan(values)
    if allow_leading_nan:
        # Find the first non-NaN entry; everything after it must be non-NaN.
        first_valid = int(np.argmax(~nan_mask)) if (~nan_mask).any() else len(values)
        if (~nan_mask).any() and nan_mask[first_valid:].any():
            n_interior = int(nan_mask[first_valid:].sum())
            raise ValueError(
                f"realised-variance Series has {n_interior} interior NaN(s) "
                f"after the first valid observation"
            )
    else:
        if nan_mask.any():
            raise ValueError(
                f"realised-variance Series has {int(nan_mask.sum())} NaN(s); "
                f"none allowed"
            )

    finite_vals = values[~nan_mask]
    if finite_vals.size > 0 and float(np.min(finite_vals)) < 0.0:
        raise ValueError(
            f"realised-variance Series has negative value(s): "
            f"min={float(np.min(finite_vals)):.6g}"
        )


def validate_aligned_features(
    grid: "TimeGrid",
    *series: pd.Series,
) -> None:
    """Validate that every feature series shares ``grid.right_edges`` as index.

    Variadic so the caller can pass any number of feature series
    (RealizedVar, NewsVar, Entropy, ExpectedValue, and future additions)
    without touching this signature.

    Args:
        grid: The :class:`TimeGrid` the features were built against.
        *series: Any number of feature ``pd.Series``. Each must have
            length ``grid.n_intervals`` and index equal to
            ``grid.right_edges``.

    Raises:
        ValueError: On any length mismatch, index mismatch, or tz mismatch.
    """
    if not series:
        raise ValueError("validate_aligned_features requires at least one series")
    expected_index = grid.right_edges
    n = grid.n_intervals
    for i, s in enumerate(series):
        if not isinstance(s, pd.Series):
            raise ValueError(
                f"series[{i}] must be pd.Series, got {type(s).__name__}"
            )
        if len(s) != n:
            raise ValueError(
                f"series[{i}] (name={s.name!r}) has length {len(s)}, "
                f"expected {n} to match grid.n_intervals"
            )
        if not isinstance(s.index, pd.DatetimeIndex):
            raise ValueError(
                f"series[{i}] (name={s.name!r}) must be indexed by "
                f"DatetimeIndex, got {type(s.index).__name__}"
            )
        if s.index.tz is None:
            raise ValueError(
                f"series[{i}] (name={s.name!r}) index must be tz-aware"
            )
        if not s.index.equals(expected_index):
            raise ValueError(
                f"series[{i}] (name={s.name!r}) index does not match "
                f"grid.right_edges"
            )


def validate_time_grid_config(cfg: dict) -> None:
    """Validate the ``cfg['timeline']`` block used by :meth:`TimeGrid.from_config`.

    Args:
        cfg: Parsed config dict.

    Raises:
        ValueError: On missing keys, zero/negative durations, or
            non-divisible period ratios.
    """
    timeline = cfg.get("timeline")
    if not isinstance(timeline, dict):
        raise ValueError("cfg['timeline'] is missing or not a dict")
    for key in ("dt_stock_s", "dt_model_s", "window_duration_s"):
        if key not in timeline:
            raise ValueError(f"cfg['timeline'] missing required key: {key!r}")
    dt_stock_s = int(timeline["dt_stock_s"])
    dt_model_s = int(timeline["dt_model_s"])
    window_duration_s = int(timeline["window_duration_s"])
    if dt_stock_s <= 0 or dt_model_s <= 0 or window_duration_s <= 0:
        raise ValueError(
            f"timeline durations must be positive; got "
            f"dt_stock_s={dt_stock_s}, dt_model_s={dt_model_s}, "
            f"window_duration_s={window_duration_s}"
        )
    if dt_model_s % dt_stock_s != 0:
        raise ValueError(
            f"dt_model_s ({dt_model_s}) must be an integer multiple of "
            f"dt_stock_s ({dt_stock_s})"
        )
    if window_duration_s % dt_model_s != 0:
        raise ValueError(
            f"window_duration_s ({window_duration_s}) must be an integer "
            f"multiple of dt_model_s ({dt_model_s})"
        )
