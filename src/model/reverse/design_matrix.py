"""
design_matrix — Design-matrix construction for the reverse ARDL.

Builds ``(y, X, n_dropped)`` from a feature frame that contains the
reverse model's four columns: the LHS variable (already first-differenced
or in levels), ``realized_var``, ``log_return``, ``abs_return``.

The key differences from the forward model's
:func:`src.model.ardl.build_design_matrix`:

1. **No LHS transform** — the first-differencing (or level selection)
   already happened in :mod:`src.features.polymarket_lhs`.
2. **AR term starts at lag 1** — the contemporaneous LHS cannot predict
   itself.
3. **Distributed-lag groups start at lag 0** — ``realized_var``,
   ``log_return``, ``abs_return`` all include the contemporaneous value.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from src.model.reverse.spec import REVERSE_REGRESSOR_GROUPS, ReverseARDLSpec

logger = logging.getLogger(__name__)

# The three distributed-lag RHS columns (excluding the AR term).
_DL_GROUPS: tuple[str, ...] = ("realized_var", "log_return", "abs_return")


def build_reverse_design_matrix(
    features: pd.DataFrame,
    spec: ReverseARDLSpec,
    *,
    lhs_column: str = "delta_ev",
) -> tuple[pd.Series, pd.DataFrame, int]:
    """Build ``(y, X, n_dropped)`` for the reverse ARDL.

    Args:
        features: DataFrame indexed by interval right-edges (DatetimeIndex,
            UTC tz-aware) with at least the columns ``[lhs_column,
            realized_var, log_return, abs_return]``.
        spec: The :class:`ReverseARDLSpec` fixing the lag orders.
        lhs_column: Name of the LHS column in ``features``. Typically
            ``"delta_ev"``, ``"delta_entropy"``, or ``"ev_level"``.

    Returns:
        ``(y, X, n_leading_dropped)`` where:
            - ``y`` is the trimmed LHS Series.
            - ``X`` is the design matrix with columns ``const``,
              ``delta_lhs_L{1..p}``, ``realized_var_L{0..q}``,
              ``log_return_L{0..r}``, ``abs_return_L{0..s}``.
            - ``n_leading_dropped`` counts leading NaN rows removed.

    Raises:
        ValueError: On missing columns, non-DatetimeIndex, interior NaNs,
            or insufficient sample size.
    """
    required = [lhs_column] + list(_DL_GROUPS)
    missing = [c for c in required if c not in features.columns]
    if missing:
        raise ValueError(
            f"features DataFrame missing required columns: {missing}; "
            f"got columns {list(features.columns)}"
        )
    if not isinstance(features.index, pd.DatetimeIndex):
        raise ValueError(
            f"features must be indexed by DatetimeIndex, "
            f"got {type(features.index).__name__}"
        )

    frame = features[required].copy()

    # ---- Trim leading NaN block (same logic as forward model D-022) ----
    n_rows = len(frame)
    nan_any = frame.isna().any(axis=1).to_numpy()
    if nan_any.all():
        raise ValueError("features DataFrame has no fully non-NaN rows")
    first_clean = int(np.argmax(~nan_any))
    n_leading_dropped = first_clean
    if n_leading_dropped > 0:
        logger.info(
            "reverse ARDL: trimming %d leading NaN row(s); "
            "first clean row = %s",
            n_leading_dropped,
            frame.index[first_clean],
        )
    frame = frame.iloc[first_clean:]
    if frame.isna().any().any():
        n_interior = int(frame.isna().any(axis=1).sum())
        raise ValueError(
            f"features DataFrame has {n_interior} interior NaN row(s) "
            f"after trimming the leading block; interior NaNs are forbidden"
        )

    # ---- LHS (no transform — already differenced or in levels) ----
    y_full = frame[lhs_column].astype(float).rename("y")

    # ---- RHS columns ----
    columns: dict[str, pd.Series] = {}

    # (a) AR term — lags 1..p of the LHS.
    for i in range(1, spec.p + 1):
        columns[f"delta_lhs_L{i}"] = y_full.shift(i)

    # (b) Distributed lags of the three stock-side groups.
    lag_orders = {"realized_var": spec.q, "log_return": spec.r, "abs_return": spec.s}
    for group in _DL_GROUPS:
        max_lag = lag_orders[group]
        series = frame[group].astype(float)
        for lag in range(max_lag + 1):
            columns[f"{group}_L{lag}"] = series.shift(lag)

    X = pd.DataFrame(columns, index=frame.index)
    X.insert(0, "const", 1.0)

    # ---- Warm-up drop: rows with any NaN from .shift() ----
    y_aligned, X_aligned = y_full.align(X, join="inner", axis=0)
    warm_mask = X_aligned.notna().all(axis=1) & y_aligned.notna()
    X_aligned = X_aligned[warm_mask]
    y_aligned = y_aligned[warm_mask]

    if len(y_aligned) < spec.n_coefficients:
        raise ValueError(
            f"effective sample size {len(y_aligned)} is smaller than "
            f"n_coefficients={spec.n_coefficients} for spec {spec.as_tuple()}; "
            f"original rows={n_rows}, leading dropped={n_leading_dropped}, "
            f"warm-up drop={spec.max_lag}"
        )

    return y_aligned, X_aligned, n_leading_dropped
