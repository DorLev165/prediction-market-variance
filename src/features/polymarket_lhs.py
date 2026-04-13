"""
polymarket_lhs — LHS variable computation for the reverse ARDL model.

Role
----
Produces the dependent variable for the reverse ARDL by first-differencing
(or passing through in levels) a Polymarket-derived series that already
exists in the forward model's feature frame.

Three modes
-----------
* ``delta_ev``      — ``ΔEV_t = EV_t − EV_{t−1}`` (directional belief shift)
* ``delta_entropy`` — ``ΔH_t  = H_t  − H_{t−1}``  (uncertainty resolution)
* ``ev_level``      — ``EV_t`` in levels (no differencing; I(0) robustness)
"""

from __future__ import annotations

import logging
from typing import Literal

import pandas as pd

logger = logging.getLogger(__name__)

LHSVariable = Literal["delta_ev", "delta_entropy", "ev_level"]

_VALID_LHS: frozenset[str] = frozenset({"delta_ev", "delta_entropy", "ev_level"})

# Map from LHS variable name to the source column in the feature frame.
_SOURCE_COLUMN: dict[str, str] = {
    "delta_ev": "expected_value",
    "delta_entropy": "entropy",
    "ev_level": "expected_value",
}


def compute_polymarket_lhs(
    features: pd.DataFrame,
    lhs_variable: LHSVariable,
) -> pd.Series:
    """Compute the reverse-model LHS from the aligned feature frame.

    Args:
        features: DataFrame containing at least ``expected_value`` and/or
            ``entropy`` columns (produced by the forward model's feature
            assembly).
        lhs_variable: Which LHS to produce — ``"delta_ev"``,
            ``"delta_entropy"``, or ``"ev_level"``.

    Returns:
        A ``pd.Series`` named after ``lhs_variable``. For ``delta_*``
        modes, the first row is ``NaN`` (from ``.diff()``).

    Raises:
        ValueError: If ``lhs_variable`` is invalid or the required source
            column is missing from ``features``.
    """
    if lhs_variable not in _VALID_LHS:
        raise ValueError(
            f"lhs_variable must be one of {sorted(_VALID_LHS)}, "
            f"got {lhs_variable!r}"
        )

    source_col = _SOURCE_COLUMN[lhs_variable]
    if source_col not in features.columns:
        raise ValueError(
            f"features DataFrame missing required column {source_col!r} "
            f"for lhs_variable={lhs_variable!r}; "
            f"got columns {list(features.columns)}"
        )

    source = features[source_col].astype(float)

    if lhs_variable == "ev_level":
        result = source.rename("ev_level")
        logger.info(
            "polymarket LHS: ev_level, %d observations, "
            "mean=%.6f, std=%.6f",
            len(result), float(result.mean()), float(result.std()),
        )
    else:
        result = source.diff().rename(lhs_variable)
        n_nonzero = int((result.dropna() != 0).sum())
        n_total = int(result.dropna().shape[0])
        zero_frac = 1.0 - n_nonzero / max(n_total, 1)
        logger.info(
            "polymarket LHS: %s, %d observations, "
            "zero-inflation=%.1f%% (%d/%d nonzero), std=%.6f",
            lhs_variable,
            n_total,
            100.0 * zero_frac,
            n_nonzero,
            n_total,
            float(result.std()),
        )

    return result
