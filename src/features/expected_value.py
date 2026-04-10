"""
expected_value — Expected value of outcome per model interval (D-019).

Role
----
Computes ``EV_k = E[X]`` per model interval from the resampled
Polymarket outcome probabilities, dispatched on the same
``variance_method`` config key as :mod:`news_var`:

- **"bernoulli"** (binary markets): with the conventional coding
  ``Yes = 1`` and ``No = 0``, ``EV_k = 1·p_yes_k + 0·p_no_k = p_yes_k``.
  No floor.

- **"bin_corrected"** (scalar/multi-bin markets): ``EV_k = Σ p_i · x_i``
  with ``x_i = (a_i + b_i)/2``. This is **exactly** the ``μ`` quantity
  used inside :func:`src.features.news_var._news_var_bin_corrected`,
  by design — the cross-invariant that the two features agree on this
  shared midpoint is asserted in ``tests/features/test_expected_value.py``.

Design decision (D-019)
-----------------------
EV enters the Phase 3 ARDL as a fourth regressor group alongside
RealizedVar, NewsVar, and Entropy. The dispatch key is shared with
NewsVar so the two features can never silently disagree on market type.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from src.utils.time_grid import TimeGrid
from src.utils.validation import validate_probability_frame

logger = logging.getLogger(__name__)

_VALID_METHODS = frozenset({"bernoulli", "bin_corrected"})


def compute_expected_value(
    resampled_probs: pd.DataFrame,
    cfg: dict,
    grid: TimeGrid,
    *,
    bin_edges: np.ndarray | None = None,
) -> pd.Series:
    """Expected value of outcome per model interval.

    Args:
        resampled_probs: DataFrame indexed by ``grid.right_edges`` (one
            row per model interval). For ``bernoulli`` it must carry a
            ``"p_yes"`` column. For ``bin_corrected`` the number of
            columns must equal ``len(bin_edges) - 1``.
        cfg: Parsed config dict. Reads
            ``cfg["features"]["news_var"]["variance_method"]`` — the
            *same* key as NewsVar, by design.
        grid: The shared :class:`TimeGrid`.
        bin_edges: Required when ``variance_method="bin_corrected"``.
            Shape ``(n_bins + 1,)``, strictly increasing.

    Returns:
        A ``pd.Series`` named ``"expected_value"``, indexed by
        ``grid.right_edges`` (length ``grid.n_intervals``).

    Raises:
        ValueError: On unknown method, missing/mismatched bin edges,
            malformed probability frame, or index mismatch.
    """
    method = cfg.get("features", {}).get("news_var", {}).get("variance_method")
    if method not in _VALID_METHODS:
        raise ValueError(
            f"cfg.features.news_var.variance_method must be one of "
            f"{sorted(_VALID_METHODS)}, got {method!r}"
        )

    if not resampled_probs.index.equals(grid.right_edges):
        raise ValueError(
            "resampled_probs.index must equal grid.right_edges; "
            f"got len(probs)={len(resampled_probs)}, "
            f"len(grid)={grid.n_intervals}"
        )

    if method == "bernoulli":
        if "p_yes" not in resampled_probs.columns:
            raise ValueError(
                "variance_method='bernoulli' requires a 'p_yes' column in "
                "resampled_probs"
            )
        validate_probability_frame(
            resampled_probs,
            required_cols=("p_yes", "p_no") if "p_no" in resampled_probs.columns
            else ("p_yes",),
            allow_nan=True,
        )
        ev = resampled_probs["p_yes"].astype(float).rename("expected_value")
    else:  # bin_corrected
        if bin_edges is None:
            raise ValueError(
                "variance_method='bin_corrected' requires bin_edges "
                "(shape (n_bins+1,))"
            )
        bin_edges_arr = np.asarray(bin_edges, dtype=float)
        if bin_edges_arr.ndim != 1 or bin_edges_arr.shape[0] < 2:
            raise ValueError(
                f"bin_edges must be 1-D with shape (n_bins+1,), "
                f"got shape {bin_edges_arr.shape}"
            )
        if not np.all(np.diff(bin_edges_arr) > 0):
            raise ValueError("bin_edges must be strictly increasing")
        n_bins = bin_edges_arr.shape[0] - 1
        if resampled_probs.shape[1] != n_bins:
            raise ValueError(
                f"resampled_probs has {resampled_probs.shape[1]} columns, "
                f"but bin_edges implies {n_bins} bins"
            )
        validate_probability_frame(
            resampled_probs,
            required_cols=tuple(resampled_probs.columns),
            allow_nan=True,
        )
        midpoints = 0.5 * (bin_edges_arr[:-1] + bin_edges_arr[1:])
        probs_mat = resampled_probs.to_numpy(dtype=float)
        row_has_nan = np.any(np.isnan(probs_mat), axis=1)
        safe_probs = np.where(np.isnan(probs_mat), 0.0, probs_mat)
        ev_vals = safe_probs @ midpoints
        ev_vals[row_has_nan] = np.nan
        ev = pd.Series(ev_vals, index=resampled_probs.index, name="expected_value")

    ev.name = "expected_value"
    ev.index.name = "timestamp"
    logger.debug(
        "ExpectedValue (%s): n=%d, leading_nan=%d, finite_min=%.6g, finite_max=%.6g",
        method,
        len(ev),
        int(ev.isna().sum()),
        float(ev.dropna().min()) if ev.notna().any() else float("nan"),
        float(ev.dropna().max()) if ev.notna().any() else float("nan"),
    )
    return ev
