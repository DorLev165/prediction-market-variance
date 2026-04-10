"""
news_var — NewsVar per model interval.

Role
----
Computes ``NewsVar_k`` per model interval using one of two methods,
dispatched on ``cfg["features"]["news_var"]["variance_method"]``:

- **"bernoulli"** (binary markets, D-010): ``NewsVar_k = p_yes_k * (1 - p_yes_k)``.
  No floor, no epsilon — ``p=0`` and ``p=1`` are valid certainty states
  with variance exactly 0 (D-018).

- **"bin_corrected"** (scalar/multi-bin markets): uniform-within-bin
  corrected variance
  ``NewsVar_k = Σ p_i · [(x_i − μ)² + (b_i − a_i)² / 12]``
  with bin midpoints ``x_i = (a_i + b_i)/2`` and
  ``μ = Σ p_i · x_i``. The caller must supply ``bin_edges``. For
  scalar markets this is the *only* branch that ever runs; for the
  current binary NFLX market it is exercised only by unit tests.

Design decisions
----------------
- **D-009** — This module consumes an already-resampled grid-indexed
  probability frame, not raw Polymarket ticks. Time-bucketing lives in
  :class:`TimeGrid.resample_last`.
- **D-010** — Bernoulli ``p(1-p)`` is the correct dispersion measure for
  a binary random variable and supersedes D-007.
- **D-018** — No epsilon floor in the Bernoulli branch.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from src.utils.time_grid import TimeGrid
from src.utils.validation import validate_probability_frame

logger = logging.getLogger(__name__)

_VALID_METHODS = frozenset({"bernoulli", "bin_corrected"})


def compute_news_var(
    resampled_probs: pd.DataFrame,
    cfg: dict,
    grid: TimeGrid,
    *,
    bin_edges: np.ndarray | None = None,
) -> pd.Series:
    """Dispatch NewsVar computation on the configured ``variance_method``.

    Args:
        resampled_probs: DataFrame indexed by ``grid.right_edges`` (one
            row per model interval). For ``bernoulli`` it must carry
            columns ``"p_yes"`` and ``"p_no"``. For ``bin_corrected`` it
            may carry any number of columns whose count matches
            ``len(bin_edges) - 1``; each column is one bin's
            probability series on the grid.
        cfg: Parsed config dict. Reads
            ``cfg["features"]["news_var"]["variance_method"]``.
        grid: The shared :class:`TimeGrid` (used only for the index
            alignment assertion).
        bin_edges: Required when ``variance_method="bin_corrected"``.
            Shape ``(n_bins + 1,)``, strictly increasing. Ignored
            otherwise.

    Returns:
        A ``pd.Series`` named ``"news_var"``, indexed by
        ``grid.right_edges`` (length ``grid.n_intervals``).

    Raises:
        ValueError: On unknown method, missing/mismatched bin edges, or
            malformed probability frame.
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
        validate_probability_frame(
            resampled_probs,
            required_cols=("p_yes", "p_no"),
            allow_nan=True,  # leading NaNs are legal before first tick
        )
        nv = _news_var_bernoulli(resampled_probs["p_yes"])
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
        probs_mat = resampled_probs.to_numpy(dtype=float)
        nv_vals = _news_var_bin_corrected(probs_mat, bin_edges_arr)
        nv = pd.Series(nv_vals, index=resampled_probs.index, name="news_var")

    nv.name = "news_var"
    nv.index.name = "timestamp"
    logger.debug(
        "NewsVar (%s): n=%d, leading_nan=%d, finite_min=%.6g, finite_max=%.6g",
        method,
        len(nv),
        int(nv.isna().sum()),
        float(nv.dropna().min()) if nv.notna().any() else float("nan"),
        float(nv.dropna().max()) if nv.notna().any() else float("nan"),
    )
    return nv


# ── Private helpers ──────────────────────────────────────────────────────


def _news_var_bernoulli(p_yes: pd.Series) -> pd.Series:
    """NewsVar = p_yes * (1 - p_yes) for a binary market (D-010, D-018).

    No floor is applied — exact 0 and exact 1 are valid certainty states
    and give exactly 0 variance.
    """
    return (p_yes * (1.0 - p_yes)).rename("news_var")


def _news_var_bin_corrected(
    probs: np.ndarray,
    bin_edges: np.ndarray,
) -> np.ndarray:
    """Uniform-within-bin corrected variance for a multi-bin market.

    Args:
        probs: Shape ``(n_intervals, n_bins)``. May contain NaNs in
            leading rows; intervals with any NaN yield NaN.
        bin_edges: Shape ``(n_bins + 1,)``, strictly increasing.

    Returns:
        Shape ``(n_intervals,)`` float array. Entries with any NaN
        probability are NaN; all other entries are non-negative.
    """
    midpoints = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    widths = bin_edges[1:] - bin_edges[:-1]
    within_per_bin = (widths * widths) / 12.0

    # Mask rows with any NaN so we can compute safely and restore NaNs after.
    row_has_nan = np.any(np.isnan(probs), axis=1)
    safe_probs = np.where(np.isnan(probs), 0.0, probs)

    mu = safe_probs @ midpoints                                    # (n_intervals,)
    # Between-bin variance.
    between = np.sum(
        safe_probs * (midpoints[None, :] - mu[:, None]) ** 2, axis=1
    )
    # Within-bin correction (weighted by probability mass).
    within = safe_probs @ within_per_bin                           # (n_intervals,)
    result = between + within

    result[row_has_nan] = np.nan
    return result
