"""
entropy — Shannon entropy per model interval.

Role
----
Computes Shannon entropy for each model interval from the resampled
Polymarket outcome probabilities:

    H_k = -Σ p_i^(k) · log(p_i^(k))

The log base is configurable via ``cfg["features"]["entropy"]["log_base"]``
(``"natural"`` / ``"2"`` / ``"10"``; default natural log, nats).
Zero-probability bins are handled via ``cfg["features"]["entropy"]["p_floor"]``:
a small positive value clips the probability matrix from below before the
``log`` is taken, avoiding ``log(0) = -inf``. If the floor is ``None``,
zero entries are silently treated as contributing 0 (since ``0·log(1) = 0``).

Design note (D-018)
-------------------
The entropy floor is **separate** from the NewsVar/ExpectedValue treatment.
NewsVar's Bernoulli branch has no floor because ``p·(1−p)`` is well-defined
at the boundary (equals 0). ``log(p)`` is *not* well-defined at 0, so the
entropy floor is still required even in a binary market.
"""

from __future__ import annotations

import logging
from typing import Callable

import numpy as np
import pandas as pd

from src.utils.time_grid import TimeGrid
from src.utils.validation import validate_probability_frame

logger = logging.getLogger(__name__)

_LOG_FNS: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "natural": np.log,
    "2": np.log2,
    "10": np.log10,
}


def compute_entropy(
    resampled_probs: pd.DataFrame,
    cfg: dict,
    grid: TimeGrid,
) -> pd.Series:
    """Shannon entropy per model interval.

    Args:
        resampled_probs: DataFrame indexed by ``grid.right_edges``. At
            minimum contains columns ``"p_yes"`` and ``"p_no"`` for a
            binary market; more columns are permitted for multi-bin.
        cfg: Parsed config dict. Reads
            ``cfg["features"]["entropy"]["log_base"]`` and
            ``cfg["features"]["entropy"]["p_floor"]``.
        grid: The shared :class:`TimeGrid` (used for the index check).

    Returns:
        A ``pd.Series`` named ``"entropy"``, indexed by
        ``grid.right_edges`` (length ``grid.n_intervals``). Rows where
        any probability column is ``NaN`` yield ``NaN`` in the output.

    Raises:
        ValueError: On unknown log base, malformed probabilities, or
            index mismatch against the grid.
    """
    ent_cfg = cfg.get("features", {}).get("entropy", {})
    log_base = ent_cfg.get("log_base", "natural")
    if log_base not in _LOG_FNS:
        raise ValueError(
            f"cfg.features.entropy.log_base must be one of "
            f"{sorted(_LOG_FNS)}, got {log_base!r}"
        )
    log_fn = _LOG_FNS[log_base]
    p_floor = ent_cfg.get("p_floor", 1e-10)
    if p_floor is not None:
        p_floor = float(p_floor)
        if not (0.0 < p_floor < 1.0):
            raise ValueError(
                f"cfg.features.entropy.p_floor must be in (0, 1), got {p_floor!r}"
            )

    if not resampled_probs.index.equals(grid.right_edges):
        raise ValueError(
            "resampled_probs.index must equal grid.right_edges; "
            f"got len(probs)={len(resampled_probs)}, "
            f"len(grid)={grid.n_intervals}"
        )
    validate_probability_frame(
        resampled_probs,
        required_cols=tuple(resampled_probs.columns),
        allow_nan=True,
    )

    probs = resampled_probs.to_numpy(dtype=float)
    row_has_nan = np.any(np.isnan(probs), axis=1)

    if p_floor is not None:
        clipped = np.clip(probs, p_floor, 1.0)
    else:
        # Silently replace 0 with 1 so that 0 * log(1) == 0, leaving
        # strictly-positive entries untouched.
        clipped = np.where(probs <= 0.0, 1.0, probs)

    # NaN-safe suppression: rows with NaN get replaced so arithmetic does
    # not warn, then the result is NaN-masked below.
    clipped = np.where(np.isnan(clipped), 1.0, clipped)

    h = -np.sum(clipped * log_fn(clipped), axis=1)
    h[row_has_nan] = np.nan

    series = pd.Series(h, index=resampled_probs.index, name="entropy")
    series.index.name = "timestamp"
    logger.debug(
        "Entropy (log_base=%s): n=%d, leading_nan=%d, finite_min=%.6g, finite_max=%.6g",
        log_base,
        len(series),
        int(series.isna().sum()),
        float(series.dropna().min()) if series.notna().any() else float("nan"),
        float(series.dropna().max()) if series.notna().any() else float("nan"),
    )
    return series
