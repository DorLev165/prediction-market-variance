"""
lag_select — Lag-order selection for the reverse ARDL model.

Same grid-search algorithm as :mod:`src.model.lag_select` but applied to
the reverse model's four regressor groups (delta_lhs, realized_var,
log_return, abs_return) via :func:`fit_reverse_ardl`.
"""

from __future__ import annotations

import itertools
import logging
import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from src.model.lag_select import Criterion, _VALID_CRITERIA
from src.model.reverse.fit import ReverseFitResult, fit_reverse_ardl
from src.model.reverse.spec import ReverseARDLSpec

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ReverseLagBounds:
    """Inclusive upper bounds for the reverse model's 4-D lag search grid."""

    p_max: int   # delta_lhs
    q_max: int   # realized_var
    r_max: int   # log_return
    s_max: int   # abs_return

    def __post_init__(self) -> None:
        for name in ("p_max", "q_max", "r_max", "s_max"):
            val = getattr(self, name)
            if not isinstance(val, int) or val < 0:
                raise ValueError(f"{name} must be a non-negative int, got {val!r}")

    def grid_size(self) -> int:
        return (
            (self.p_max + 1)
            * (self.q_max + 1)
            * (self.r_max + 1)
            * (self.s_max + 1)
        )


@dataclass
class ReverseLagSelectionResult:
    """Outcome of :func:`select_reverse_lags`."""

    spec: ReverseARDLSpec
    criterion: Criterion
    criterion_value: float
    candidates: pd.DataFrame
    bounds: ReverseLagBounds
    search_mode: Literal["exhaustive", "sequential"]


def select_reverse_lags(
    features: pd.DataFrame,
    bounds: ReverseLagBounds,
    *,
    criterion: Criterion = "bic",
    search: Literal["exhaustive", "sequential"] = "exhaustive",
    lhs_column: str = "delta_ev",
) -> ReverseLagSelectionResult:
    """Grid-search over lag orders for the reverse ARDL.

    All candidate fits use ``se_type="nonrobust"`` and
    ``compute_diagnostics=False`` for speed (information criteria depend
    only on the log-likelihood, not on SE type).

    Args:
        features: Feature frame for the reverse model.
        bounds: Upper limits for each group.
        criterion: ``"bic"`` (default), ``"aic"``, ``"hqic"``, or ``"adj_r2"``.
        search: ``"exhaustive"`` (default) or ``"sequential"``.
        lhs_column: Name of the LHS column.

    Returns:
        A :class:`ReverseLagSelectionResult`.

    Raises:
        ValueError: On unknown criterion / search, or if no candidate
            spec survives the sample-size check.
    """
    if criterion not in _VALID_CRITERIA:
        raise ValueError(
            f"criterion must be one of {sorted(_VALID_CRITERIA)}, "
            f"got {criterion!r}"
        )
    if search not in ("exhaustive", "sequential"):
        raise ValueError(
            f"search must be 'exhaustive' or 'sequential', got {search!r}"
        )

    if search == "exhaustive":
        candidates = _score_grid(features, bounds, lhs_column=lhs_column)
    else:
        candidates = _score_sequential(
            features, bounds, criterion=criterion, lhs_column=lhs_column,
        )

    survived = candidates[candidates["converged"]]
    if survived.empty:
        raise ValueError(
            f"no reverse ARDL spec could be fitted; "
            f"bounds={bounds}, n_candidates={len(candidates)}"
        )

    best_row = survived.loc[survived[criterion].idxmin()]
    best_spec = ReverseARDLSpec(
        p=int(best_row["p"]),
        q=int(best_row["q"]),
        r=int(best_row["r"]),
        s=int(best_row["s"]),
    )

    reported_value = float(best_row[criterion])
    if criterion == "adj_r2":
        reported_value = -reported_value

    logger.info(
        "Reverse lag selection (%s, %s): best=%s %s=%.4f over %d candidates "
        "(%d converged)",
        search, criterion,
        best_spec.as_tuple(), criterion, reported_value,
        len(candidates), int(survived.shape[0]),
    )

    return ReverseLagSelectionResult(
        spec=best_spec,
        criterion=criterion,
        criterion_value=reported_value,
        candidates=candidates.reset_index(drop=True),
        bounds=bounds,
        search_mode=search,
    )


# ── Scoring helpers ──────────────────────────────────────────────────────


def _score_single(
    features: pd.DataFrame,
    spec: ReverseARDLSpec,
    *,
    lhs_column: str,
) -> dict | None:
    """Fit one reverse ARDL candidate; ``None`` on failure."""
    try:
        result: ReverseFitResult = fit_reverse_ardl(
            features,
            spec,
            se_type="nonrobust",
            lhs_column=lhs_column,
            compute_diagnostics=False,
        )
    except ValueError as exc:
        logger.debug(
            "reverse lag_select: spec %s rejected: %s",
            spec.as_tuple(), exc,
        )
        return None
    return {
        "p": spec.p,
        "q": spec.q,
        "r": spec.r,
        "s": spec.s,
        "n": result.diagnostics.n_obs,
        "k": result.diagnostics.n_params,
        "aic": float(result.aic),
        "bic": float(result.bic),
        "hqic": float(result.hqic),
        "adj_r2": float(-result.adj_r_squared),
        "converged": True,
    }


_FAIL_ROW_TEMPLATE: dict = {
    "n": np.nan, "k": np.nan,
    "aic": np.nan, "bic": np.nan, "hqic": np.nan,
    "adj_r2": np.nan,
    "converged": False,
}


def _score_grid(
    features: pd.DataFrame,
    bounds: ReverseLagBounds,
    *,
    lhs_column: str,
) -> pd.DataFrame:
    """Exhaustive grid over the 4-D lag space."""
    rows: list[dict] = []
    for p, q, r, s in itertools.product(
        range(bounds.p_max + 1),
        range(bounds.q_max + 1),
        range(bounds.r_max + 1),
        range(bounds.s_max + 1),
    ):
        spec = ReverseARDLSpec(p=p, q=q, r=r, s=s)
        scored = _score_single(features, spec, lhs_column=lhs_column)
        if scored is None:
            rows.append({"p": p, "q": q, "r": r, "s": s, **_FAIL_ROW_TEMPLATE})
        else:
            rows.append(scored)
    return pd.DataFrame(rows)


def _score_sequential(
    features: pd.DataFrame,
    bounds: ReverseLagBounds,
    *,
    criterion: Criterion,
    lhs_column: str,
) -> pd.DataFrame:
    """Forward search: fix previous best, scan one group at a time."""
    rows: list[dict] = []
    best = {"p": 0, "q": 0, "r": 0, "s": 0}

    order = [
        ("p", bounds.p_max),
        ("q", bounds.q_max),
        ("r", bounds.r_max),
        ("s", bounds.s_max),
    ]

    for group_key, group_max in order:
        stage_best_val = math.inf
        stage_best_lag = best[group_key]
        for lag in range(group_max + 1):
            trial = dict(best)
            trial[group_key] = lag
            spec = ReverseARDLSpec(**trial)
            scored = _score_single(features, spec, lhs_column=lhs_column)
            if scored is None:
                rows.append({**trial, **_FAIL_ROW_TEMPLATE})
                continue
            rows.append(scored)
            if scored[criterion] < stage_best_val:
                stage_best_val = scored[criterion]
                stage_best_lag = lag
        best[group_key] = stage_best_lag

    return pd.DataFrame(rows)
