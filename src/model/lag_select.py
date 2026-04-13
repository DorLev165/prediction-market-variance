"""
lag_select — AIC / BIC lag-order selection for the ARDL model.

Role
----
Chooses the per-group lag orders ``(p, q, r, s)`` for the ARDL by
minimising an information criterion (AIC or BIC) over a 4-D search grid
bounded by ``cfg.model.max_lags``. Returns both the chosen spec and the
full candidate table, so a future walk-forward backtester (D-025) can
either re-select lags on every training window or freeze them once and
re-fit on subsequent windows.

Design decisions
----------------
- **D-019** — Four regressor groups: RV (``p``), NewsVar (``q``), Entropy
  (``r``), ExpectedValue (``s``).
- **D-020** — Default ceilings ``(p=5, q=3, r=3, s=3)``; default criterion
  is ``"bic"`` at n ≈ 168. An exhaustive grid is the default; a sequential
  forward search is retained behind the ``sequential=True`` flag for the
  future walk-forward path where exhaustive search on every training
  window would be too slow.
- **D-025** — Every candidate fit is run with ``se_type="nonrobust"``
  (classical OLS SEs) because (a) information criteria only depend on the
  log-likelihood, not on SE type, and (b) HAC SE computation adds cost to
  an already-hot inner loop.

Implemented in: Phase 3
"""

from __future__ import annotations

import itertools
import logging
import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from src.model.ardl import (
    ARDLSpec,
    ARDLFitResult,
    LHSTransform,
    fit_ardl,
)

logger = logging.getLogger(__name__)

Criterion = Literal["aic", "bic", "hqic", "adj_r2"]

# AIC / BIC / HQIC are minimised; adj_r2 is *maximised*. The selection
# code negates adj_r2 internally so the same `idxmin` path works for all.
_VALID_CRITERIA: frozenset[str] = frozenset({"aic", "bic", "hqic", "adj_r2"})


@dataclass(frozen=True)
class LagBounds:
    """Inclusive upper bounds for the 4-D lag search grid."""

    p_max: int
    q_max: int
    r_max: int
    s_max: int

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
class LagSelectionResult:
    """Outcome of :func:`select_lags`."""

    spec: ARDLSpec
    criterion: Criterion
    criterion_value: float
    candidates: pd.DataFrame  # columns: p, q, r, s, n, k, aic, bic, hqic, converged
    bounds: LagBounds
    search_mode: Literal["exhaustive", "sequential"]


def select_lags(
    features: pd.DataFrame,
    bounds: LagBounds,
    *,
    criterion: Criterion = "bic",
    search: Literal["exhaustive", "sequential"] = "exhaustive",
    lhs_transform: LHSTransform = "log1p",
) -> LagSelectionResult:
    """Grid-search over lag orders and return the best ARDL spec.

    For the **exhaustive** search, every cell of the 4-D grid
    ``[0..p_max] × [0..q_max] × [0..r_max] × [0..s_max]`` is fitted and
    scored. For the **sequential** search, the spec is built up one group
    at a time (``p`` → ``q`` → ``r`` → ``s``), at each step fixing the
    previously chosen orders and scanning the next group's candidates.
    Sequential mode is faster but not guaranteed to find the global
    optimum; it is reserved for the future walk-forward path.

    All candidate fits use :func:`src.model.ardl.fit_ardl` with
    ``se_type="nonrobust"`` (see module docstring).

    Args:
        features: Aligned feature DataFrame (same shape expected by
            :func:`src.model.ardl.build_design_matrix`).
        bounds: :class:`LagBounds` upper limits for each group.
        criterion: ``"bic"`` (default) or ``"aic"``.
        search: ``"exhaustive"`` (default) or ``"sequential"``.
        lhs_transform: Forwarded to :func:`fit_ardl`.

    Returns:
        A :class:`LagSelectionResult`.

    Raises:
        ValueError: On unknown criterion / search mode, or if no candidate
            spec survives the design-matrix sample-size check.
    """
    if criterion not in _VALID_CRITERIA:
        raise ValueError(
            f"criterion must be one of {sorted(_VALID_CRITERIA)}, got {criterion!r}"
        )
    if search not in ("exhaustive", "sequential"):
        raise ValueError(
            f"search must be 'exhaustive' or 'sequential', got {search!r}"
        )

    if search == "exhaustive":
        candidates = _score_grid(
            features, bounds, lhs_transform=lhs_transform
        )
    else:
        candidates = _score_sequential(
            features, bounds, criterion=criterion, lhs_transform=lhs_transform
        )

    survived = candidates[candidates["converged"]]
    if survived.empty:
        raise ValueError(
            f"no ARDL spec in the search grid could be fitted on the given "
            f"features (every candidate failed the sample-size check). "
            f"bounds={bounds}, n_candidates={len(candidates)}"
        )

    best_row = survived.loc[survived[criterion].idxmin()]
    best_spec = ARDLSpec(
        p=int(best_row["p"]),
        q=int(best_row["q"]),
        r=int(best_row["r"]),
        s=int(best_row["s"]),
    )
    # adj_r2 is stored negated; report the natural value in the log.
    reported_value = float(best_row[criterion])
    if criterion == "adj_r2":
        reported_value = -reported_value
    logger.info(
        "Lag selection (%s, %s): best=%s %s=%.4f over %d candidates "
        "(%d converged)",
        search,
        criterion,
        best_spec.as_tuple(),
        criterion,
        reported_value,
        len(candidates),
        int(survived.shape[0]),
    )

    return LagSelectionResult(
        spec=best_spec,
        criterion=criterion,
        criterion_value=reported_value,
        candidates=candidates.reset_index(drop=True),
        bounds=bounds,
        search_mode=search,
    )


def select_lags_from_config(
    features: pd.DataFrame,
    cfg: dict,
) -> LagSelectionResult:
    """Config-driven wrapper around :func:`select_lags`.

    Reads from ``cfg['model']``:
        - ``max_lags.realized_var``  (= ``p_max``)
        - ``max_lags.news_var``      (= ``q_max``)
        - ``max_lags.entropy``       (= ``r_max``)
        - ``max_lags.expected_value``(= ``s_max``)
        - ``lag_selection_criterion`` (``"aic"`` or ``"bic"``)
        - ``lag_search``             (``"exhaustive"`` or ``"sequential"``)
        - ``lhs_transform``          (forwarded to ``fit_ardl``)

    Args:
        features: Aligned feature DataFrame.
        cfg: Parsed config dict.

    Returns:
        A :class:`LagSelectionResult`.
    """
    model_cfg = cfg.get("model") or {}
    max_lags = model_cfg.get("max_lags") or {}
    try:
        bounds = LagBounds(
            p_max=int(max_lags["realized_var"]),
            q_max=int(max_lags["news_var"]),
            r_max=int(max_lags["entropy"]),
            s_max=int(max_lags["expected_value"]),
        )
    except KeyError as exc:
        raise ValueError(
            f"cfg.model.max_lags missing required key: {exc.args[0]!r}"
        ) from exc

    criterion = model_cfg.get("lag_selection_criterion", "bic")
    search = model_cfg.get("lag_search", "exhaustive")
    lhs_transform = model_cfg.get("lhs_transform", "log1p")

    return select_lags(
        features,
        bounds,
        criterion=criterion,
        search=search,
        lhs_transform=lhs_transform,
    )


# ── Scoring helpers ──────────────────────────────────────────────────────


def _score_single(
    features: pd.DataFrame,
    spec: ARDLSpec,
    *,
    lhs_transform: LHSTransform,
) -> dict | None:
    """Fit one ARDL candidate and extract ``(aic, bic)``; ``None`` on failure."""
    try:
        result: ARDLFitResult = fit_ardl(
            features,
            spec,
            se_type="nonrobust",
            lhs_transform=lhs_transform,
            compute_diagnostics=False,
        )
    except ValueError as exc:
        logger.debug("lag_select: spec %s rejected: %s", spec.as_tuple(), exc)
        return None
    return {
        "p": spec.p,
        "q": spec.q,
        "r": spec.r,
        "s": spec.s,
        "n": int(result.diagnostics.n_obs),
        "k": int(result.diagnostics.n_params),
        "aic": float(result.aic),
        "bic": float(result.bic),
        "hqic": float(result.hqic),
        # Stored as the *negative* of adj R² so the same `idxmin` path
        # used by AIC/BIC/HQIC also picks the highest adj R² spec.
        "adj_r2": float(-result.adj_r_squared),
        "converged": True,
    }


def _score_grid(
    features: pd.DataFrame,
    bounds: LagBounds,
    *,
    lhs_transform: LHSTransform,
) -> pd.DataFrame:
    """Exhaustive grid over the 4-D lag space."""
    rows: list[dict] = []
    for p, q, r, s in itertools.product(
        range(bounds.p_max + 1),
        range(bounds.q_max + 1),
        range(bounds.r_max + 1),
        range(bounds.s_max + 1),
    ):
        spec = ARDLSpec(p=p, q=q, r=r, s=s)
        scored = _score_single(features, spec, lhs_transform=lhs_transform)
        if scored is None:
            rows.append(
                {
                    "p": p, "q": q, "r": r, "s": s,
                    "n": np.nan, "k": np.nan,
                    "aic": np.nan, "bic": np.nan, "hqic": np.nan,
                    "adj_r2": np.nan,
                    "converged": False,
                }
            )
        else:
            rows.append(scored)
    return pd.DataFrame(rows)


def _score_sequential(
    features: pd.DataFrame,
    bounds: LagBounds,
    *,
    criterion: Criterion,
    lhs_transform: LHSTransform,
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
            spec = ARDLSpec(p=trial["p"], q=trial["q"], r=trial["r"], s=trial["s"])
            scored = _score_single(features, spec, lhs_transform=lhs_transform)
            if scored is None:
                rows.append(
                    {
                        **trial,
                        "n": np.nan, "k": np.nan,
                        "aic": np.nan, "bic": np.nan, "hqic": np.nan,
                        "converged": False,
                    }
                )
                continue
            rows.append(scored)
            if scored[criterion] < stage_best_val:
                stage_best_val = scored[criterion]
                stage_best_lag = lag
        best[group_key] = stage_best_lag

    return pd.DataFrame(rows)
