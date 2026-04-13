"""
pipeline — End-to-end ARDL run: ingest → features → lag-select → fit.

Role
----
Single entry point that ties Phases 1–3 together for a full ARDL run on
one event. Callers configure which event to run against by editing
``cfg["active_event_id"]`` in ``config.yaml``; the resolver in
:mod:`src.utils.config` then injects the event's polymarket / stock
fields into the blocks that the data-layer modules read. No code
changes are needed to swap between NFLX, AAPL, TSLA, etc — only a
single-line config edit.

Stages
------
1. **TimeGrid construction** — :meth:`TimeGrid.from_config` with either
   the dev-default ``sliding_now`` anchor (D-014) or the production
   ``announcement`` anchor.
2. **Data ingestion** — :func:`src.data.polymarket.fetch_probability_history`
   for Polymarket Yes/No ticks and :func:`src.data.stock.fetch_stock_bars`
   +  :func:`src.data.stock.compute_log_returns` for the equity.
3. **Resampling** — :meth:`TimeGrid.resample_last` puts irregular
   Polymarket ticks onto the grid's right edges.
4. **Feature engineering** — :func:`src.features.realised_var.compute_realised_variance`,
   :func:`src.features.news_var.compute_news_var`,
   :func:`src.features.entropy.compute_entropy`,
   :func:`src.features.expected_value.compute_expected_value`.
5. **Lag selection** — :func:`src.model.lag_select.select_lags_from_config`
   (AIC / BIC / HQIC over an exhaustive or sequential search).
6. **ARDL fit** — :func:`src.model.ardl.fit_ardl_from_config` with HAC
   Newey-West SEs by default (D-021) and a ``log1p`` LHS transform (D-023).

Test hook
---------
Callers (especially unit tests) can bypass stages 2–4 by passing
``features_override`` — a pre-built feature frame indexed by
``grid.right_edges`` with the four required columns. This keeps the
pipeline testable without any network I/O.

Implemented in: Phase 4
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Literal

import pandas as pd

from src.data.polymarket import fetch_probability_history
from src.data.stock import compute_log_returns, fetch_stock_bars
from src.features.entropy import compute_entropy
from src.features.expected_value import compute_expected_value
from src.features.news_var import compute_news_var
from src.features.realised_var import compute_realised_variance
from src.model.ardl import ARDLFitResult, fit_ardl_from_config
from src.model.lag_select import LagSelectionResult, select_lags_from_config
from src.utils.time_grid import AnchorMode, TimeGrid

logger = logging.getLogger(__name__)


# ── Result container ─────────────────────────────────────────────────────


@dataclass
class PipelineResult:
    """The full artifact bundle from one :func:`run_pipeline` invocation.

    Attributes:
        event_id: The ``active_event_id`` this run targeted.
        ticker: The equity symbol (e.g. ``"NFLX"``).
        grid: The :class:`TimeGrid` used for the run.
        features: Aligned feature frame indexed by ``grid.right_edges``
            with columns ``realized_var``, ``news_var``, ``entropy``,
            ``expected_value``.
        lag_selection: The :class:`LagSelectionResult` from the
            information-criterion search.
        fit: The :class:`ARDLFitResult` from the final fit at the
            selected spec.
        cfg: A deep copy of the resolved config dict that drove the run
            (carries ``cfg["active_event"]`` and the resolved
            ``polymarket`` / ``stock`` blocks).
        anchor: Which :class:`TimeGrid` anchor mode was used.
    """

    event_id: str
    ticker: str
    grid: TimeGrid
    features: pd.DataFrame
    lag_selection: LagSelectionResult
    fit: ARDLFitResult
    cfg: dict = field(repr=False)
    anchor: AnchorMode = "sliding_now"


# ── Public entry point ──────────────────────────────────────────────────


def run_pipeline(
    cfg: dict,
    *,
    anchor: AnchorMode = "sliding_now",
    now: pd.Timestamp | None = None,
    features_override: pd.DataFrame | None = None,
) -> PipelineResult:
    """Run the full ARDL pipeline for the currently active event.

    Args:
        cfg: A resolved config dict (as returned by
            :func:`src.utils.config.load_config`). Must expose the
            ``active_event`` key plus the standard ``polymarket``,
            ``stock``, ``timeline``, ``features``, and ``model`` blocks.
        anchor: TimeGrid anchor mode. ``"sliding_now"`` (dev default,
            D-014) pins the right edge to the most recent
            ``dt_model_s``-aligned floor of ``now``; ``"announcement"``
            pins the right edge to the active event's announcement
            timestamp (production).
        now: Override for ``pd.Timestamp.utcnow()`` when
            ``anchor="sliding_now"``. Tests should always pass this.
        features_override: Optional pre-built feature frame that bypasses
            stages 2–4 (data ingestion, resampling, feature engineering).
            Must be indexed by ``grid.right_edges`` and contain the four
            required feature columns. Used by unit tests to avoid network
            I/O.

    Returns:
        A :class:`PipelineResult` carrying every intermediate and final
        artifact — ready to hand off to :mod:`src.report`.

    Raises:
        ValueError: If ``cfg`` is missing required keys, if the data
            layer returns an empty frame, if the features frame cannot
            be aligned to the grid, or if the ARDL sample is too small
            for any candidate spec.
    """
    active = cfg.get("active_event")
    if not isinstance(active, dict):
        raise ValueError(
            "cfg is missing the resolved 'active_event' block; "
            "load config via src.utils.config.load_config"
        )
    event_id = active["event_id"]
    ticker = active["ticker"]

    logger.info(
        "pipeline: starting run event_id=%s ticker=%s anchor=%s",
        event_id, ticker, anchor,
    )

    # ── 0. HARD GUARDRAIL: realized-variance sample size ───────────
    # See CLAUDE.md "HARD GUARDRAIL — Realized-Variance Sample Size".
    # Import lazily to avoid an import cycle (src.experiment already
    # imports src.pipeline for PipelineResult).
    from src.experiment import _check_rv_sample_size_guardrail
    _check_rv_sample_size_guardrail(cfg)

    # ── 1. TimeGrid ─────────────────────────────────────────────────
    grid = TimeGrid.from_config(cfg, anchor=anchor, now=now)
    logger.info(
        "pipeline: grid built — start=%s end=%s n_intervals=%d "
        "dt_model_s=%d dt_stock_s=%d",
        grid.start, grid.right_edges[-1], grid.n_intervals,
        grid.dt_model_s, grid.dt_stock_s,
    )

    # ── 2-4. Feature assembly (optionally bypassed by tests) ────────
    if features_override is not None:
        features = _validate_features_override(features_override, grid)
        logger.info(
            "pipeline: using features_override (%d rows, %d cols) — "
            "skipping data ingestion and feature engineering",
            len(features), features.shape[1],
        )
    else:
        features = _ingest_and_build_features(cfg, grid)

    # ── 5. Lag selection ────────────────────────────────────────────
    logger.info("pipeline: lag selection starting")
    lag_result = select_lags_from_config(features, cfg)
    logger.info(
        "pipeline: lag selection done — spec=%s criterion=%s value=%.4f",
        lag_result.spec.as_tuple(),
        lag_result.criterion,
        lag_result.criterion_value,
    )

    # ── 6. ARDL fit at the selected spec ────────────────────────────
    logger.info("pipeline: fitting ARDL at selected spec")
    fit = fit_ardl_from_config(features, cfg, spec=lag_result.spec, grid=grid)
    logger.info(
        "pipeline: fit done — n=%d k=%d R2=%.4f adjR2=%.4f "
        "AIC=%.2f BIC=%.2f HQIC=%.2f DW=%.3f",
        fit.diagnostics.n_obs,
        fit.diagnostics.n_params,
        fit.r_squared,
        fit.adj_r_squared,
        fit.aic,
        fit.bic,
        fit.hqic,
        fit.diagnostics.durbin_watson,
    )

    return PipelineResult(
        event_id=event_id,
        ticker=ticker,
        grid=grid,
        features=features,
        lag_selection=lag_result,
        fit=fit,
        cfg=cfg,
        anchor=anchor,
    )


# ── Feature assembly ────────────────────────────────────────────────────


def _ingest_and_build_features(cfg: dict, grid: TimeGrid) -> pd.DataFrame:
    """Stages 2–4: fetch raw data, resample, compute features, align.

    Returns a DataFrame indexed by ``grid.right_edges`` with the four
    required feature columns in the canonical order.
    """
    # ---- Stock bars + log returns ----
    start_dt = _ts_to_datetime(grid.start)
    end_dt = _ts_to_datetime(grid.right_edges[-1])
    logger.info(
        "pipeline: fetching stock bars %s ... %s (ticker=%s)",
        start_dt, end_dt, cfg["stock"]["ticker"],
    )
    bars = fetch_stock_bars(cfg, start_dt, end_dt)
    log_returns = compute_log_returns(bars)
    logger.info(
        "pipeline: log-return series len=%d range=[%s, %s]",
        len(log_returns),
        log_returns.index[0] if len(log_returns) else "n/a",
        log_returns.index[-1] if len(log_returns) else "n/a",
    )

    # ---- Polymarket ticks + resample onto the grid ----
    start_ts = int(grid.start.timestamp())
    end_ts = int(grid.right_edges[-1].timestamp())
    # fidelity is in minutes; pick a bar spacing finer than dt_model_s.
    fidelity_min = max(1, grid.dt_model_s // 60)
    logger.info(
        "pipeline: fetching Polymarket history [%d, %d] fidelity=%d min",
        start_ts, end_ts, fidelity_min,
    )
    wide = fetch_probability_history(
        cfg, start_ts=start_ts, end_ts=end_ts, interval=None,
        fidelity=fidelity_min,
    )
    resampled = grid.resample_last(wide, value_cols=("p_yes", "p_no"))
    logger.info(
        "pipeline: resampled probs — %d rows, NaN count=%d",
        len(resampled), int(resampled.isna().any(axis=1).sum()),
    )

    # ---- Features ----
    rv = compute_realised_variance(log_returns, grid)
    nv = compute_news_var(resampled, cfg, grid)
    h = compute_entropy(resampled, cfg, grid)
    ev = compute_expected_value(resampled, cfg, grid)

    features = pd.DataFrame(
        {
            "realized_var": rv,
            "news_var": nv,
            "entropy": h,
            "expected_value": ev,
        },
        index=grid.right_edges,
    )
    features.index.name = "timestamp"
    logger.info(
        "pipeline: feature frame assembled — shape=%s leading NaNs=%d",
        features.shape,
        int(features.isna().any(axis=1).sum()),
    )
    return features


def _validate_features_override(
    features: pd.DataFrame, grid: TimeGrid
) -> pd.DataFrame:
    """Validate a caller-supplied features frame against ``grid``.

    Used by the ``features_override`` test hook so synthetic data still
    satisfies the invariants the downstream stages expect.
    """
    required = ("realized_var", "news_var", "entropy", "expected_value")
    missing = [c for c in required if c not in features.columns]
    if missing:
        raise ValueError(
            f"features_override missing required columns: {missing}"
        )
    if not features.index.equals(grid.right_edges):
        raise ValueError(
            "features_override.index must equal grid.right_edges "
            f"(len features={len(features)}, len edges={len(grid.right_edges)})"
        )
    return features[list(required)].copy()


def _ts_to_datetime(ts: pd.Timestamp) -> datetime:
    """Convert a UTC tz-aware ``pd.Timestamp`` to a stdlib ``datetime``."""
    py = ts.to_pydatetime()
    if py.tzinfo is None:
        py = py.replace(tzinfo=timezone.utc)
    return py
