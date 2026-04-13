"""Tests for src/pipeline.py (Phase 4).

Every test uses the ``features_override`` hook so no network I/O is
required: we build a synthetic feature frame aligned to a controlled
:class:`TimeGrid`, hand it to :func:`run_pipeline`, and assert the
returned :class:`PipelineResult` is well-formed and internally
consistent.

Coverage:
- Happy path: synthetic AR(1)+NV DGP gets a well-formed PipelineResult
  with matching spec / fit / grid / features.
- Config plumbing: result carries event_id and ticker from the
  resolver.
- Override validation: missing columns and mismatched index both raise.
- Anchor modes: "sliding_now" with explicit ``now`` is deterministic.
- Event swap: changing active_event_id picks a different event entry
  end-to-end through the pipeline.
"""

from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import pytest

from src.pipeline import PipelineResult, run_pipeline
from src.utils.config import resolve_active_event
from src.utils.time_grid import TimeGrid


# ── Fixtures ─────────────────────────────────────────────────────────────


@pytest.fixture
def pipeline_cfg() -> dict:
    """Minimal resolved config that the pipeline will accept.

    ``window_duration_s`` is set large enough (600 intervals × 60 s) that
    the synthetic feature frame comfortably exceeds the ARDL
    parameter count at any candidate spec in the small test grid.
    """
    raw = {
        "active_event_id": "nflx_q1_2026",
        "event_ticker_map": [
            {
                "event_id": "nflx_q1_2026",
                "ticker": "NFLX",
                "description": "Netflix Q1 2026 (test)",
                "announcement_time": "2026-04-16T21:00:00Z",
                "market_type": "binary",
                "market_condition_id": "0xNFLX",
                "token_id_yes": "111",
                "token_id_no": "222",
                "eps_threshold": 0.76,
            },
            {
                "event_id": "aapl_q2_2026",
                "ticker": "AAPL",
                "description": "Apple Q2 2026 (test)",
                "announcement_time": "2026-07-30T20:30:00Z",
                "market_type": "binary",
                "market_condition_id": "0xAAPL",
                "token_id_yes": "333",
                "token_id_no": "444",
                "eps_threshold": 1.25,
            },
        ],
        "polymarket": {
            "base_url": "https://clob.polymarket.com",
            "gamma_url": "https://gamma-api.polymarket.com",
            "max_retries": 3,
            "retry_backoff_s": 2.0,
            "request_timeout_s": 10.0,
            "requires_auth": False,
        },
        "stock": {
            "provider": "yfinance",
            "bar_resolution_s": 60,
        },
        "timeline": {
            "dt_stock_s": 1,
            "dt_model_s": 60,
            "window_duration_s": 600 * 60,  # 600 one-minute intervals
            "time_0_anchor": "24h_before_announcement",
        },
        "features": {
            "news_var": {"variance_method": "bernoulli"},
            "entropy": {"log_base": "natural", "p_floor": 1e-10},
        },
        "model": {
            "max_lags": {
                "realized_var": 2,
                "news_var": 1,
                "entropy": 1,
                "expected_value": 1,
            },
            "lag_search": "exhaustive",
            "lag_selection_criterion": "bic",
            "se_type": "nonrobust",
            "lhs_transform": "log1p",
            "t_test_alpha": 0.05,
            "random_seed": 42,
        },
        "output": {
            "root_dir": "outputs",
            "format": "both",
            "save_plots": False,
        },
    }
    return resolve_active_event(raw)


@pytest.fixture
def fixed_now() -> pd.Timestamp:
    return pd.Timestamp("2026-04-16T12:00:00Z")


def _build_grid(cfg: dict, now: pd.Timestamp) -> TimeGrid:
    return TimeGrid.from_config(cfg, anchor="sliding_now", now=now)


def _synth_features(grid: TimeGrid, seed: int = 7) -> pd.DataFrame:
    """Build an AR(1)+NV feature frame aligned to ``grid.right_edges``.

    The DGP is the same one used in the Phase 3 unit tests, so lag
    selection has a known answer: (p=1, q=0, r=0, s=0) on the RV side.
    """
    rng = np.random.default_rng(seed)
    n = grid.n_intervals
    nv = rng.uniform(0.01, 0.25, size=n)
    h = rng.uniform(0.1, 0.7, size=n)
    ev = rng.uniform(0.2, 0.8, size=n)
    y = np.zeros(n)
    y[0] = 0.1
    for t in range(1, n):
        y[t] = 0.05 + 0.5 * y[t - 1] + 0.8 * nv[t] + rng.normal(0.0, 0.01)
    rv = np.maximum(np.expm1(y), 0.0)
    return pd.DataFrame(
        {
            "realized_var": rv,
            "news_var": nv,
            "entropy": h,
            "expected_value": ev,
        },
        index=grid.right_edges,
    )


# ── Happy path ───────────────────────────────────────────────────────────


class TestRunPipelineHappy:
    def test_returns_pipeline_result(self, pipeline_cfg, fixed_now):
        grid = _build_grid(pipeline_cfg, fixed_now)
        features = _synth_features(grid)
        result = run_pipeline(
            pipeline_cfg, now=fixed_now, features_override=features,
        )
        assert isinstance(result, PipelineResult)
        assert result.event_id == "nflx_q1_2026"
        assert result.ticker == "NFLX"
        assert result.anchor == "sliding_now"

    def test_grid_matches_features_index(self, pipeline_cfg, fixed_now):
        grid = _build_grid(pipeline_cfg, fixed_now)
        features = _synth_features(grid)
        result = run_pipeline(
            pipeline_cfg, now=fixed_now, features_override=features,
        )
        assert result.features.index.equals(result.grid.right_edges)
        assert list(result.features.columns) == [
            "realized_var", "news_var", "entropy", "expected_value",
        ]

    def test_lag_selection_recovers_ar1_on_strong_signal(
        self, pipeline_cfg, fixed_now,
    ):
        """With the AR(1)+NV DGP, BIC should pick p=1."""
        grid = _build_grid(pipeline_cfg, fixed_now)
        features = _synth_features(grid)
        result = run_pipeline(
            pipeline_cfg, now=fixed_now, features_override=features,
        )
        assert result.lag_selection.spec.p == 1
        assert result.lag_selection.criterion == "bic"

    def test_fit_is_populated(self, pipeline_cfg, fixed_now):
        grid = _build_grid(pipeline_cfg, fixed_now)
        features = _synth_features(grid)
        result = run_pipeline(
            pipeline_cfg, now=fixed_now, features_override=features,
        )
        fit = result.fit
        assert fit.spec == result.lag_selection.spec
        assert np.isfinite(fit.r_squared)
        assert np.isfinite(fit.aic)
        assert np.isfinite(fit.bic)
        assert np.isfinite(fit.hqic)
        assert fit.diagnostics.n_obs > 0
        assert fit.diagnostics.n_params == fit.spec.n_coefficients

    def test_features_override_does_not_mutate(self, pipeline_cfg, fixed_now):
        grid = _build_grid(pipeline_cfg, fixed_now)
        features = _synth_features(grid)
        snapshot = features.copy()
        _ = run_pipeline(
            pipeline_cfg, now=fixed_now, features_override=features,
        )
        pd.testing.assert_frame_equal(features, snapshot)


# ── Event-swap end-to-end ────────────────────────────────────────────────


class TestPipelineEventSwap:
    def test_swapping_active_event_propagates(self, pipeline_cfg, fixed_now):
        """Flipping active_event_id changes result.event_id and ticker."""
        grid = _build_grid(pipeline_cfg, fixed_now)
        features = _synth_features(grid)

        # First run: default nflx_q1_2026
        r1 = run_pipeline(
            pipeline_cfg, now=fixed_now, features_override=features,
        )
        assert r1.event_id == "nflx_q1_2026"
        assert r1.ticker == "NFLX"

        # Swap: build a new resolved cfg pointing at the AAPL entry.
        raw = copy.deepcopy(pipeline_cfg)
        # Strip the previously-injected polymarket event fields so the
        # resolver has a clean slate.
        for k in (
            "market_condition_id", "token_id_yes", "token_id_no",
            "eps_threshold",
        ):
            raw["polymarket"].pop(k, None)
        raw["stock"].pop("ticker", None)
        raw.pop("active_event", None)
        raw["active_event_id"] = "aapl_q2_2026"
        swapped = resolve_active_event(raw)

        r2 = run_pipeline(
            swapped, now=fixed_now, features_override=features,
        )
        assert r2.event_id == "aapl_q2_2026"
        assert r2.ticker == "AAPL"
        # Grid is identical (same cfg/anchor/now), so the fit is also
        # identical — the pipeline is pure in (cfg, features, now).
        pd.testing.assert_series_equal(
            r1.fit.coefficients, r2.fit.coefficients,
        )


# ── Validation errors ───────────────────────────────────────────────────


class TestRunPipelineErrors:
    def test_missing_active_event_raises(self, pipeline_cfg, fixed_now):
        del pipeline_cfg["active_event"]
        with pytest.raises(ValueError, match="active_event"):
            run_pipeline(pipeline_cfg, now=fixed_now)

    def test_features_override_missing_column(self, pipeline_cfg, fixed_now):
        grid = _build_grid(pipeline_cfg, fixed_now)
        feats = _synth_features(grid).drop(columns=["entropy"])
        with pytest.raises(ValueError, match="entropy"):
            run_pipeline(
                pipeline_cfg, now=fixed_now, features_override=feats,
            )

    def test_features_override_index_mismatch(self, pipeline_cfg, fixed_now):
        grid = _build_grid(pipeline_cfg, fixed_now)
        feats = _synth_features(grid).iloc[:-5]  # wrong length
        with pytest.raises(ValueError, match="right_edges"):
            run_pipeline(
                pipeline_cfg, now=fixed_now, features_override=feats,
            )
