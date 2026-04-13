"""Tests for src/reverse_experiment.py — reverse ARDL experiment runner.

All tests use synthetic data or mocks.  No network I/O.

Coverage:
- Wald test returns correct structure for a known DGP.
- Wald test with AR-only spec returns nan / 0 restrictions.
- build_reverse_features produces the expected columns and shape.
- build_reverse_features raises on empty bars.
- run_reverse_experiment returns the 4-tuple (fit, lag, wald, backtest).
- run_reverse_experiment with backtest=True returns a BacktestResult.
- Near-zero LHS variance raises ValueError.
"""

from __future__ import annotations

from dataclasses import dataclass
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from src.model.reverse.spec import ReverseARDLSpec
from src.reverse_experiment import (
    ReverseExperimentConfig,
    build_reverse_features,
    run_reverse_experiment,
    wald_test_stock_regressors,
)


# ── Helpers ─────────────────────────────────────────────────────────────────


def _make_reverse_features(
    n: int = 300, seed: int = 42, zero_inflation: float = 0.0,
) -> pd.DataFrame:
    """Synthetic reverse-model feature frame with a known DGP.

    y_t = 0.3*y_{t-1} + 0.5*rv_t + 0.2*lr_t + noise
    """
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2026-04-01 09:30", periods=n, freq="3min", tz="UTC")

    rv = rng.exponential(1e-5, n)
    lr = rng.normal(0, 0.001, n)
    ar = np.abs(lr)

    y = np.zeros(n)
    for t in range(1, n):
        y[t] = 0.3 * y[t - 1] + 0.5 * rv[t] + 0.2 * lr[t] + rng.normal(0, 0.001)

    if zero_inflation > 0:
        mask = rng.random(n) < zero_inflation
        y[mask] = 0.0

    return pd.DataFrame(
        {"delta_ev": y, "realized_var": rv, "log_return": lr, "abs_return": ar},
        index=idx,
    )


def _make_1sec_bars(n_seconds: int = 7200, seed: int = 99) -> pd.DataFrame:
    """Synthetic 1-sec stock bars (default 2 hours = 7200 seconds)."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range(
        "2026-04-07 09:30:00", periods=n_seconds, freq="1s", tz="UTC",
    )
    close = 100.0 + np.cumsum(rng.normal(0, 0.01, n_seconds))
    return pd.DataFrame(
        {
            "timestamp": idx,
            "open": close - 0.005,
            "high": close + 0.01,
            "low": close - 0.01,
            "close": close,
            "volume": rng.integers(100, 1000, n_seconds),
        },
    )


def _make_forward_features(n: int = 120) -> pd.DataFrame:
    """Synthetic forward feature frame (1-min resolution) with EV + Entropy."""
    rng = np.random.default_rng(77)
    idx = pd.date_range("2026-04-07 09:31", periods=n, freq="1min", tz="UTC")
    ev = 0.5 + np.cumsum(rng.normal(0, 0.002, n))
    ev = np.clip(ev, 0.01, 0.99)
    entropy = -ev * np.log(np.clip(ev, 1e-10, 1.0)) - (1 - ev) * np.log(
        np.clip(1 - ev, 1e-10, 1.0)
    )
    return pd.DataFrame(
        {
            "realized_var": rng.exponential(1e-5, n),
            "news_var": rng.exponential(1e-4, n),
            "entropy": entropy,
            "expected_value": ev,
        },
        index=idx,
    )


# ── Wald test ────────────────────────────────────────────────────────────────


class TestWaldTestStockRegressors:
    """Tests for wald_test_stock_regressors (no mocking needed)."""

    def test_returns_expected_keys(self):
        f = _make_reverse_features(n=300)
        spec = ReverseARDLSpec(p=1, q=1, r=1, s=1)
        wald = wald_test_stock_regressors(f, spec, lhs_column="delta_ev")
        assert "F_stat" in wald
        assert "F_pvalue" in wald
        assert "n_restrictions" in wald

    def test_stock_regressors_significant_in_known_dgp(self):
        """In the DGP, rv and lr drive the LHS, so F should be large."""
        f = _make_reverse_features(n=500)
        spec = ReverseARDLSpec(p=1, q=1, r=1, s=1)
        wald = wald_test_stock_regressors(f, spec, lhs_column="delta_ev")
        assert wald["F_pvalue"] < 0.05
        assert wald["n_restrictions"] > 0

    def test_q0_r0_s0_still_has_contemporaneous(self):
        """With q=r=s=0, the 3 contemporaneous stock columns are tested."""
        f = _make_reverse_features(n=200)
        spec = ReverseARDLSpec(p=2, q=0, r=0, s=0)
        wald = wald_test_stock_regressors(f, spec, lhs_column="delta_ev")
        # q=0 still includes realized_var_L0, log_return_L0, abs_return_L0
        assert wald["n_restrictions"] == 3
        assert np.isfinite(wald["F_stat"])

    def test_hc3_se_type(self):
        f = _make_reverse_features(n=200)
        spec = ReverseARDLSpec(p=1, q=1, r=0, s=0)
        wald = wald_test_stock_regressors(
            f, spec, lhs_column="delta_ev", se_type="hc3",
        )
        assert np.isfinite(wald["F_stat"])


# ── build_reverse_features ─────────────────────────────────────────────────


class TestBuildReverseFeatures:
    """Tests for build_reverse_features (mocks data fetching)."""

    @patch("src.reverse_experiment.build_features")
    @patch("src.reverse_experiment.fetch_stock_bars")
    def test_returns_expected_columns(self, mock_bars, mock_fwd):
        bars = _make_1sec_bars()  # 7200s = 2 hours, matches forward features
        mock_bars.return_value = bars
        mock_fwd.return_value = _make_forward_features()

        from src.markets import Bin, Market

        market = Market(
            id="test_mkt",
            name="Test",
            description="test market",
            polymarket_url="https://example.com",
            announcement_utc=pd.Timestamp("2026-04-10 20:00", tz="UTC"),
            bins=(Bin("Yes", 0.0, 1.0, "tok1"), Bin("No", 0.0, 1.0, "tok2")),
            market_type="binary",
        )
        cfg = {
            "stock": {"provider": "ibkr", "bar_resolution_s": 1, "ticker": "TEST"},
            "timeline": {"dt_stock_s": 1, "dt_model_s": 60},
        }

        result = build_reverse_features(
            cfg, market, "TEST", window_days=3,
            lhs_variable="delta_ev", dt_model_s=180,
        )

        assert "delta_ev" in result.columns
        assert "realized_var" in result.columns
        assert "log_return" in result.columns
        assert "abs_return" in result.columns
        assert not result.isna().any().any()
        assert len(result) >= 20

    @patch("src.reverse_experiment.fetch_stock_bars")
    def test_raises_on_empty_bars(self, mock_bars):
        mock_bars.return_value = pd.DataFrame()

        from src.markets import Bin, Market

        market = Market(
            id="test_mkt",
            name="Test",
            description="test market",
            polymarket_url="https://example.com",
            announcement_utc=pd.Timestamp("2026-04-10 20:00", tz="UTC"),
            bins=(Bin("Yes", 0.0, 1.0, "tok1"),),
            market_type="binary",
        )
        cfg = {"stock": {"provider": "ibkr", "bar_resolution_s": 1}}

        with pytest.raises(RuntimeError, match="no bars"):
            build_reverse_features(
                cfg, market, "TEST", window_days=3,
                lhs_variable="delta_ev",
            )

    @patch("src.reverse_experiment.build_features")
    @patch("src.reverse_experiment.fetch_stock_bars")
    def test_ev_level_lhs(self, mock_bars, mock_fwd):
        bars = _make_1sec_bars()
        mock_bars.return_value = bars
        mock_fwd.return_value = _make_forward_features()

        from src.markets import Bin, Market

        market = Market(
            id="test_mkt",
            name="Test",
            description="test market",
            polymarket_url="https://example.com",
            announcement_utc=pd.Timestamp("2026-04-10 20:00", tz="UTC"),
            bins=(Bin("Yes", 0.0, 1.0, "tok1"),),
            market_type="binary",
        )
        cfg = {
            "stock": {"provider": "ibkr", "bar_resolution_s": 1, "ticker": "TEST"},
            "timeline": {"dt_stock_s": 1, "dt_model_s": 60},
        }

        result = build_reverse_features(
            cfg, market, "TEST", window_days=3,
            lhs_variable="ev_level", dt_model_s=180,
        )
        assert "ev_level" in result.columns
        assert "delta_ev" not in result.columns


# ── run_reverse_experiment (end-to-end with mocks) ─────────────────────────


class TestRunReverseExperiment:
    """Integration tests for run_reverse_experiment."""

    def _make_cfg_and_market(self):
        from src.markets import Bin, Market

        market = Market(
            id="test_mkt",
            name="Test Market",
            description="test",
            polymarket_url="https://example.com",
            announcement_utc=pd.Timestamp("2026-04-10 20:00", tz="UTC"),
            bins=(Bin("Yes", 0.0, 1.0, "tok1"),),
            market_type="binary",
        )
        cfg = {
            "active_event_id": "test_mkt",
            "stock": {"provider": "ibkr", "bar_resolution_s": 1, "ticker": "TEST"},
            "timeline": {"dt_stock_s": 1, "dt_model_s": 60},
            "model": {"lag_selection_criterion": "bic"},
            "features": {"news_var": {"variance_method": "bin_corrected"}},
        }
        return cfg, market

    @patch("src.reverse_experiment.build_reverse_features")
    @patch("src.reverse_experiment._check_rv_sample_size_guardrail")
    @patch("src.reverse_experiment.get_market")
    @patch("src.reverse_experiment.make_ticker_cfg")
    @patch("src.reverse_experiment.load_config")
    def test_returns_4_tuple(
        self, mock_load, mock_ticker_cfg, mock_get_mkt, mock_guard, mock_feats,
    ):
        cfg, market = self._make_cfg_and_market()
        mock_load.return_value = cfg
        mock_ticker_cfg.return_value = cfg
        mock_get_mkt.return_value = market
        mock_guard.return_value = 60
        mock_feats.return_value = _make_reverse_features(n=300)

        exp = ReverseExperimentConfig(
            market_id="test_mkt",
            ticker="TEST",
            window_days=7,
            p_max=3,
            q_max=2,
            r_max=2,
            s_max=2,
            backtest=False,
        )
        fit, lag_result, wald, backtest = run_reverse_experiment(exp, base_cfg=cfg)

        assert fit is not None
        assert lag_result is not None
        assert "F_stat" in wald
        assert backtest is None

    @patch("src.reverse_experiment.build_reverse_features")
    @patch("src.reverse_experiment._check_rv_sample_size_guardrail")
    @patch("src.reverse_experiment.get_market")
    @patch("src.reverse_experiment.make_ticker_cfg")
    @patch("src.reverse_experiment.load_config")
    def test_with_backtest(
        self, mock_load, mock_ticker_cfg, mock_get_mkt, mock_guard, mock_feats,
    ):
        cfg, market = self._make_cfg_and_market()
        mock_load.return_value = cfg
        mock_ticker_cfg.return_value = cfg
        mock_get_mkt.return_value = market
        mock_guard.return_value = 60
        mock_feats.return_value = _make_reverse_features(n=300)

        exp = ReverseExperimentConfig(
            market_id="test_mkt",
            ticker="TEST",
            window_days=7,
            p_max=2,
            q_max=1,
            r_max=1,
            s_max=1,
            backtest=True,
            backtest_train_frac=0.8,
        )
        fit, lag_result, wald, backtest = run_reverse_experiment(exp, base_cfg=cfg)
        assert backtest is not None
        assert backtest.n_test >= 3

    @patch("src.reverse_experiment.build_reverse_features")
    @patch("src.reverse_experiment._check_rv_sample_size_guardrail")
    @patch("src.reverse_experiment.get_market")
    @patch("src.reverse_experiment.make_ticker_cfg")
    @patch("src.reverse_experiment.load_config")
    def test_near_zero_lhs_variance_raises(
        self, mock_load, mock_ticker_cfg, mock_get_mkt, mock_guard, mock_feats,
    ):
        cfg, market = self._make_cfg_and_market()
        mock_load.return_value = cfg
        mock_ticker_cfg.return_value = cfg
        mock_get_mkt.return_value = market
        mock_guard.return_value = 60

        # Feature frame where delta_ev is constant (zero variance).
        features = _make_reverse_features(n=200)
        features["delta_ev"] = 0.0
        mock_feats.return_value = features

        exp = ReverseExperimentConfig(
            market_id="test_mkt", ticker="TEST", window_days=7,
        )
        with pytest.raises(ValueError, match="LHS variance too low"):
            run_reverse_experiment(exp, base_cfg=cfg)
