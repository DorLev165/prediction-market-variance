"""Tests for src.features.stock_features — interval-level stock features."""

import numpy as np
import pandas as pd
import pytest

from src.features.stock_features import (
    compute_interval_abs_return,
    compute_interval_log_return,
    compute_interval_rv,
)


# ── Helpers ────────────────────────────────────────────────────────────────


def _make_bars(n_seconds: int, start: str = "2026-04-10 14:00:00") -> pd.DataFrame:
    """Create synthetic 1-sec bars with a known close trajectory."""
    ts = pd.date_range(start, periods=n_seconds, freq="1s", tz="UTC")
    # Close follows a simple random walk seeded for reproducibility.
    rng = np.random.default_rng(42)
    close = 100.0 + np.cumsum(rng.normal(0, 0.01, n_seconds))
    return pd.DataFrame({
        "timestamp": ts,
        "open": close,
        "high": close + 0.01,
        "low": close - 0.01,
        "close": close,
        "volume": np.ones(n_seconds, dtype=int),
    })


# ── compute_interval_log_return ────────────────────────────────────────────


class TestComputeIntervalLogReturn:

    def test_correct_values_60s(self):
        """120 1-sec bars → multiple intervals → verify values match manual calc."""
        bars = _make_bars(120)
        lr = compute_interval_log_return(bars, interval_s=60)
        assert lr.name == "log_return"
        assert len(lr) >= 1

        # Manually compute using the same grouping logic.
        ts = pd.DatetimeIndex(bars["timestamp"])
        bucket_60 = ts.ceil("60s")
        tmp = pd.DataFrame({"close": bars["close"].values}, index=bucket_60)
        last_per_bucket = tmp.groupby(level=0)["close"].last()
        expected = np.log(
            last_per_bucket.iloc[1:].values / last_per_bucket.iloc[:-1].values
        )
        np.testing.assert_allclose(lr.values, expected, atol=1e-12)

    def test_index_is_right_edges(self):
        """Log-return index entries should be ceil-aligned to the interval."""
        bars = _make_bars(360)
        lr = compute_interval_log_return(bars, interval_s=60)
        for ts in lr.index:
            assert ts.second == 0  # right edge of a 60s bucket

    def test_interval_180s(self):
        """360 1-sec bars at 180s interval → verify returns exist."""
        bars = _make_bars(360)
        lr = compute_interval_log_return(bars, interval_s=180)
        assert len(lr) >= 1

    def test_raises_on_empty(self):
        with pytest.raises(ValueError, match="empty"):
            compute_interval_log_return(pd.DataFrame(), interval_s=60)


# ── compute_interval_abs_return ────────────────────────────────────────────


class TestComputeIntervalAbsReturn:

    def test_nonnegative(self):
        bars = _make_bars(300)
        lr = compute_interval_log_return(bars, interval_s=60)
        ar = compute_interval_abs_return(lr)
        assert (ar >= 0).all()
        assert ar.name == "abs_return"

    def test_matches_abs_of_log_return(self):
        bars = _make_bars(300)
        lr = compute_interval_log_return(bars, interval_s=60)
        ar = compute_interval_abs_return(lr)
        pd.testing.assert_series_equal(ar, lr.abs().rename("abs_return"))


# ── compute_interval_rv ────────────────────────────────────────────────────


class TestComputeIntervalRV:

    def test_rv_is_sum_of_squared_returns(self):
        """Verify RV = Σ r_j² within each interval."""
        bars = _make_bars(120)
        rv = compute_interval_rv(bars, interval_s=60)

        # Manually compute: 1-sec log-returns, group by ceil(60s), sum sq.
        close = bars["close"].to_numpy(dtype=float)
        log_ret = np.log(close[1:] / close[:-1])
        ts = pd.DatetimeIndex(bars["timestamp"])[1:]
        sq = pd.Series(log_ret ** 2, index=ts)
        expected = sq.groupby(sq.index.ceil("60s")).sum()

        assert len(rv) == len(expected)
        np.testing.assert_allclose(rv.values, expected.values, atol=1e-14)

    def test_rv_nonnegative(self):
        bars = _make_bars(600)
        rv = compute_interval_rv(bars, interval_s=180)
        assert (rv >= 0).all()
        assert rv.name == "realized_var"

    def test_raises_on_too_few_bars(self):
        bars = _make_bars(1)
        with pytest.raises(ValueError, match="at least 2"):
            compute_interval_rv(bars, interval_s=60)
