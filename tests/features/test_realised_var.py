"""Tests for src/features/realised_var.py (Phase 2).

Covers the D-016 sum-of-squares formula and the D-017 forward-fill gap policy.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import pytest

from src.features.realised_var import compute_realised_variance
from src.utils.time_grid import TimeGrid


# ── Core arithmetic ──────────────────────────────────────────────────────


def test_rv_sums_squares_per_interval(tiny_grid, fake_log_returns):
    """RV_k must equal the sum of squared returns inside interval k.

    Fixture: ratio=6, 36 returns with values (j+1)*1e-3 at stock edges 1..36.
    Interval k contains returns at positions k*6 .. k*6+5.
    """
    rv = compute_realised_variance(fake_log_returns, tiny_grid)
    assert rv.name == "realized_var"
    assert len(rv) == tiny_grid.n_intervals
    assert rv.index.equals(tiny_grid.right_edges)

    for k in range(tiny_grid.n_intervals):
        positions = np.arange(k * tiny_grid.ratio, (k + 1) * tiny_grid.ratio) + 1
        expected = float(np.sum((positions * 1e-3) ** 2))
        assert rv.iloc[k] == pytest.approx(expected, rel=1e-12)


def test_rv_zero_returns_yield_zero_variance(tiny_grid):
    """A return series of all zeros yields an RV of zero in every interval."""
    idx = tiny_grid.stock_edges[1:]
    s = pd.Series(np.zeros(len(idx)), index=idx, name="log_return")
    rv = compute_realised_variance(s, tiny_grid)
    assert (rv == 0.0).all()


def test_rv_output_is_non_negative(tiny_grid, fake_log_returns):
    rv = compute_realised_variance(fake_log_returns, tiny_grid)
    assert (rv.dropna() >= 0).all()


# ── Gap policy (D-017) ───────────────────────────────────────────────────


def test_rv_empty_middle_interval_is_ffilled(tiny_grid, caplog):
    """An interior interval with no returns forward-fills from the previous."""
    # Put returns only in intervals 0, 1, 3, 4, 5 (skip interval 2).
    idx = []
    vals = []
    for k in [0, 1, 3, 4, 5]:
        # One return in the middle of each kept interval.
        t = tiny_grid.model_edges[k] + pd.Timedelta(seconds=30)
        idx.append(t)
        vals.append(0.01)
    s = pd.Series(vals, index=pd.DatetimeIndex(idx, tz="UTC"), name="log_return")
    s.index.name = "timestamp"

    with caplog.at_level(logging.WARNING, logger="src.features.realised_var"):
        rv = compute_realised_variance(s, tiny_grid)

    # Interval 2 should equal interval 1 after ffill.
    assert rv.iloc[2] == pytest.approx(rv.iloc[1])
    assert any("forward-filled" in rec.message for rec in caplog.records)


def test_rv_leading_empty_intervals_remain_nan(tiny_grid):
    """Before the first observation, RV stays NaN (nothing to ffill from)."""
    idx = pd.DatetimeIndex(
        [tiny_grid.model_edges[3] + pd.Timedelta(seconds=10)], tz="UTC"
    )
    s = pd.Series([0.01], index=idx, name="log_return")
    s.index.name = "timestamp"
    rv = compute_realised_variance(s, tiny_grid)

    assert rv.iloc[:3].isna().all()
    assert rv.iloc[3] == pytest.approx(1e-4)
    # Intervals 4, 5 ffill from 3.
    assert rv.iloc[4] == pytest.approx(1e-4)
    assert rv.iloc[5] == pytest.approx(1e-4)


def test_rv_unsupported_gap_policy_raises(tiny_grid, fake_log_returns):
    with pytest.raises(NotImplementedError, match="gap_policy"):
        compute_realised_variance(fake_log_returns, tiny_grid, gap_policy="drop")


def test_rv_rejects_malformed_input(tiny_grid):
    """Un-named series or naive index raises via the validator."""
    idx = pd.date_range("2026-01-01", periods=3, freq="10s", tz="UTC")
    s = pd.Series([0.01, 0.01, 0.01], index=idx)  # no name
    with pytest.raises(ValueError):
        compute_realised_variance(s, tiny_grid)


def test_rv_index_matches_grid_right_edges(tiny_grid, fake_log_returns):
    rv = compute_realised_variance(fake_log_returns, tiny_grid)
    assert rv.index.equals(tiny_grid.right_edges)
    assert rv.index.name == "timestamp"
    assert rv.name == "realized_var"


# ── Interaction with a larger (dev-sized) grid ──────────────────────────


def test_rv_dev_grid_shapes(dev_grid):
    """A realistic 168-interval grid with sparse returns returns a full series."""
    idx = dev_grid.stock_edges[1::60]  # one return per model interval at the right edge
    s = pd.Series(np.full(len(idx), 0.001), index=idx, name="log_return")
    s.index.name = "timestamp"
    rv = compute_realised_variance(s, dev_grid)
    assert len(rv) == dev_grid.n_intervals
    # Each interval got exactly one return of 1e-3, so RV == 1e-6.
    np.testing.assert_allclose(rv.values, 1e-6)
