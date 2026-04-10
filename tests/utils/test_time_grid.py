"""Tests for src/utils/time_grid.py (Phase 2).

These tests pin down the three load-bearing behaviours of TimeGrid:

1. **Construction invariants** — sliding_now and announcement anchors,
   config-divisibility rules, and stock-subsumes-model consistency.
2. **The non-overlap property (D-003)** — every timestamp lands in at most
   one interval, and boundary timestamps land in the interval *ending* at
   the boundary (right-closed).
3. **resample_last (D-015)** — last-observation per model bin with
   inter-bin forward fill.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.utils.time_grid import TimeGrid


# ── Construction ─────────────────────────────────────────────────────────


def test_from_config_sliding_now_floors_to_dt_model(minimal_config, fixed_now):
    """sliding_now anchors end at floor(now, dt_model_s) and spans window_duration_s."""
    grid = TimeGrid.from_config(minimal_config, anchor="sliding_now", now=fixed_now)

    assert grid.dt_model_s == 3600
    assert grid.dt_stock_s == 60
    assert grid.ratio == 60
    assert grid.n_intervals == 168  # 7 * 24
    assert grid.end == fixed_now.floor("3600s")
    assert grid.start == grid.end - pd.Timedelta(seconds=7 * 24 * 3600)
    assert grid.anchor_mode == "sliding_now"


def test_from_config_sliding_now_non_aligned_now_is_floored(minimal_config):
    """A now that is not on a dt_model_s boundary is floored, not rounded up."""
    messy_now = pd.Timestamp("2026-04-10T12:37:41Z")
    grid = TimeGrid.from_config(minimal_config, anchor="sliding_now", now=messy_now)
    assert grid.end == pd.Timestamp("2026-04-10T12:00:00Z")


def test_from_config_announcement_anchor(minimal_config):
    """announcement anchor resolves end to the event's announcement_time."""
    grid = TimeGrid.from_config(minimal_config, anchor="announcement")
    assert grid.end == pd.Timestamp("2026-04-16T21:00:00Z")
    assert grid.start == grid.end - pd.Timedelta(seconds=7 * 24 * 3600)
    assert grid.anchor_mode == "announcement"


def test_from_config_announcement_requires_matching_event(minimal_config):
    """If no event_ticker_map row matches the active condition id, raise."""
    minimal_config["polymarket"]["market_condition_id"] = "0xNOTFOUND"
    with pytest.raises(ValueError, match="event_ticker_map"):
        TimeGrid.from_config(minimal_config, anchor="announcement")


def test_from_config_unsupported_time_0_anchor(minimal_config):
    """Unknown time_0_anchor policies raise NotImplementedError in Phase 2."""
    minimal_config["timeline"]["time_0_anchor"] = "market_open"
    with pytest.raises(NotImplementedError, match="time_0_anchor"):
        TimeGrid.from_config(minimal_config, anchor="announcement")


def test_from_config_rejects_non_divisible_window(minimal_config):
    """window_duration_s must be an integer multiple of dt_model_s."""
    minimal_config["timeline"]["window_duration_s"] = 3600 * 168 + 1
    with pytest.raises(ValueError, match="window_duration_s"):
        TimeGrid.from_config(minimal_config, anchor="sliding_now",
                              now=pd.Timestamp("2026-04-10T12:00:00Z"))


def test_from_config_rejects_non_divisible_dt_model(minimal_config):
    """dt_model_s must be an integer multiple of dt_stock_s."""
    minimal_config["timeline"]["dt_model_s"] = 1000
    minimal_config["timeline"]["dt_stock_s"] = 60
    minimal_config["timeline"]["window_duration_s"] = 1000 * 10
    with pytest.raises(ValueError, match="dt_model_s"):
        TimeGrid.from_config(minimal_config, anchor="sliding_now",
                              now=pd.Timestamp("2026-04-10T12:00:00Z"))


def test_raw_constructor_rejects_naive_start():
    with pytest.raises(ValueError, match="timezone-aware"):
        TimeGrid(
            start=pd.Timestamp("2026-01-01T00:00:00"),
            dt_model_s=60,
            dt_stock_s=10,
            n_intervals=6,
        )


def test_raw_constructor_rejects_zero_intervals():
    with pytest.raises(ValueError, match="n_intervals"):
        TimeGrid(
            start=pd.Timestamp("2026-01-01T00:00:00Z"),
            dt_model_s=60,
            dt_stock_s=10,
            n_intervals=0,
        )


# ── Edge grids ───────────────────────────────────────────────────────────


def test_tiny_grid_edges_shapes(tiny_grid):
    """A ratio=6 grid over 6 intervals yields 7 model edges and 37 stock edges."""
    assert len(tiny_grid.model_edges) == 7
    assert len(tiny_grid.stock_edges) == 37
    assert len(tiny_grid.right_edges) == 6
    assert tiny_grid.right_edges[0] == tiny_grid.start + pd.Timedelta(seconds=60)
    assert tiny_grid.right_edges[-1] == tiny_grid.end


def test_tiny_grid_stock_edges_subsume_model_edges(tiny_grid):
    """stock_edges[::ratio] must exactly equal model_edges (D-003 underpinning)."""
    subsampled = tiny_grid.stock_edges[:: tiny_grid.ratio]
    assert subsampled.equals(tiny_grid.model_edges)


def test_tiny_grid_edges_monotonic(tiny_grid):
    """Both edge grids are strictly increasing."""
    assert tiny_grid.model_edges.is_monotonic_increasing
    assert tiny_grid.stock_edges.is_monotonic_increasing


def test_dev_grid_shapes(dev_grid):
    """A 168-interval dev grid has the expected counts."""
    assert dev_grid.n_intervals == 168
    assert dev_grid.ratio == 60
    assert len(dev_grid.stock_edges) == 168 * 60 + 1


# ── interval_index_for ───────────────────────────────────────────────────


def test_interval_index_for_interior_point(tiny_grid):
    ts = tiny_grid.start + pd.Timedelta(seconds=30)  # inside interval 0
    assert tiny_grid.interval_index_for(ts) == 0


def test_interval_index_for_right_boundary_is_closed(tiny_grid):
    """A ts equal to model_edges[k+1] belongs to interval k, not k+1."""
    ts = tiny_grid.start + pd.Timedelta(seconds=60)  # edge between 0 and 1
    assert tiny_grid.interval_index_for(ts) == 0


def test_interval_index_for_end_is_last_interval(tiny_grid):
    assert tiny_grid.interval_index_for(tiny_grid.end) == tiny_grid.n_intervals - 1


def test_interval_index_for_start_is_open(tiny_grid):
    """start itself is outside the grid (left-open)."""
    assert tiny_grid.interval_index_for(tiny_grid.start) is None


def test_interval_index_for_out_of_range_returns_none(tiny_grid):
    before = tiny_grid.start - pd.Timedelta(seconds=1)
    after = tiny_grid.end + pd.Timedelta(seconds=1)
    assert tiny_grid.interval_index_for(before) is None
    assert tiny_grid.interval_index_for(after) is None


def test_interval_index_for_naive_ts_raises(tiny_grid):
    with pytest.raises(ValueError, match="timezone-aware"):
        tiny_grid.interval_index_for(pd.Timestamp("2026-01-01T00:00:30"))


# ── assign_to_intervals and the non-overlap invariant ───────────────────


def test_assign_to_intervals_vectorised_matches_scalar(tiny_grid):
    """Vectorised mapping agrees with scalar interval_index_for."""
    rng = np.random.default_rng(0)
    # Sample 500 random timestamps inside (start, end].
    window_s = int((tiny_grid.end - tiny_grid.start).total_seconds())
    offsets = rng.integers(1, window_s + 1, size=500)
    tss = tiny_grid.start + pd.to_timedelta(offsets, unit="s")

    vec = tiny_grid.assign_to_intervals(pd.DatetimeIndex(tss))
    for i, ts in enumerate(tss):
        assert vec[i] == tiny_grid.interval_index_for(ts)


def test_assign_to_intervals_out_of_range_is_minus_one(tiny_grid):
    tss = pd.DatetimeIndex([
        tiny_grid.start - pd.Timedelta(seconds=1),
        tiny_grid.start,  # open left edge → -1
        tiny_grid.end + pd.Timedelta(seconds=1),
    ], tz="UTC")
    out = tiny_grid.assign_to_intervals(tss)
    assert out.tolist() == [-1, -1, -1]


def test_non_overlap_each_stock_midpoint_lands_in_exactly_one_interval(tiny_grid):
    """Every stock-bar midpoint lives in exactly one model interval (D-003)."""
    # Midpoints of every stock bar (one per (stock_edges[i], stock_edges[i+1]]).
    midpoints = tiny_grid.stock_edges[:-1] + pd.Timedelta(seconds=tiny_grid.dt_stock_s // 2)
    ks = tiny_grid.assign_to_intervals(pd.DatetimeIndex(midpoints))
    # No -1s (all inside), and each interval k is hit exactly `ratio` times.
    assert np.all(ks >= 0)
    counts = np.bincount(ks, minlength=tiny_grid.n_intervals)
    assert counts.tolist() == [tiny_grid.ratio] * tiny_grid.n_intervals


def test_non_overlap_interior_model_edges_land_in_previous_interval(tiny_grid):
    """Interior model edges (exclusive of start) land in the interval ending there."""
    # model_edges[1 .. n] are the right edges of intervals 0 .. n-1.
    interior = tiny_grid.model_edges[1:]
    ks = tiny_grid.assign_to_intervals(interior)
    assert ks.tolist() == list(range(tiny_grid.n_intervals))


# ── resample_last (D-015) ────────────────────────────────────────────────


def test_resample_last_last_tick_wins(tiny_grid, fake_polymarket_wide):
    """When a bin has >1 tick, the last (by timestamp) wins."""
    out = tiny_grid.resample_last(fake_polymarket_wide)
    # interval 1 had ticks 0.65 @ +70 and 0.70 @ +110 → 0.70 wins.
    assert out["p_yes"].iloc[1] == pytest.approx(0.70)
    assert out["p_no"].iloc[1] == pytest.approx(0.30)


def test_resample_last_empty_interval_ffills_from_previous_bin(
    tiny_grid, fake_polymarket_wide
):
    """Empty interval 2 forward-fills from interval 1's resampled value."""
    out = tiny_grid.resample_last(fake_polymarket_wide)
    assert out["p_yes"].iloc[2] == pytest.approx(0.70)  # ffill from bin 1
    assert out["p_no"].iloc[2] == pytest.approx(0.30)


def test_resample_last_boundary_tick_lands_in_ending_interval(
    tiny_grid, fake_polymarket_wide
):
    """A tick at exactly model_edges[k+1] belongs to interval k (right-closed)."""
    out = tiny_grid.resample_last(fake_polymarket_wide)
    # Tick at +360s == tiny_grid.end, belongs to the final interval (index 5).
    assert out["p_yes"].iloc[5] == pytest.approx(0.35)


def test_resample_last_index_is_right_edges(tiny_grid, fake_polymarket_wide):
    out = tiny_grid.resample_last(fake_polymarket_wide)
    assert out.index.equals(tiny_grid.right_edges)
    assert out.index.name == "timestamp"
    assert list(out.columns) == ["p_yes", "p_no"]


def test_resample_last_leading_empty_intervals_are_nan(tiny_grid):
    """If the first raw tick is in bin 3, bins 0-2 should remain NaN."""
    rows = [
        (tiny_grid.start + pd.Timedelta(seconds=200), 0.55, 0.45),  # interval 3
        (tiny_grid.start + pd.Timedelta(seconds=260), 0.60, 0.40),  # interval 4
    ]
    df = pd.DataFrame(rows, columns=["timestamp", "p_yes", "p_no"])
    out = tiny_grid.resample_last(df)
    assert out["p_yes"].iloc[:3].isna().all()
    assert out["p_yes"].iloc[3] == pytest.approx(0.55)
    assert out["p_yes"].iloc[4] == pytest.approx(0.60)
    # Final bin ffills from bin 4.
    assert out["p_yes"].iloc[5] == pytest.approx(0.60)


def test_resample_last_drops_ticks_outside_grid(tiny_grid):
    """Ticks before start or after end are silently dropped."""
    rows = [
        (tiny_grid.start - pd.Timedelta(seconds=5),  0.99, 0.01),  # pre
        (tiny_grid.start + pd.Timedelta(seconds=30), 0.60, 0.40),
        (tiny_grid.end + pd.Timedelta(seconds=5),    0.01, 0.99),  # post
    ]
    df = pd.DataFrame(rows, columns=["timestamp", "p_yes", "p_no"])
    out = tiny_grid.resample_last(df)
    assert out["p_yes"].iloc[0] == pytest.approx(0.60)
    # Bin 5 ffills from bin 0 (the only tick that landed inside).
    assert out["p_yes"].iloc[-1] == pytest.approx(0.60)


def test_resample_last_missing_column_raises(tiny_grid, fake_polymarket_wide):
    bad = fake_polymarket_wide.drop(columns=["p_no"])
    with pytest.raises(ValueError, match="value columns"):
        tiny_grid.resample_last(bad)


def test_resample_last_naive_timestamp_raises(tiny_grid):
    rows = [(pd.Timestamp("2026-01-01T00:00:30"), 0.5, 0.5)]
    df = pd.DataFrame(rows, columns=["timestamp", "p_yes", "p_no"])
    with pytest.raises(ValueError, match="tz-aware"):
        tiny_grid.resample_last(df)


# ── align_returns ────────────────────────────────────────────────────────


def test_align_returns_every_return_in_exactly_one_bucket(tiny_grid, fake_log_returns):
    """Non-overlap: sum of bucket lengths == total input length."""
    buckets = tiny_grid.align_returns(fake_log_returns)
    total = sum(arr.size for arr in buckets.values())
    assert total == len(fake_log_returns)


def test_align_returns_exactly_ratio_per_interval(tiny_grid, fake_log_returns):
    """A dense return series with ratio returns per interval hits that count."""
    buckets = tiny_grid.align_returns(fake_log_returns)
    for k in range(tiny_grid.n_intervals):
        assert buckets[k].size == tiny_grid.ratio, f"interval {k}"


def test_align_returns_empty_interval_is_empty_array(tiny_grid):
    """Intervals with no returns get an empty float64 array, not missing key."""
    # Put a single return at +50s (interval 0) and nothing else.
    idx = pd.DatetimeIndex([tiny_grid.start + pd.Timedelta(seconds=50)], tz="UTC")
    s = pd.Series([0.001], index=idx, name="log_return")
    s.index.name = "timestamp"
    buckets = tiny_grid.align_returns(s)
    assert buckets[0].size == 1
    for k in range(1, tiny_grid.n_intervals):
        assert buckets[k].size == 0
        assert buckets[k].dtype == np.float64


def test_align_returns_naive_index_raises(tiny_grid):
    idx = pd.DatetimeIndex(["2026-01-01T00:00:30"])  # naive
    s = pd.Series([0.001], index=idx, name="log_return")
    with pytest.raises(ValueError, match="tz-aware"):
        tiny_grid.align_returns(s)


def test_align_returns_out_of_range_returns_are_dropped(tiny_grid):
    """Returns outside (start, end] are silently excluded."""
    idx = pd.DatetimeIndex([
        tiny_grid.start - pd.Timedelta(seconds=5),
        tiny_grid.start + pd.Timedelta(seconds=30),  # in interval 0
        tiny_grid.end + pd.Timedelta(seconds=5),
    ], tz="UTC")
    s = pd.Series([0.1, 0.2, 0.3], index=idx, name="log_return")
    buckets = tiny_grid.align_returns(s)
    total = sum(arr.size for arr in buckets.values())
    assert total == 1
    assert buckets[0].tolist() == [0.2]
