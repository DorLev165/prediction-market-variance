"""Tests for src/utils/validation.py (Phase 2)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.utils.validation import (
    validate_aligned_features,
    validate_log_return_series,
    validate_probability_frame,
    validate_realized_var_series,
    validate_time_grid_config,
)


# ── validate_probability_frame ───────────────────────────────────────────


def test_validate_probability_frame_happy_path():
    df = pd.DataFrame({"p_yes": [0.4, 0.6], "p_no": [0.6, 0.4]})
    # Must not raise.
    validate_probability_frame(df)


def test_validate_probability_frame_missing_column_raises():
    df = pd.DataFrame({"p_yes": [0.4, 0.6]})
    with pytest.raises(ValueError, match="missing required columns"):
        validate_probability_frame(df)


def test_validate_probability_frame_out_of_range_raises():
    df = pd.DataFrame({"p_yes": [0.4, 1.5], "p_no": [0.6, -0.5]})
    with pytest.raises(ValueError, match="out of range"):
        validate_probability_frame(df)


def test_validate_probability_frame_nan_forbidden_by_default():
    df = pd.DataFrame({"p_yes": [0.4, np.nan], "p_no": [0.6, 0.4]})
    with pytest.raises(ValueError, match="NaN"):
        validate_probability_frame(df)


def test_validate_probability_frame_nan_allowed_when_flag_set():
    df = pd.DataFrame({"p_yes": [np.nan, 0.6], "p_no": [np.nan, 0.4]})
    validate_probability_frame(df, allow_nan=True)  # must not raise


def test_validate_probability_frame_row_sum_drift_raises():
    """Row sums drifting far from 1 raise."""
    df = pd.DataFrame({"p_yes": [0.4, 0.6], "p_no": [0.4, 0.2]})  # sums: 0.8, 0.8
    with pytest.raises(ValueError, match="row sums"):
        validate_probability_frame(df)


def test_validate_probability_frame_row_sum_drift_under_tolerance_ok():
    df = pd.DataFrame({"p_yes": [0.401, 0.601], "p_no": [0.6, 0.4]})
    validate_probability_frame(df, sum_tolerance=0.05)


def test_validate_probability_frame_not_a_dataframe():
    with pytest.raises(ValueError, match="DataFrame"):
        validate_probability_frame([0.4, 0.6])  # type: ignore[arg-type]


# ── validate_log_return_series ───────────────────────────────────────────


def _make_log_return_series(values, tz="UTC"):
    idx = pd.date_range("2026-01-01", periods=len(values), freq="1min", tz=tz)
    return pd.Series(values, index=idx, name="log_return")


def test_validate_log_return_series_happy_path():
    s = _make_log_return_series([0.001, -0.002, 0.003])
    validate_log_return_series(s)


def test_validate_log_return_series_wrong_name():
    s = _make_log_return_series([0.001])
    s.name = "returns"
    with pytest.raises(ValueError, match="log_return"):
        validate_log_return_series(s)


def test_validate_log_return_series_naive_index():
    s = _make_log_return_series([0.001], tz=None)
    with pytest.raises(ValueError, match="tz-aware"):
        validate_log_return_series(s)


def test_validate_log_return_series_nan_raises():
    s = _make_log_return_series([0.001, np.nan, 0.003])
    with pytest.raises(ValueError, match="non-finite"):
        validate_log_return_series(s)


def test_validate_log_return_series_inf_raises():
    s = _make_log_return_series([0.001, np.inf])
    with pytest.raises(ValueError, match="non-finite"):
        validate_log_return_series(s)


def test_validate_log_return_series_empty_ok():
    idx = pd.DatetimeIndex([], tz="UTC")
    s = pd.Series([], index=idx, name="log_return", dtype=float)
    validate_log_return_series(s)  # must not raise


def test_validate_log_return_series_not_a_series():
    with pytest.raises(ValueError, match="Series"):
        validate_log_return_series([0.001, 0.002])  # type: ignore[arg-type]


# ── validate_realized_var_series ─────────────────────────────────────────


def _rv(values):
    idx = pd.date_range("2026-01-01", periods=len(values), freq="1h", tz="UTC")
    return pd.Series(values, index=idx, name="realized_var")


def test_validate_realized_var_series_happy_path():
    validate_realized_var_series(_rv([0.0, 0.1, 0.2, 0.3]))


def test_validate_realized_var_series_leading_nan_allowed():
    validate_realized_var_series(_rv([np.nan, np.nan, 0.1, 0.2]))


def test_validate_realized_var_series_interior_nan_raises():
    with pytest.raises(ValueError, match="interior NaN"):
        validate_realized_var_series(_rv([0.1, np.nan, 0.2]))


def test_validate_realized_var_series_negative_raises():
    with pytest.raises(ValueError, match="negative"):
        validate_realized_var_series(_rv([0.1, -0.01, 0.2]))


def test_validate_realized_var_series_strict_nan_disallowed():
    with pytest.raises(ValueError, match="NaN"):
        validate_realized_var_series(_rv([np.nan, 0.1]), allow_leading_nan=False)


# ── validate_aligned_features ────────────────────────────────────────────


def test_validate_aligned_features_happy_path(tiny_grid):
    rv = pd.Series(np.zeros(tiny_grid.n_intervals), index=tiny_grid.right_edges, name="realized_var")
    nv = pd.Series(np.zeros(tiny_grid.n_intervals), index=tiny_grid.right_edges, name="news_var")
    h = pd.Series(np.zeros(tiny_grid.n_intervals), index=tiny_grid.right_edges, name="entropy")
    validate_aligned_features(tiny_grid, rv, nv, h)  # must not raise


def test_validate_aligned_features_wrong_length(tiny_grid):
    bad = pd.Series([0.0], name="realized_var", index=tiny_grid.right_edges[:1])
    with pytest.raises(ValueError, match="length"):
        validate_aligned_features(tiny_grid, bad)


def test_validate_aligned_features_wrong_index(tiny_grid):
    shifted = tiny_grid.right_edges + pd.Timedelta(seconds=1)
    bad = pd.Series(np.zeros(tiny_grid.n_intervals), index=shifted, name="realized_var")
    with pytest.raises(ValueError, match="does not match"):
        validate_aligned_features(tiny_grid, bad)


def test_validate_aligned_features_requires_at_least_one():
    with pytest.raises(ValueError, match="at least one"):
        validate_aligned_features(None)  # type: ignore[arg-type]


# ── validate_time_grid_config ────────────────────────────────────────────


def test_validate_time_grid_config_happy_path(minimal_config):
    validate_time_grid_config(minimal_config)


def test_validate_time_grid_config_missing_block():
    with pytest.raises(ValueError, match="timeline"):
        validate_time_grid_config({})


def test_validate_time_grid_config_missing_key(minimal_config):
    del minimal_config["timeline"]["dt_model_s"]
    with pytest.raises(ValueError, match="dt_model_s"):
        validate_time_grid_config(minimal_config)


def test_validate_time_grid_config_non_divisible_dt(minimal_config):
    minimal_config["timeline"]["dt_model_s"] = 3601
    with pytest.raises(ValueError, match="dt_model_s"):
        validate_time_grid_config(minimal_config)


def test_validate_time_grid_config_non_divisible_window(minimal_config):
    minimal_config["timeline"]["window_duration_s"] = 3600 * 168 + 1
    with pytest.raises(ValueError, match="window_duration_s"):
        validate_time_grid_config(minimal_config)


def test_validate_time_grid_config_non_positive(minimal_config):
    minimal_config["timeline"]["dt_stock_s"] = 0
    with pytest.raises(ValueError, match="positive"):
        validate_time_grid_config(minimal_config)
