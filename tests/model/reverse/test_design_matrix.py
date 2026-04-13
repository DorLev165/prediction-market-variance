"""Tests for src.model.reverse.design_matrix."""

import numpy as np
import pandas as pd
import pytest

from src.model.reverse.spec import ReverseARDLSpec
from src.model.reverse.design_matrix import build_reverse_design_matrix


def _make_features(n: int = 50) -> pd.DataFrame:
    """Synthetic reverse-model feature frame."""
    idx = pd.date_range("2026-04-10 14:00", periods=n, freq="3min", tz="UTC")
    rng = np.random.default_rng(42)
    return pd.DataFrame({
        "delta_ev": rng.normal(0, 0.01, n),
        "realized_var": rng.exponential(1e-5, n),
        "log_return": rng.normal(0, 0.001, n),
        "abs_return": np.abs(rng.normal(0, 0.001, n)),
    }, index=idx)


class TestColumnNames:

    def test_column_names_match_spec(self):
        f = _make_features()
        spec = ReverseARDLSpec(p=2, q=1, r=1, s=1)
        y, X, _ = build_reverse_design_matrix(f, spec)

        expected_cols = [
            "const",
            "delta_lhs_L1", "delta_lhs_L2",
            "realized_var_L0", "realized_var_L1",
            "log_return_L0", "log_return_L1",
            "abs_return_L0", "abs_return_L1",
        ]
        assert list(X.columns) == expected_cols

    def test_zero_lags_produces_only_contemporaneous_plus_const(self):
        f = _make_features()
        spec = ReverseARDLSpec(p=0, q=0, r=0, s=0)
        y, X, _ = build_reverse_design_matrix(f, spec)

        expected_cols = [
            "const",
            "realized_var_L0",
            "log_return_L0",
            "abs_return_L0",
        ]
        assert list(X.columns) == expected_cols


class TestWarmUp:

    def test_warm_up_rows_dropped(self):
        f = _make_features(50)
        spec = ReverseARDLSpec(p=3, q=2, r=1, s=1)
        y, X, _ = build_reverse_design_matrix(f, spec)

        # max_lag = 3; should lose 3 rows from warm-up.
        assert len(y) == 50 - spec.max_lag

    def test_leading_nan_trim(self):
        f = _make_features(50)
        # Inject leading NaN block.
        f.iloc[:3, :] = np.nan
        spec = ReverseARDLSpec(p=1, q=1, r=0, s=0)
        y, X, n_dropped = build_reverse_design_matrix(f, spec)

        assert n_dropped == 3
        # After trim: 47 rows, then warm-up drop of 1 → 46.
        assert len(y) == 46


class TestNoNaNs:

    def test_no_nans_in_output(self):
        f = _make_features(100)
        spec = ReverseARDLSpec(p=5, q=3, r=2, s=2)
        y, X, _ = build_reverse_design_matrix(f, spec)

        assert not y.isna().any()
        assert not X.isna().any().any()


class TestAlignment:

    def test_y_and_X_aligned(self):
        f = _make_features(60)
        spec = ReverseARDLSpec(p=2, q=2, r=1, s=1)
        y, X, _ = build_reverse_design_matrix(f, spec)

        pd.testing.assert_index_equal(y.index, X.index)


class TestValidation:

    def test_raises_on_missing_column(self):
        f = _make_features().drop(columns=["log_return"])
        spec = ReverseARDLSpec(p=1, q=1, r=1, s=1)
        with pytest.raises(ValueError, match="missing required columns"):
            build_reverse_design_matrix(f, spec)

    def test_raises_on_too_few_rows(self):
        f = _make_features(5)
        spec = ReverseARDLSpec(p=3, q=3, r=3, s=3)
        with pytest.raises(ValueError, match="effective sample size"):
            build_reverse_design_matrix(f, spec)

    def test_raises_on_interior_nan(self):
        f = _make_features(50)
        f.iloc[25, 0] = np.nan  # interior NaN
        spec = ReverseARDLSpec(p=1, q=0, r=0, s=0)
        with pytest.raises(ValueError, match="interior NaN"):
            build_reverse_design_matrix(f, spec)
