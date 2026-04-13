"""Tests for src.features.polymarket_lhs — reverse model LHS computation."""

import numpy as np
import pandas as pd
import pytest

from src.features.polymarket_lhs import compute_polymarket_lhs


def _make_features(n: int = 10) -> pd.DataFrame:
    """Synthetic feature frame with expected_value and entropy columns."""
    idx = pd.date_range("2026-04-10 14:00", periods=n, freq="3min", tz="UTC")
    rng = np.random.default_rng(99)
    return pd.DataFrame({
        "realized_var": rng.exponential(1e-5, n),
        "news_var": rng.uniform(0, 0.25, n),
        "entropy": rng.uniform(0.5, 1.0, n),
        "expected_value": np.linspace(0.3, 0.7, n),
    }, index=idx)


class TestDeltaEV:

    def test_correctness(self):
        f = _make_features()
        lhs = compute_polymarket_lhs(f, "delta_ev")
        expected = f["expected_value"].diff()
        pd.testing.assert_series_equal(lhs, expected.rename("delta_ev"))

    def test_first_row_is_nan(self):
        f = _make_features()
        lhs = compute_polymarket_lhs(f, "delta_ev")
        assert pd.isna(lhs.iloc[0])

    def test_name(self):
        f = _make_features()
        lhs = compute_polymarket_lhs(f, "delta_ev")
        assert lhs.name == "delta_ev"


class TestDeltaEntropy:

    def test_correctness(self):
        f = _make_features()
        lhs = compute_polymarket_lhs(f, "delta_entropy")
        expected = f["entropy"].diff()
        pd.testing.assert_series_equal(lhs, expected.rename("delta_entropy"))


class TestEVLevel:

    def test_correctness(self):
        f = _make_features()
        lhs = compute_polymarket_lhs(f, "ev_level")
        expected = f["expected_value"].astype(float)
        pd.testing.assert_series_equal(lhs, expected.rename("ev_level"))

    def test_no_nan_first_row(self):
        """ev_level has no differencing, so no leading NaN."""
        f = _make_features()
        lhs = compute_polymarket_lhs(f, "ev_level")
        assert not pd.isna(lhs.iloc[0])


class TestValidation:

    def test_raises_on_missing_column(self):
        f = _make_features().drop(columns=["expected_value"])
        with pytest.raises(ValueError, match="missing required column"):
            compute_polymarket_lhs(f, "delta_ev")

    def test_raises_on_invalid_lhs(self):
        f = _make_features()
        with pytest.raises(ValueError, match="lhs_variable must be"):
            compute_polymarket_lhs(f, "nonsense")  # type: ignore[arg-type]
