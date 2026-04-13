"""Tests for src.model.reverse.lag_select — reverse ARDL lag selection."""

import numpy as np
import pandas as pd
import pytest

from src.model.reverse.lag_select import (
    ReverseLagBounds,
    select_reverse_lags,
)
from src.model.reverse.spec import ReverseARDLSpec


def _make_ar2_rv1_dgp(n: int = 300, seed: int = 42) -> pd.DataFrame:
    """Synthetic DGP: y_t = 0.4*y_{t-1} + 0.2*y_{t-2} + 0.5*rv_t + noise.

    BIC should select (p=2, q=0, r=0, s=0) — two AR lags, one
    contemporaneous RV lag, and no signed/abs return.
    """
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2026-04-01 09:30", periods=n, freq="3min", tz="UTC")

    rv = rng.exponential(1e-5, n)
    log_ret = rng.normal(0, 0.001, n)
    abs_ret = np.abs(log_ret)

    y = np.zeros(n)
    for t in range(2, n):
        y[t] = 0.4 * y[t - 1] + 0.2 * y[t - 2] + 0.5 * rv[t] + rng.normal(0, 0.001)

    return pd.DataFrame({
        "delta_ev": y,
        "realized_var": rv,
        "log_return": log_ret,
        "abs_return": abs_ret,
    }, index=idx)


class TestSelectsCorrectDGP:

    def test_bic_finds_true_spec(self):
        """BIC should recover (p=2, q=0, r=0, s=0) for the AR(2)+RV(0) DGP."""
        f = _make_ar2_rv1_dgp(n=500)
        bounds = ReverseLagBounds(p_max=4, q_max=2, r_max=2, s_max=2)
        result = select_reverse_lags(
            f, bounds, criterion="bic", lhs_column="delta_ev",
        )
        assert result.spec.p == 2
        assert result.spec.q == 0


class TestBICPenalizesOverfit:

    def test_bic_fewer_lags_than_aic(self):
        """BIC penalizes model size more heavily than AIC."""
        f = _make_ar2_rv1_dgp(n=300)
        bounds = ReverseLagBounds(p_max=4, q_max=2, r_max=2, s_max=2)

        bic_result = select_reverse_lags(f, bounds, criterion="bic")
        aic_result = select_reverse_lags(f, bounds, criterion="aic")

        bic_total = sum(bic_result.spec.as_tuple())
        aic_total = sum(aic_result.spec.as_tuple())
        assert bic_total <= aic_total


class TestGridSize:

    def test_grid_size_matches_bounds(self):
        bounds = ReverseLagBounds(p_max=3, q_max=2, r_max=1, s_max=1)
        assert bounds.grid_size() == 4 * 3 * 2 * 2  # 48


class TestAllCandidatesRecorded:

    def test_exhaustive_records_all(self):
        f = _make_ar2_rv1_dgp(n=200)
        bounds = ReverseLagBounds(p_max=2, q_max=1, r_max=1, s_max=1)
        result = select_reverse_lags(f, bounds, criterion="bic")
        assert len(result.candidates) == bounds.grid_size()


class TestSequentialSearch:

    def test_sequential_runs(self):
        f = _make_ar2_rv1_dgp(n=300)
        bounds = ReverseLagBounds(p_max=3, q_max=2, r_max=1, s_max=1)
        result = select_reverse_lags(
            f, bounds, criterion="bic", search="sequential",
        )
        assert result.search_mode == "sequential"
        assert result.spec.p >= 0
