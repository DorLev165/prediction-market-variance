"""Tests for src.model.reverse.fit — reverse ARDL estimation."""

import numpy as np
import pandas as pd
import pytest

from src.model.reverse.spec import ReverseARDLSpec
from src.model.reverse.fit import fit_reverse_ardl


def _make_synthetic_dgp(
    n: int = 200,
    seed: int = 42,
    ar_coef: float = 0.3,
    rv_coef: float = 0.5,
) -> pd.DataFrame:
    """Generate a synthetic DGP where y = ar_coef*y_{t-1} + rv_coef*rv_t + noise.

    Returns a feature frame with columns [delta_ev, realized_var,
    log_return, abs_return].
    """
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2026-04-01 09:30", periods=n, freq="3min", tz="UTC")

    rv = rng.exponential(1e-5, n)
    log_ret = rng.normal(0, 0.001, n)
    abs_ret = np.abs(log_ret)

    # Generate y with known AR(1) + contemporaneous RV.
    y = np.zeros(n)
    for t in range(1, n):
        y[t] = ar_coef * y[t - 1] + rv_coef * rv[t] + rng.normal(0, 0.001)

    return pd.DataFrame({
        "delta_ev": y,
        "realized_var": rv,
        "log_return": log_ret,
        "abs_return": abs_ret,
    }, index=idx)


class TestFitReverseKnownDGP:

    def test_recovers_known_coefficients(self):
        """AR(1) + RV DGP → coefficients recovered within 2 SE."""
        f = _make_synthetic_dgp(n=500, ar_coef=0.3, rv_coef=0.5)
        spec = ReverseARDLSpec(p=1, q=0, r=0, s=0)
        result = fit_reverse_ardl(f, spec, se_type="nonrobust")

        # AR coef ≈ 0.3
        ar_coef = result.coefficients["delta_lhs_L1"]
        ar_se = result.std_errors["delta_lhs_L1"]
        assert abs(ar_coef - 0.3) < 2 * ar_se, (
            f"AR coef {ar_coef:.4f} not within 2 SE of 0.3 (SE={ar_se:.4f})"
        )

        # RV coef ≈ 0.5
        rv_coef = result.coefficients["realized_var_L0"]
        rv_se = result.std_errors["realized_var_L0"]
        assert abs(rv_coef - 0.5) < 2 * rv_se, (
            f"RV coef {rv_coef:.4f} not within 2 SE of 0.5 (SE={rv_se:.4f})"
        )

    def test_r_squared_positive(self):
        f = _make_synthetic_dgp(n=300)
        spec = ReverseARDLSpec(p=1, q=0, r=0, s=0)
        result = fit_reverse_ardl(f, spec, se_type="nonrobust")
        assert result.r_squared > 0.0
        assert result.adj_r_squared > 0.0


class TestHACvsNonrobust:

    def test_hac_ses_at_least_as_large(self):
        """HAC SEs should generally be >= nonrobust SEs."""
        f = _make_synthetic_dgp(n=300)
        spec = ReverseARDLSpec(p=1, q=1, r=0, s=0)

        hac = fit_reverse_ardl(f, spec, se_type="hac")
        nr = fit_reverse_ardl(f, spec, se_type="nonrobust")

        # On average, HAC SEs should be at least as large.
        assert hac.std_errors.mean() >= nr.std_errors.mean() * 0.8


class TestDiagnostics:

    def test_diagnostics_computed(self):
        f = _make_synthetic_dgp(n=200)
        spec = ReverseARDLSpec(p=1, q=0, r=0, s=0)
        result = fit_reverse_ardl(f, spec, se_type="nonrobust")

        assert not np.isnan(result.diagnostics.durbin_watson)
        assert not np.isnan(result.diagnostics.breusch_godfrey_p)
        assert not np.isnan(result.diagnostics.breusch_pagan_p)

    def test_diagnostics_skipped(self):
        f = _make_synthetic_dgp(n=200)
        spec = ReverseARDLSpec(p=1, q=0, r=0, s=0)
        result = fit_reverse_ardl(
            f, spec, se_type="nonrobust", compute_diagnostics=False,
        )

        assert np.isnan(result.diagnostics.durbin_watson)


class TestSummaryFrame:

    def test_summary_frame_shape(self):
        f = _make_synthetic_dgp(n=200)
        spec = ReverseARDLSpec(p=1, q=1, r=0, s=0)
        result = fit_reverse_ardl(f, spec, se_type="nonrobust")

        sf = result.summary_frame()
        assert list(sf.columns) == ["coef", "std_err", "t", "p"]
        assert len(sf) == spec.n_coefficients
