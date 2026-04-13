"""Tests for src/model/ardl.py (Phase 3).

Covers:
- ARDLSpec validation and geometry.
- build_design_matrix: column layout, warm-up drop, leading-NaN trimming,
  interior-NaN rejection, log1p transform, pure-function slicing (D-025).
- fit_ardl: synthetic DGP coefficient recovery, robust SE dispatch, fit
  metadata, predict_rv round-trip.
- Diagnostics: DW, Breusch-Godfrey, Breusch-Pagan smoke checks.
- fit_ardl_from_config wiring against a minimal config.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.model.ardl import (
    ARDLSpec,
    REGRESSOR_GROUPS,
    _newey_west_maxlags,
    build_design_matrix,
    fit_ardl,
    fit_ardl_from_config,
)


# ── Fixtures ─────────────────────────────────────────────────────────────


@pytest.fixture
def synth_features() -> pd.DataFrame:
    """A 1200-row aligned feature frame with a known ARDL(1,0,0,0) DGP.

    DGP (on the log1p scale):
        y_t = 0.05 + 0.5 * y_{t-1} + 0.8 * news_var_t + eps,   eps ~ N(0, 0.01^2)
        rv_t = expm1(y_t)  (so fit_ardl with lhs_transform='log1p' sees y_t)

    The entropy and expected_value columns are independent uniform noise,
    so an unbiased lag selector should drop them. The signal-to-noise
    ratio is tuned so 1200 observations recover all three coefficients
    within ±0.05.
    """
    rng = np.random.default_rng(7)
    n = 1200
    idx = pd.date_range("2026-01-01", periods=n, freq="h", tz="UTC")
    idx.name = "timestamp"

    nv = rng.uniform(0.05, 0.25, n)
    h = rng.uniform(0.1, 0.7, n)
    ev = rng.uniform(0.2, 0.8, n)
    y = np.zeros(n)
    y[0] = 0.10
    for t in range(1, n):
        y[t] = 0.05 + 0.5 * y[t - 1] + 0.8 * nv[t] + 0.01 * rng.standard_normal()

    rv = np.maximum(np.expm1(y), 0.0)
    return pd.DataFrame(
        {
            "realized_var": rv,
            "news_var": nv,
            "entropy": h,
            "expected_value": ev,
        },
        index=idx,
    )


@pytest.fixture
def small_features() -> pd.DataFrame:
    """A tiny 30-row feature frame for geometry / trimming checks."""
    rng = np.random.default_rng(11)
    n = 30
    idx = pd.date_range("2026-01-01", periods=n, freq="h", tz="UTC")
    idx.name = "timestamp"
    return pd.DataFrame(
        {
            "realized_var": rng.uniform(1e-6, 1e-4, n),
            "news_var": rng.uniform(0.05, 0.25, n),
            "entropy": rng.uniform(0.2, 0.7, n),
            "expected_value": rng.uniform(0.3, 0.8, n),
        },
        index=idx,
    )


# ── ARDLSpec ─────────────────────────────────────────────────────────────


class TestARDLSpec:
    def test_valid_spec(self):
        spec = ARDLSpec(p=3, q=2, r=1, s=1)
        assert spec.as_tuple() == (3, 2, 1, 1)
        assert spec.max_lag == 3

    def test_zero_spec_is_valid(self):
        spec = ARDLSpec(p=0, q=0, r=0, s=0)
        # const + RV(0 lags) + NV(lag 0) + H(lag 0) + EV(lag 0) = 4
        assert spec.n_coefficients == 4
        assert spec.max_lag == 0

    def test_n_coefficients_formula(self):
        # p=2,q=1,r=0,s=0 → 1 + 2 + 2 + 1 + 1 = 7
        assert ARDLSpec(p=2, q=1, r=0, s=0).n_coefficients == 7

    def test_negative_rejects(self):
        with pytest.raises(ValueError):
            ARDLSpec(p=-1, q=0, r=0, s=0)

    def test_non_int_rejects(self):
        with pytest.raises(ValueError):
            ARDLSpec(p=1.5, q=0, r=0, s=0)  # type: ignore[arg-type]

    def test_frozen_dataclass(self):
        spec = ARDLSpec(p=1, q=0, r=0, s=0)
        with pytest.raises(Exception):  # FrozenInstanceError
            spec.p = 2  # type: ignore[misc]


# ── build_design_matrix ─────────────────────────────────────────────────


class TestBuildDesignMatrix:
    def test_column_order_matches_regressor_groups(self, small_features):
        spec = ARDLSpec(p=2, q=1, r=1, s=1)
        y, X, _ = build_design_matrix(small_features, spec)

        assert X.columns[0] == "const"
        # Then RV lags 1..p, then NV, H, EV lags 0..lag in that order.
        expected = [
            "const",
            "realized_var_L1", "realized_var_L2",
            "news_var_L0", "news_var_L1",
            "entropy_L0", "entropy_L1",
            "expected_value_L0", "expected_value_L1",
        ]
        assert list(X.columns) == expected

    def test_warm_up_drop_equals_max_lag(self, small_features):
        spec = ARDLSpec(p=3, q=0, r=0, s=0)
        y, X, _ = build_design_matrix(small_features, spec)
        # 30 rows minus warm-up of 3 = 27.
        assert len(y) == 30 - spec.max_lag
        assert len(X) == 30 - spec.max_lag

    def test_warm_up_respects_largest_group_lag(self, small_features):
        spec = ARDLSpec(p=1, q=2, r=0, s=0)
        y, X, _ = build_design_matrix(small_features, spec)
        # max_lag = 2, so 30 - 2 = 28 rows survive.
        assert len(y) == 28

    def test_const_column_is_all_ones(self, small_features):
        spec = ARDLSpec(p=1, q=0, r=0, s=0)
        _, X, _ = build_design_matrix(small_features, spec)
        assert (X["const"] == 1.0).all()

    def test_log1p_transform_applied(self, small_features):
        spec = ARDLSpec(p=0, q=0, r=0, s=0)
        y, _, _ = build_design_matrix(small_features, spec, lhs_transform="log1p")
        np.testing.assert_allclose(
            y.to_numpy(),
            np.log1p(small_features["realized_var"].to_numpy()),
        )

    def test_none_transform_is_identity(self, small_features):
        spec = ARDLSpec(p=0, q=0, r=0, s=0)
        y, _, _ = build_design_matrix(small_features, spec, lhs_transform="none")
        np.testing.assert_allclose(
            y.to_numpy(),
            small_features["realized_var"].to_numpy(),
        )

    def test_leading_nan_block_is_trimmed(self, small_features):
        df = small_features.copy()
        df.iloc[:4, :] = np.nan
        spec = ARDLSpec(p=1, q=0, r=0, s=0)
        y, X, n_dropped = build_design_matrix(df, spec)
        assert n_dropped == 4
        # Remaining rows: 30 - 4 leading - 1 warm-up = 25.
        assert len(y) == 25

    def test_interior_nan_raises(self, small_features):
        df = small_features.copy()
        df.iloc[:2, :] = np.nan  # leading block OK
        df.iloc[15, 1] = np.nan  # interior NaN in news_var column
        with pytest.raises(ValueError, match="interior NaN"):
            build_design_matrix(df, ARDLSpec(p=1, q=0, r=0, s=0))

    def test_missing_column_raises(self, small_features):
        df = small_features.drop(columns=["entropy"])
        with pytest.raises(ValueError, match="missing required columns"):
            build_design_matrix(df, ARDLSpec(p=1, q=0, r=0, s=0))

    def test_unknown_transform_raises(self, small_features):
        with pytest.raises(ValueError, match="lhs_transform"):
            build_design_matrix(
                small_features,
                ARDLSpec(p=0, q=0, r=0, s=0),
                lhs_transform="sqrt",  # type: ignore[arg-type]
            )

    def test_sample_too_small_raises(self, small_features):
        # Asking for p=q=r=s=10 against 30 rows; n_coef = 1+10+11+11+11 = 44.
        spec = ARDLSpec(p=10, q=10, r=10, s=10)
        with pytest.raises(ValueError, match="sample size"):
            build_design_matrix(small_features, spec)

    def test_purity_slicing_is_consistent(self, synth_features):
        """D-025: build_design_matrix is pure — slicing the input and
        re-calling must give the same values as slicing the output.
        """
        spec = ARDLSpec(p=2, q=1, r=0, s=0)
        y_full, X_full, _ = build_design_matrix(synth_features, spec)

        slice_start, slice_end = 100, 300
        df_sliced = synth_features.iloc[slice_start:slice_end]
        y_sliced, X_sliced, _ = build_design_matrix(df_sliced, spec)

        # The intersection of the two time ranges should carry identical
        # design-matrix values (modulo the warm-up drop at the slice start).
        common_index = y_full.index.intersection(y_sliced.index)
        assert len(common_index) > 0
        np.testing.assert_allclose(
            y_full.loc[common_index].to_numpy(),
            y_sliced.loc[common_index].to_numpy(),
        )
        np.testing.assert_allclose(
            X_full.loc[common_index].to_numpy(),
            X_sliced.loc[common_index].to_numpy(),
        )

    def test_negative_rv_with_log1p_raises(self, small_features):
        df = small_features.copy()
        df.loc[df.index[0], "realized_var"] = -1e-5
        with pytest.raises(ValueError, match="negative"):
            build_design_matrix(df, ARDLSpec(p=1, q=0, r=0, s=0), lhs_transform="log1p")


# ── fit_ardl: DGP recovery + metadata ───────────────────────────────────


class TestFitARDL:
    def test_recovers_synthetic_ar1_plus_newsvar(self, synth_features):
        """True DGP is y_t = 0.01 + 0.4*y_{t-1} + 0.3*nv_t + eps.
        Fitting an ARDL(1,0,0,0) with lhs='log1p' should recover these
        within a generous tolerance given 400 observations.
        """
        spec = ARDLSpec(p=1, q=0, r=0, s=0)
        res = fit_ardl(synth_features, spec, se_type="nonrobust", lhs_transform="log1p")
        coefs = res.coefficients
        assert coefs["const"] == pytest.approx(0.05, abs=0.05)
        assert coefs["realized_var_L1"] == pytest.approx(0.5, abs=0.05)
        assert coefs["news_var_L0"] == pytest.approx(0.8, abs=0.05)

    def test_tiny_irrelevant_group_coefs_are_near_zero(self, synth_features):
        """Entropy and EV are independent uniform noise in the DGP —
        their fitted coefficients should be small relative to the
        signal coefficients."""
        spec = ARDLSpec(p=1, q=0, r=1, s=1)
        res = fit_ardl(synth_features, spec, se_type="nonrobust")
        assert abs(res.coefficients["entropy_L0"]) < 0.05
        assert abs(res.coefficients["expected_value_L0"]) < 0.05
        # And the AR + NV signal coefs should still dominate.
        assert res.coefficients["realized_var_L1"] > 0.35
        assert res.coefficients["news_var_L0"] > 0.5

    def test_hac_se_differs_from_nonrobust(self, synth_features):
        """HAC SEs should differ from classical OLS SEs on the same data."""
        spec = ARDLSpec(p=1, q=0, r=0, s=0)
        res_nr = fit_ardl(synth_features, spec, se_type="nonrobust")
        res_hac = fit_ardl(synth_features, spec, se_type="hac")
        # Point estimates are identical — only SEs change.
        np.testing.assert_allclose(
            res_nr.coefficients.to_numpy(),
            res_hac.coefficients.to_numpy(),
            rtol=1e-12,
        )
        # At least one SE should differ materially.
        assert not np.allclose(
            res_nr.std_errors.to_numpy(),
            res_hac.std_errors.to_numpy(),
            rtol=1e-6,
        )
        assert res_hac.hac_maxlags is not None
        assert res_hac.hac_maxlags > 0
        assert res_nr.hac_maxlags is None

    def test_hc3_runs_and_differs_from_nonrobust(self, synth_features):
        spec = ARDLSpec(p=1, q=0, r=0, s=0)
        res_nr = fit_ardl(synth_features, spec, se_type="nonrobust")
        res_hc3 = fit_ardl(synth_features, spec, se_type="hc3")
        np.testing.assert_allclose(
            res_nr.coefficients.to_numpy(),
            res_hc3.coefficients.to_numpy(),
            rtol=1e-12,
        )
        assert res_hc3.se_type == "hc3"

    def test_unknown_se_type_raises(self, synth_features):
        with pytest.raises(ValueError, match="se_type"):
            fit_ardl(
                synth_features,
                ARDLSpec(p=1, q=0, r=0, s=0),
                se_type="bootstrap",  # type: ignore[arg-type]
            )

    def test_result_metadata_is_populated(self, synth_features):
        spec = ARDLSpec(p=2, q=1, r=1, s=1)
        res = fit_ardl(synth_features, spec, se_type="nonrobust")
        assert res.spec == spec
        assert res.se_type == "nonrobust"
        assert res.lhs_transform == "log1p"
        assert res.diagnostics.n_obs == len(synth_features) - spec.max_lag
        assert res.diagnostics.n_params == spec.n_coefficients
        assert res.residuals.shape == res.fitted.shape
        assert res.y.index.equals(res.residuals.index)
        assert list(res.design.columns)[0] == "const"
        # All three information criteria are populated and finite.
        assert isinstance(res.aic, float) and np.isfinite(res.aic)
        assert isinstance(res.bic, float) and np.isfinite(res.bic)
        assert isinstance(res.hqic, float) and np.isfinite(res.hqic)
        # For any reasonable n > e^e ≈ 15, AIC < HQIC < BIC on the same fit.
        assert res.aic < res.hqic < res.bic

    def test_summary_frame_columns(self, synth_features):
        res = fit_ardl(synth_features, ARDLSpec(p=1, q=0, r=0, s=0), se_type="nonrobust")
        sf = res.summary_frame()
        assert list(sf.columns) == ["coef", "std_err", "t", "p"]
        assert "const" in sf.index
        assert "realized_var_L1" in sf.index

    def test_predict_rv_roundtrip(self, synth_features):
        """predict_rv must back-transform with expm1 so the Series lives
        on the original RealizedVar scale."""
        res = fit_ardl(synth_features, ARDLSpec(p=1, q=0, r=0, s=0), se_type="nonrobust")
        rv_hat = res.predict_rv()
        assert rv_hat.name == "realized_var_hat"
        # log1p(rv_hat) must equal the fitted y.
        np.testing.assert_allclose(
            np.log1p(rv_hat.to_numpy()),
            res.fitted.to_numpy(),
            rtol=1e-12,
        )

    def test_predict_rv_none_transform(self, synth_features):
        res = fit_ardl(
            synth_features,
            ARDLSpec(p=1, q=0, r=0, s=0),
            se_type="nonrobust",
            lhs_transform="none",
        )
        rv_hat = res.predict_rv()
        np.testing.assert_allclose(rv_hat.to_numpy(), res.fitted.to_numpy())

    def test_lag_group_coefs_returns_correct_slice(self, synth_features):
        spec = ARDLSpec(p=2, q=2, r=1, s=1)
        res = fit_ardl(synth_features, spec, se_type="nonrobust")
        rv_coefs = res.lag_group_coefs("realized_var")
        assert list(rv_coefs.index) == ["realized_var_L1", "realized_var_L2"]
        nv_coefs = res.lag_group_coefs("news_var")
        assert list(nv_coefs.index) == ["news_var_L0", "news_var_L1", "news_var_L2"]

    def test_lag_group_coefs_unknown_group_raises(self, synth_features):
        res = fit_ardl(synth_features, ARDLSpec(p=1, q=0, r=0, s=0), se_type="nonrobust")
        with pytest.raises(ValueError, match="group"):
            res.lag_group_coefs("volatility")


# ── Diagnostics ─────────────────────────────────────────────────────────


class TestDiagnostics:
    def test_diagnostics_populated(self, synth_features):
        res = fit_ardl(synth_features, ARDLSpec(p=1, q=0, r=0, s=0), se_type="nonrobust")
        d = res.diagnostics
        # DW is in [0, 4]; for iid residuals it should be near 2.
        assert 0.0 <= d.durbin_watson <= 4.0
        assert d.durbin_watson == pytest.approx(2.0, abs=0.3)
        # Breusch-Godfrey p-value is a probability.
        assert 0.0 <= d.breusch_godfrey_p <= 1.0
        assert 0.0 <= d.breusch_pagan_p <= 1.0
        assert d.n_obs == int(res.statsmodels_result.nobs)


# ── fit_ardl_from_config ────────────────────────────────────────────────


class TestFitARDLFromConfig:
    def test_reads_se_and_transform_from_cfg(self, synth_features):
        cfg = {"model": {"se_type": "nonrobust", "lhs_transform": "log1p"}}
        spec = ARDLSpec(p=1, q=0, r=0, s=0)
        res = fit_ardl_from_config(synth_features, cfg, spec=spec)
        assert res.se_type == "nonrobust"
        assert res.lhs_transform == "log1p"

    def test_default_when_cfg_empty(self, synth_features):
        res = fit_ardl_from_config(
            synth_features, cfg={}, spec=ARDLSpec(p=1, q=0, r=0, s=0)
        )
        assert res.se_type == "hac"
        assert res.lhs_transform == "log1p"


# ── Newey-West rule of thumb ────────────────────────────────────────────


class TestNeweyWestRule:
    def test_small_n_returns_nonnegative(self):
        assert _newey_west_maxlags(10) >= 0
        assert _newey_west_maxlags(3) == 0

    def test_large_n_monotone(self):
        assert _newey_west_maxlags(1000) >= _newey_west_maxlags(100)

    def test_capped_at_n_over_four(self):
        n = 20
        assert _newey_west_maxlags(n) <= n // 4

    def test_hundred_matches_rule(self):
        # floor(4 * 1^(2/9)) = 4
        assert _newey_west_maxlags(100) == 4


# ── Registry sanity ─────────────────────────────────────────────────────


def test_regressor_groups_exported():
    assert REGRESSOR_GROUPS == (
        "realized_var",
        "news_var",
        "entropy",
        "expected_value",
    )
