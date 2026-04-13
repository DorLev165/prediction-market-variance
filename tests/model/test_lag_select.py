"""Tests for src/model/lag_select.py (Phase 3).

Covers:
- LagBounds validation and grid-size arithmetic.
- select_lags (exhaustive) on a known DGP — BIC must pick the true spec.
- select_lags (sequential) smoke.
- AIC vs BIC criterion differences.
- LagSelectionResult structure (candidate table, bounds, search_mode).
- select_lags_from_config wiring.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.model.ardl import ARDLSpec
from src.model.lag_select import (
    LagBounds,
    LagSelectionResult,
    select_lags,
    select_lags_from_config,
)


# ── Fixtures ─────────────────────────────────────────────────────────────


@pytest.fixture
def synth_features_ar1_nv0() -> pd.DataFrame:
    """400-row DGP — AR(1) + NV(lag 0). Smaller than test_ardl's fixture to
    keep the exhaustive-grid tests fast.

    True spec: (p=1, q=0, r=0, s=0).
    """
    rng = np.random.default_rng(7)
    n = 400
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
def synth_features_ar2() -> pd.DataFrame:
    """DGP: y_t = 0.02 + 0.5*y_{t-1} + 0.3*y_{t-2} + eps, no Polymarket signal."""
    rng = np.random.default_rng(11)
    n = 500
    idx = pd.date_range("2026-01-01", periods=n, freq="h", tz="UTC")
    idx.name = "timestamp"

    nv = rng.uniform(0.05, 0.25, n)
    h = rng.uniform(0.1, 0.7, n)
    ev = rng.uniform(0.2, 0.8, n)
    y = np.zeros(n)
    y[0] = 0.10
    y[1] = 0.12
    for t in range(2, n):
        y[t] = 0.02 + 0.5 * y[t - 1] + 0.3 * y[t - 2] + 0.01 * rng.standard_normal()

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


# ── LagBounds ────────────────────────────────────────────────────────────


class TestLagBounds:
    def test_grid_size(self):
        b = LagBounds(p_max=2, q_max=1, r_max=1, s_max=1)
        assert b.grid_size() == 3 * 2 * 2 * 2  # 24

    def test_default_project_bounds_match_decisions(self):
        b = LagBounds(p_max=5, q_max=3, r_max=3, s_max=3)
        assert b.grid_size() == 6 * 4 * 4 * 4  # 384

    def test_negative_rejects(self):
        with pytest.raises(ValueError):
            LagBounds(p_max=-1, q_max=0, r_max=0, s_max=0)

    def test_non_int_rejects(self):
        with pytest.raises(ValueError):
            LagBounds(p_max=1.5, q_max=0, r_max=0, s_max=0)  # type: ignore[arg-type]


# ── Exhaustive selection ────────────────────────────────────────────────


class TestSelectLagsExhaustive:
    def test_bic_recovers_ar1_plus_nv0(self, synth_features_ar1_nv0):
        """On an AR(1)+NV(lag 0) DGP with n=1200, BIC must pick (1,0,0,0)."""
        bounds = LagBounds(p_max=3, q_max=2, r_max=2, s_max=2)
        sel = select_lags(
            synth_features_ar1_nv0, bounds,
            criterion="bic", search="exhaustive",
        )
        assert sel.spec.as_tuple() == (1, 0, 0, 0)
        assert sel.criterion == "bic"
        assert sel.search_mode == "exhaustive"

    def test_bic_picks_pure_ar2(self, synth_features_ar2):
        """DGP is AR(2) with no Polymarket signal — BIC picks q=r=s=0."""
        bounds = LagBounds(p_max=4, q_max=2, r_max=2, s_max=2)
        sel = select_lags(synth_features_ar2, bounds, criterion="bic")
        assert sel.spec.p == 2
        assert sel.spec.q == 0
        assert sel.spec.r == 0
        assert sel.spec.s == 0

    def test_candidate_table_schema_and_size(self, synth_features_ar1_nv0):
        bounds = LagBounds(p_max=2, q_max=1, r_max=1, s_max=1)
        sel = select_lags(synth_features_ar1_nv0, bounds, criterion="bic")
        assert isinstance(sel, LagSelectionResult)
        cand = sel.candidates
        assert set(cand.columns) >= {
            "p", "q", "r", "s", "n", "k", "aic", "bic", "hqic", "converged",
        }
        assert len(cand) == bounds.grid_size()  # 3*2*2*2 = 24
        assert cand["converged"].all()

    def test_aic_criterion_runs(self, synth_features_ar1_nv0):
        bounds = LagBounds(p_max=2, q_max=1, r_max=1, s_max=1)
        sel = select_lags(synth_features_ar1_nv0, bounds, criterion="aic")
        assert sel.criterion == "aic"
        rows = sel.candidates[
            (sel.candidates["p"] == sel.spec.p)
            & (sel.candidates["q"] == sel.spec.q)
            & (sel.candidates["r"] == sel.spec.r)
            & (sel.candidates["s"] == sel.spec.s)
        ]
        assert len(rows) == 1
        assert sel.criterion_value == pytest.approx(float(rows["aic"].iloc[0]))

    def test_hqic_criterion_runs(self, synth_features_ar1_nv0):
        """HQIC selection produces a valid spec and the returned
        ``criterion_value`` matches the minimum ``hqic`` row in the
        candidate table.
        """
        bounds = LagBounds(p_max=2, q_max=1, r_max=1, s_max=1)
        sel = select_lags(synth_features_ar1_nv0, bounds, criterion="hqic")
        assert sel.criterion == "hqic"
        # The chosen spec corresponds to the row with minimum hqic.
        argmin_row = sel.candidates.loc[sel.candidates["hqic"].idxmin()]
        assert sel.spec.p == int(argmin_row["p"])
        assert sel.spec.q == int(argmin_row["q"])
        assert sel.spec.r == int(argmin_row["r"])
        assert sel.spec.s == int(argmin_row["s"])
        assert sel.criterion_value == pytest.approx(float(argmin_row["hqic"]))
        # On a strong-signal DGP, HQIC should still recover p=1.
        assert sel.spec.p == 1

    def test_aic_and_bic_agree_on_strong_signal(self, synth_features_ar1_nv0):
        """On a strong-signal DGP with lots of data, AIC and BIC should
        agree at least on the AR order.
        """
        bounds = LagBounds(p_max=3, q_max=2, r_max=2, s_max=2)
        sel_aic = select_lags(synth_features_ar1_nv0, bounds, criterion="aic")
        sel_bic = select_lags(synth_features_ar1_nv0, bounds, criterion="bic")
        assert sel_aic.spec.p == sel_bic.spec.p == 1

    def test_best_matches_tabular_min(self, synth_features_ar1_nv0):
        bounds = LagBounds(p_max=2, q_max=1, r_max=1, s_max=1)
        sel = select_lags(synth_features_ar1_nv0, bounds, criterion="bic")
        argmin_row = sel.candidates.loc[sel.candidates["bic"].idxmin()]
        assert sel.spec.p == int(argmin_row["p"])
        assert sel.spec.q == int(argmin_row["q"])
        assert sel.spec.r == int(argmin_row["r"])
        assert sel.spec.s == int(argmin_row["s"])
        assert sel.criterion_value == pytest.approx(float(argmin_row["bic"]))

    def test_all_zero_spec_is_a_candidate(self, synth_features_ar1_nv0):
        bounds = LagBounds(p_max=2, q_max=1, r_max=1, s_max=1)
        sel = select_lags(synth_features_ar1_nv0, bounds, criterion="bic")
        zero_row = sel.candidates[
            (sel.candidates["p"] == 0)
            & (sel.candidates["q"] == 0)
            & (sel.candidates["r"] == 0)
            & (sel.candidates["s"] == 0)
        ]
        assert len(zero_row) == 1

    def test_unknown_criterion_raises(self, synth_features_ar1_nv0):
        bounds = LagBounds(p_max=1, q_max=1, r_max=1, s_max=1)
        with pytest.raises(ValueError, match="criterion"):
            select_lags(synth_features_ar1_nv0, bounds, criterion="r2adj")  # type: ignore[arg-type]

    def test_unknown_search_raises(self, synth_features_ar1_nv0):
        bounds = LagBounds(p_max=1, q_max=1, r_max=1, s_max=1)
        with pytest.raises(ValueError, match="search"):
            select_lags(
                synth_features_ar1_nv0, bounds,
                search="random",  # type: ignore[arg-type]
            )

    def test_all_specs_rejected_raises(self, synth_features_ar1_nv0):
        """If every candidate is too large for the sample, raise cleanly.

        With only 2 rows, even the trivial (0,0,0,0) spec needs 4
        coefficients, so every grid cell is rejected by
        ``build_design_matrix``'s sample-size check.
        """
        tiny = synth_features_ar1_nv0.iloc[:2].copy()
        bounds = LagBounds(p_max=3, q_max=2, r_max=2, s_max=2)
        with pytest.raises(ValueError, match="no ARDL spec"):
            select_lags(tiny, bounds, criterion="bic")


# ── Sequential selection ────────────────────────────────────────────────


class TestSelectLagsSequential:
    def test_sequential_runs_and_returns_valid_spec(self, synth_features_ar1_nv0):
        bounds = LagBounds(p_max=3, q_max=2, r_max=2, s_max=2)
        sel = select_lags(
            synth_features_ar1_nv0, bounds,
            criterion="bic", search="sequential",
        )
        assert sel.search_mode == "sequential"
        assert 0 <= sel.spec.p <= bounds.p_max
        assert 0 <= sel.spec.q <= bounds.q_max
        assert 0 <= sel.spec.r <= bounds.r_max
        assert 0 <= sel.spec.s <= bounds.s_max

    def test_sequential_recovers_ar_order(self, synth_features_ar1_nv0):
        """On a clean AR(1) DGP, sequential forward search must find p=1."""
        bounds = LagBounds(p_max=3, q_max=2, r_max=2, s_max=2)
        sel = select_lags(
            synth_features_ar1_nv0, bounds,
            criterion="bic", search="sequential",
        )
        assert sel.spec.p == 1

    def test_sequential_candidate_count_is_linear(self, synth_features_ar1_nv0):
        """Sequential search visits (p_max+1)+(q_max+1)+(r_max+1)+(s_max+1) cells."""
        bounds = LagBounds(p_max=3, q_max=2, r_max=2, s_max=2)
        sel = select_lags(
            synth_features_ar1_nv0, bounds,
            criterion="bic", search="sequential",
        )
        # 4 + 3 + 3 + 3 = 13 trials total.
        assert len(sel.candidates) == 13


# ── Config-driven wrapper ───────────────────────────────────────────────


class TestSelectLagsFromConfig:
    def test_reads_bounds_and_criterion(self, synth_features_ar1_nv0):
        cfg = {
            "model": {
                "max_lags": {
                    "realized_var": 3,
                    "news_var": 2,
                    "entropy": 2,
                    "expected_value": 2,
                },
                "lag_selection_criterion": "bic",
                "lag_search": "exhaustive",
                "lhs_transform": "log1p",
            }
        }
        sel = select_lags_from_config(synth_features_ar1_nv0, cfg)
        assert sel.criterion == "bic"
        assert sel.search_mode == "exhaustive"
        assert sel.bounds.p_max == 3
        assert sel.bounds.q_max == 2
        assert sel.bounds.r_max == 2
        assert sel.bounds.s_max == 2
        assert sel.spec.as_tuple() == (1, 0, 0, 0)

    def test_defaults_when_keys_missing(self, synth_features_ar1_nv0):
        cfg = {
            "model": {
                "max_lags": {
                    "realized_var": 2,
                    "news_var": 1,
                    "entropy": 1,
                    "expected_value": 1,
                }
            }
        }
        sel = select_lags_from_config(synth_features_ar1_nv0, cfg)
        assert sel.criterion == "bic"
        assert sel.search_mode == "exhaustive"

    def test_missing_max_lags_key_raises(self, synth_features_ar1_nv0):
        cfg = {
            "model": {
                "max_lags": {
                    "realized_var": 2,
                    "news_var": 1,
                    "entropy": 1,
                    # expected_value missing
                }
            }
        }
        with pytest.raises(ValueError, match="expected_value"):
            select_lags_from_config(synth_features_ar1_nv0, cfg)

    def test_missing_model_block_raises(self, synth_features_ar1_nv0):
        with pytest.raises(ValueError, match="realized_var"):
            select_lags_from_config(synth_features_ar1_nv0, cfg={})
