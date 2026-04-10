"""Tests for src/features/news_var.py (Phase 2).

Covers both branches of the variance_method dispatch:
- "bernoulli" (D-010, D-018): p*(1-p) with no floor.
- "bin_corrected": Σ p_i * [(x_i - μ)² + (b_i - a_i)²/12].
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.features.news_var import compute_news_var
from src.utils.time_grid import TimeGrid


# ── Bernoulli branch (D-010, D-018) ──────────────────────────────────────


def test_news_var_bernoulli_formula(resampled_probs_fixture, minimal_config, tiny_grid):
    """Bernoulli: NewsVar_k = p_yes_k * (1 - p_yes_k)."""
    nv = compute_news_var(resampled_probs_fixture, minimal_config, tiny_grid)

    assert nv.name == "news_var"
    assert nv.index.equals(tiny_grid.right_edges)
    expected = resampled_probs_fixture["p_yes"] * (1.0 - resampled_probs_fixture["p_yes"])
    np.testing.assert_allclose(nv.values, expected.values, rtol=1e-12)


def test_news_var_bernoulli_certainty_is_zero(minimal_config, tiny_grid):
    """p=0 and p=1 give exactly 0 variance (no floor, D-018)."""
    p_yes = np.array([0.0, 1.0, 0.0, 1.0, 0.0, 1.0])
    df = pd.DataFrame({"p_yes": p_yes, "p_no": 1.0 - p_yes}, index=tiny_grid.right_edges)
    df.index.name = "timestamp"
    nv = compute_news_var(df, minimal_config, tiny_grid)
    assert (nv == 0.0).all()


def test_news_var_bernoulli_max_at_half(minimal_config, tiny_grid):
    """p=0.5 gives the maximum Bernoulli variance of 0.25."""
    df = pd.DataFrame(
        {"p_yes": np.full(tiny_grid.n_intervals, 0.5),
         "p_no":  np.full(tiny_grid.n_intervals, 0.5)},
        index=tiny_grid.right_edges,
    )
    df.index.name = "timestamp"
    nv = compute_news_var(df, minimal_config, tiny_grid)
    assert np.allclose(nv.values, 0.25)


def test_news_var_bernoulli_leading_nan_passes_through(minimal_config, tiny_grid):
    """Leading NaN rows produce NaN outputs (allow_nan=True upstream)."""
    p_yes = np.array([np.nan, np.nan, 0.5, 0.7, 0.9, 1.0])
    df = pd.DataFrame(
        {"p_yes": p_yes, "p_no": 1.0 - p_yes},
        index=tiny_grid.right_edges,
    )
    df.index.name = "timestamp"
    nv = compute_news_var(df, minimal_config, tiny_grid)
    assert nv.iloc[:2].isna().all()
    assert nv.iloc[2] == pytest.approx(0.25)


# ── Bin-corrected branch ────────────────────────────────────────────────


def _bin_cfg():
    return {"features": {"news_var": {"variance_method": "bin_corrected"}}}


def test_news_var_bin_corrected_known_answer(tiny_grid):
    """Hand-computed against a 2-bin market with known μ and variance."""
    # Two bins: [0, 1) and [1, 2). Midpoints 0.5 and 1.5. Widths both 1.
    # Within-bin correction per bin: 1/12.
    # If p = [0.5, 0.5], μ = 1.0, between = 0.5*(0.5-1)² + 0.5*(1.5-1)² = 0.25.
    # within = 0.5*(1/12) + 0.5*(1/12) = 1/12.
    # total = 0.25 + 1/12 = 1/3.
    bin_edges = np.array([0.0, 1.0, 2.0])
    n = tiny_grid.n_intervals
    df = pd.DataFrame(
        {"b0": np.full(n, 0.5), "b1": np.full(n, 0.5)},
        index=tiny_grid.right_edges,
    )
    df.index.name = "timestamp"
    nv = compute_news_var(df, _bin_cfg(), tiny_grid, bin_edges=bin_edges)

    expected = 0.25 + 1.0 / 12.0
    assert np.allclose(nv.values, expected)


def test_news_var_bin_corrected_single_bin_certainty(tiny_grid):
    """All probability on one bin still has a non-zero within-bin floor."""
    bin_edges = np.array([0.0, 1.0, 2.0])
    n = tiny_grid.n_intervals
    df = pd.DataFrame(
        {"b0": np.ones(n), "b1": np.zeros(n)},
        index=tiny_grid.right_edges,
    )
    df.index.name = "timestamp"
    nv = compute_news_var(df, _bin_cfg(), tiny_grid, bin_edges=bin_edges)
    # μ = 0.5, between = 0; within = 1 * 1/12.
    assert np.allclose(nv.values, 1.0 / 12.0)


def test_news_var_bin_corrected_row_nan_propagates(tiny_grid):
    bin_edges = np.array([0.0, 1.0, 2.0])
    n = tiny_grid.n_intervals
    b0 = np.full(n, 0.5); b0[0] = np.nan
    b1 = np.full(n, 0.5); b1[0] = np.nan
    df = pd.DataFrame({"b0": b0, "b1": b1}, index=tiny_grid.right_edges)
    df.index.name = "timestamp"
    nv = compute_news_var(df, _bin_cfg(), tiny_grid, bin_edges=bin_edges)
    assert np.isnan(nv.iloc[0])
    assert np.isfinite(nv.iloc[1:]).all()


def test_news_var_bin_corrected_requires_bin_edges(tiny_grid):
    df = pd.DataFrame(
        {"b0": np.full(tiny_grid.n_intervals, 0.5),
         "b1": np.full(tiny_grid.n_intervals, 0.5)},
        index=tiny_grid.right_edges,
    )
    df.index.name = "timestamp"
    with pytest.raises(ValueError, match="bin_edges"):
        compute_news_var(df, _bin_cfg(), tiny_grid)


def test_news_var_bin_corrected_rejects_non_increasing_edges(tiny_grid):
    bad_edges = np.array([0.0, 2.0, 1.0])
    df = pd.DataFrame(
        {"b0": np.full(tiny_grid.n_intervals, 0.5),
         "b1": np.full(tiny_grid.n_intervals, 0.5)},
        index=tiny_grid.right_edges,
    )
    df.index.name = "timestamp"
    with pytest.raises(ValueError, match="strictly increasing"):
        compute_news_var(df, _bin_cfg(), tiny_grid, bin_edges=bad_edges)


def test_news_var_bin_corrected_column_count_mismatch(tiny_grid):
    bin_edges = np.array([0.0, 1.0, 2.0, 3.0])  # 3 bins
    df = pd.DataFrame(  # only 2 columns
        {"b0": np.full(tiny_grid.n_intervals, 0.5),
         "b1": np.full(tiny_grid.n_intervals, 0.5)},
        index=tiny_grid.right_edges,
    )
    df.index.name = "timestamp"
    with pytest.raises(ValueError, match="bin"):
        compute_news_var(df, _bin_cfg(), tiny_grid, bin_edges=bin_edges)


# ── Dispatch / index validation ─────────────────────────────────────────


def test_news_var_unknown_method_raises(resampled_probs_fixture, tiny_grid):
    cfg = {"features": {"news_var": {"variance_method": "weird"}}}
    with pytest.raises(ValueError, match="variance_method"):
        compute_news_var(resampled_probs_fixture, cfg, tiny_grid)


def test_news_var_index_mismatch_raises(minimal_config, tiny_grid):
    df = pd.DataFrame(
        {"p_yes": np.full(tiny_grid.n_intervals, 0.5),
         "p_no":  np.full(tiny_grid.n_intervals, 0.5)},
        index=tiny_grid.right_edges + pd.Timedelta(seconds=1),
    )
    with pytest.raises(ValueError, match="right_edges"):
        compute_news_var(df, minimal_config, tiny_grid)
