"""Tests for src/features/expected_value.py (Phase 2, D-019).

Covers both dispatch branches and the cross-invariant with news_var:
for the bin_corrected method, the EV quantity must equal the μ used
internally by news_var's bin-corrected formula.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.features.expected_value import compute_expected_value
from src.features.news_var import compute_news_var


# ── Bernoulli branch ─────────────────────────────────────────────────────


def test_ev_bernoulli_equals_p_yes(resampled_probs_fixture, minimal_config, tiny_grid):
    """EV = p_yes for a binary market with Yes=1, No=0 coding."""
    ev = compute_expected_value(resampled_probs_fixture, minimal_config, tiny_grid)

    assert ev.name == "expected_value"
    assert ev.index.equals(tiny_grid.right_edges)
    np.testing.assert_allclose(
        ev.values, resampled_probs_fixture["p_yes"].values, rtol=1e-12
    )


def test_ev_bernoulli_without_p_no_column(minimal_config, tiny_grid):
    """The p_no column is optional in the bernoulli branch."""
    df = pd.DataFrame(
        {"p_yes": np.linspace(0.1, 0.9, tiny_grid.n_intervals)},
        index=tiny_grid.right_edges,
    )
    df.index.name = "timestamp"
    ev = compute_expected_value(df, minimal_config, tiny_grid)
    np.testing.assert_allclose(ev.values, df["p_yes"].values)


def test_ev_bernoulli_leading_nan_propagates(minimal_config, tiny_grid):
    n = tiny_grid.n_intervals
    p_yes = np.linspace(0.1, 0.9, n); p_yes[:2] = np.nan
    p_no = 1.0 - p_yes
    df = pd.DataFrame({"p_yes": p_yes, "p_no": p_no}, index=tiny_grid.right_edges)
    df.index.name = "timestamp"
    ev = compute_expected_value(df, minimal_config, tiny_grid)
    assert ev.iloc[:2].isna().all()
    assert ev.iloc[2:].notna().all()


def test_ev_bernoulli_missing_p_yes_raises(tiny_grid, minimal_config):
    df = pd.DataFrame(
        {"p_no": np.full(tiny_grid.n_intervals, 0.5)},
        index=tiny_grid.right_edges,
    )
    with pytest.raises(ValueError, match="p_yes"):
        compute_expected_value(df, minimal_config, tiny_grid)


# ── Bin-corrected branch ────────────────────────────────────────────────


def _bin_cfg():
    return {"features": {"news_var": {"variance_method": "bin_corrected"}}}


def test_ev_bin_corrected_known_answer(tiny_grid):
    """2-bin market: p=[0.5, 0.5], midpoints [0.5, 1.5], EV = 1.0."""
    bin_edges = np.array([0.0, 1.0, 2.0])
    n = tiny_grid.n_intervals
    df = pd.DataFrame(
        {"b0": np.full(n, 0.5), "b1": np.full(n, 0.5)},
        index=tiny_grid.right_edges,
    )
    df.index.name = "timestamp"
    ev = compute_expected_value(df, _bin_cfg(), tiny_grid, bin_edges=bin_edges)
    assert np.allclose(ev.values, 1.0)


def test_ev_bin_corrected_concentrated_on_one_bin(tiny_grid):
    """If all mass is in bin [1,2), EV = midpoint 1.5."""
    bin_edges = np.array([0.0, 1.0, 2.0])
    n = tiny_grid.n_intervals
    df = pd.DataFrame(
        {"b0": np.zeros(n), "b1": np.ones(n)},
        index=tiny_grid.right_edges,
    )
    df.index.name = "timestamp"
    ev = compute_expected_value(df, _bin_cfg(), tiny_grid, bin_edges=bin_edges)
    assert np.allclose(ev.values, 1.5)


def test_ev_bin_corrected_three_bin_nontrivial(tiny_grid):
    """Three bins with non-uniform probability."""
    bin_edges = np.array([0.0, 2.0, 4.0, 10.0])
    # midpoints: 1.0, 3.0, 7.0
    n = tiny_grid.n_intervals
    p = np.array([0.2, 0.3, 0.5])
    df = pd.DataFrame(
        {"b0": np.full(n, p[0]), "b1": np.full(n, p[1]), "b2": np.full(n, p[2])},
        index=tiny_grid.right_edges,
    )
    df.index.name = "timestamp"
    ev = compute_expected_value(df, _bin_cfg(), tiny_grid, bin_edges=bin_edges)
    expected = 0.2 * 1.0 + 0.3 * 3.0 + 0.5 * 7.0  # 4.6
    assert np.allclose(ev.values, expected)


def test_ev_bin_corrected_nan_propagates(tiny_grid):
    bin_edges = np.array([0.0, 1.0, 2.0])
    n = tiny_grid.n_intervals
    b0 = np.full(n, 0.5); b0[0] = np.nan
    b1 = np.full(n, 0.5); b1[0] = np.nan
    df = pd.DataFrame({"b0": b0, "b1": b1}, index=tiny_grid.right_edges)
    df.index.name = "timestamp"
    ev = compute_expected_value(df, _bin_cfg(), tiny_grid, bin_edges=bin_edges)
    assert np.isnan(ev.iloc[0])
    assert np.isfinite(ev.iloc[1:]).all()


def test_ev_bin_corrected_requires_bin_edges(tiny_grid):
    df = pd.DataFrame(
        {"b0": np.full(tiny_grid.n_intervals, 0.5),
         "b1": np.full(tiny_grid.n_intervals, 0.5)},
        index=tiny_grid.right_edges,
    )
    with pytest.raises(ValueError, match="bin_edges"):
        compute_expected_value(df, _bin_cfg(), tiny_grid)


def test_ev_bin_corrected_column_count_mismatch(tiny_grid):
    bin_edges = np.array([0.0, 1.0, 2.0, 3.0])  # 3 bins
    df = pd.DataFrame(  # 2 columns
        {"b0": np.full(tiny_grid.n_intervals, 0.5),
         "b1": np.full(tiny_grid.n_intervals, 0.5)},
        index=tiny_grid.right_edges,
    )
    with pytest.raises(ValueError, match="bin"):
        compute_expected_value(df, _bin_cfg(), tiny_grid, bin_edges=bin_edges)


# ── Cross-invariant with news_var (D-019) ───────────────────────────────


def test_ev_matches_news_var_mu_in_bin_corrected_branch(tiny_grid):
    """The EV used by expected_value must equal the μ used by news_var.

    For a given 3-bin probability frame, compute EV via expected_value and
    recompute μ manually (same formula), then confirm that plugging EV back
    into the between-bin sum reconstructs news_var[k] - within term.
    """
    bin_edges = np.array([0.0, 1.0, 3.0, 6.0])
    midpoints = 0.5 * (bin_edges[:-1] + bin_edges[1:])  # 0.5, 2.0, 4.5
    widths = bin_edges[1:] - bin_edges[:-1]             # 1, 2, 3
    within_per_bin = (widths * widths) / 12.0

    n = tiny_grid.n_intervals
    rng = np.random.default_rng(42)
    raw = rng.random((n, 3))
    probs = raw / raw.sum(axis=1, keepdims=True)
    df = pd.DataFrame(
        {"b0": probs[:, 0], "b1": probs[:, 1], "b2": probs[:, 2]},
        index=tiny_grid.right_edges,
    )
    df.index.name = "timestamp"

    cfg = _bin_cfg()
    ev = compute_expected_value(df, cfg, tiny_grid, bin_edges=bin_edges)
    nv = compute_news_var(df, cfg, tiny_grid, bin_edges=bin_edges)

    # μ per row from the public EV output.
    mu = ev.to_numpy()
    # Reconstruct between + within from μ.
    between = np.sum(probs * (midpoints[None, :] - mu[:, None]) ** 2, axis=1)
    within = probs @ within_per_bin
    reconstructed = between + within

    np.testing.assert_allclose(nv.values, reconstructed, rtol=1e-12, atol=1e-14)
    # And μ itself should equal probs @ midpoints.
    np.testing.assert_allclose(mu, probs @ midpoints, rtol=1e-12)


# ── Dispatch / index ────────────────────────────────────────────────────


def test_ev_unknown_method_raises(resampled_probs_fixture, tiny_grid):
    cfg = {"features": {"news_var": {"variance_method": "weird"}}}
    with pytest.raises(ValueError, match="variance_method"):
        compute_expected_value(resampled_probs_fixture, cfg, tiny_grid)


def test_ev_index_mismatch_raises(minimal_config, tiny_grid):
    df = pd.DataFrame(
        {"p_yes": np.full(tiny_grid.n_intervals, 0.5),
         "p_no":  np.full(tiny_grid.n_intervals, 0.5)},
        index=tiny_grid.right_edges + pd.Timedelta(seconds=1),
    )
    with pytest.raises(ValueError, match="right_edges"):
        compute_expected_value(df, minimal_config, tiny_grid)


def test_ev_output_metadata(resampled_probs_fixture, minimal_config, tiny_grid):
    ev = compute_expected_value(resampled_probs_fixture, minimal_config, tiny_grid)
    assert ev.name == "expected_value"
    assert ev.index.name == "timestamp"
    assert ev.index.equals(tiny_grid.right_edges)
    assert len(ev) == tiny_grid.n_intervals
