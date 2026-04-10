"""Tests for src/features/entropy.py (Phase 2).

Covers the Shannon entropy formula with the configurable log base and
the p_floor treatment from D-018.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.features.entropy import compute_entropy
from src.utils.time_grid import TimeGrid


def _cfg(log_base="natural", p_floor=1e-10):
    return {"features": {"entropy": {"log_base": log_base, "p_floor": p_floor}}}


# ── Known-answer tests ──────────────────────────────────────────────────


def test_entropy_uniform_binary_is_log2(tiny_grid):
    """A 50/50 split has entropy log(2) in nats, 1.0 in bits."""
    n = tiny_grid.n_intervals
    df = pd.DataFrame(
        {"p_yes": np.full(n, 0.5), "p_no": np.full(n, 0.5)},
        index=tiny_grid.right_edges,
    )
    df.index.name = "timestamp"

    nat = compute_entropy(df, _cfg("natural"), tiny_grid)
    np.testing.assert_allclose(nat.values, np.log(2.0))

    bits = compute_entropy(df, _cfg("2"), tiny_grid)
    np.testing.assert_allclose(bits.values, 1.0)


def test_entropy_bernoulli_formula_against_hand_calc(resampled_probs_fixture, tiny_grid):
    """H = -p log p - (1-p) log(1-p) for the canonical fixture."""
    h = compute_entropy(resampled_probs_fixture, _cfg("natural"), tiny_grid)
    p_yes = resampled_probs_fixture["p_yes"].to_numpy()
    p_no = resampled_probs_fixture["p_no"].to_numpy()

    # Clip per the floor to mirror the module's treatment of exact 1.0.
    floor = 1e-10
    py_clipped = np.clip(p_yes, floor, 1.0)
    pn_clipped = np.clip(p_no, floor, 1.0)
    expected = -(py_clipped * np.log(py_clipped) + pn_clipped * np.log(pn_clipped))
    np.testing.assert_allclose(h.values, expected, rtol=1e-9, atol=1e-12)


def test_entropy_certainty_is_near_zero(tiny_grid):
    """p=1 on one outcome and p=0 on the other gives entropy ≈ 0."""
    n = tiny_grid.n_intervals
    df = pd.DataFrame(
        {"p_yes": np.ones(n), "p_no": np.zeros(n)},
        index=tiny_grid.right_edges,
    )
    df.index.name = "timestamp"
    h = compute_entropy(df, _cfg("natural", p_floor=1e-10), tiny_grid)
    assert np.allclose(h.values, 0.0, atol=1e-8)


def test_entropy_log_base_10(tiny_grid):
    """log base 10 with p=0.5 gives log10(2)."""
    n = tiny_grid.n_intervals
    df = pd.DataFrame(
        {"p_yes": np.full(n, 0.5), "p_no": np.full(n, 0.5)},
        index=tiny_grid.right_edges,
    )
    df.index.name = "timestamp"
    h = compute_entropy(df, _cfg("10"), tiny_grid)
    np.testing.assert_allclose(h.values, np.log10(2.0))


# ── NaN handling ────────────────────────────────────────────────────────


def test_entropy_leading_nan_propagates(tiny_grid):
    n = tiny_grid.n_intervals
    p_yes = np.full(n, 0.5); p_yes[:2] = np.nan
    p_no  = np.full(n, 0.5); p_no[:2]  = np.nan
    df = pd.DataFrame(
        {"p_yes": p_yes, "p_no": p_no},
        index=tiny_grid.right_edges,
    )
    df.index.name = "timestamp"
    h = compute_entropy(df, _cfg(), tiny_grid)
    assert h.iloc[:2].isna().all()
    assert h.iloc[2:].notna().all()


def test_entropy_p_floor_none_treats_zero_as_zero_contrib(tiny_grid):
    """With p_floor=None, exact-zero bins contribute 0 (convention 0·log 0 = 0)."""
    n = tiny_grid.n_intervals
    df = pd.DataFrame(
        {"p_yes": np.ones(n), "p_no": np.zeros(n)},
        index=tiny_grid.right_edges,
    )
    df.index.name = "timestamp"
    h = compute_entropy(df, _cfg(p_floor=None), tiny_grid)
    assert np.allclose(h.values, 0.0)


# ── Dispatch / validation ───────────────────────────────────────────────


def test_entropy_unknown_log_base_raises(resampled_probs_fixture, tiny_grid):
    with pytest.raises(ValueError, match="log_base"):
        compute_entropy(resampled_probs_fixture, _cfg(log_base="e"), tiny_grid)


def test_entropy_bad_p_floor_raises(resampled_probs_fixture, tiny_grid):
    with pytest.raises(ValueError, match="p_floor"):
        compute_entropy(resampled_probs_fixture, _cfg(p_floor=1.5), tiny_grid)


def test_entropy_index_mismatch_raises(minimal_config, tiny_grid):
    df = pd.DataFrame(
        {"p_yes": np.full(tiny_grid.n_intervals, 0.5),
         "p_no":  np.full(tiny_grid.n_intervals, 0.5)},
        index=tiny_grid.right_edges + pd.Timedelta(seconds=1),
    )
    with pytest.raises(ValueError, match="right_edges"):
        compute_entropy(df, minimal_config, tiny_grid)


def test_entropy_output_metadata(resampled_probs_fixture, tiny_grid):
    h = compute_entropy(resampled_probs_fixture, _cfg(), tiny_grid)
    assert h.name == "entropy"
    assert h.index.name == "timestamp"
    assert h.index.equals(tiny_grid.right_edges)
    assert len(h) == tiny_grid.n_intervals
