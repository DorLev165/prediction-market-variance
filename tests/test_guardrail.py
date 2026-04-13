"""Tests for the CLAUDE.md HARD GUARDRAIL — Realized-Variance sample size.

Covers:
    * Raise path: ``N_per_interval < 10`` with no override → DegenerateRVError.
    * Override path: same config plus ``timeline.allow_degenerate_rv: true``
      → does not raise and logs a clear warning banner.
    * Healthy path: ``N_per_interval >= 10`` → silent pass-through.
    * report.py stamping: ``_is_degenerate_rv`` returns the right flag,
      and the ``_write_features_table`` caption gets the banner prefix.
    * End-to-end: ``run_pipeline`` raises on a degenerate config even
      when ``features_override`` is supplied.
"""

from __future__ import annotations

import logging
from unittest.mock import MagicMock

import pandas as pd
import pytest

from src.experiment import (
    DegenerateRVError,
    _check_rv_sample_size_guardrail,
    _GUARDRAIL_MIN_N,
)
from src.report import _is_degenerate_rv, _degenerate_banner


# ── _check_rv_sample_size_guardrail ─────────────────────────────────────────


def test_guardrail_raises_on_hourly_config():
    """The exact Q4 2025 incident config (dt=3600/3600) must raise."""
    cfg = {"timeline": {"dt_model_s": 3600, "dt_stock_s": 3600}}
    with pytest.raises(DegenerateRVError, match="DEGENERATE"):
        _check_rv_sample_size_guardrail(cfg)


def test_guardrail_raises_on_boundary_below_min():
    """N=9 (just under the min) must still raise."""
    cfg = {"timeline": {"dt_model_s": 9, "dt_stock_s": 1}}
    with pytest.raises(DegenerateRVError):
        _check_rv_sample_size_guardrail(cfg)


def test_guardrail_passes_at_exactly_min():
    """N=10 (exactly the minimum) must pass silently."""
    cfg = {"timeline": {"dt_model_s": 10, "dt_stock_s": 1}}
    n = _check_rv_sample_size_guardrail(cfg)
    assert n == 10


def test_guardrail_passes_at_production_ratio():
    """Production config (60/1 → N=60) must pass silently."""
    cfg = {"timeline": {"dt_model_s": 60, "dt_stock_s": 1}}
    n = _check_rv_sample_size_guardrail(cfg)
    assert n == 60


def test_guardrail_override_allows_degenerate(caplog):
    """``allow_degenerate_rv: true`` must bypass the raise and log a banner."""
    cfg = {
        "timeline": {
            "dt_model_s": 3600,
            "dt_stock_s": 3600,
            "allow_degenerate_rv": True,
        }
    }
    with caplog.at_level(logging.WARNING):
        n = _check_rv_sample_size_guardrail(cfg)
    assert n == 1
    # The loud banner must appear in the warning output so no reader misses it.
    joined = "\n".join(r.message for r in caplog.records)
    assert "DEGENERATE" in joined
    assert "OVERRIDE ACTIVE" in joined


def test_guardrail_raises_on_zero_dt_stock():
    """Zero or negative dt_stock_s must be caught explicitly."""
    cfg = {"timeline": {"dt_model_s": 60, "dt_stock_s": 0}}
    with pytest.raises(ValueError, match="dt_stock_s must be > 0"):
        _check_rv_sample_size_guardrail(cfg)


def test_guardrail_min_is_10():
    """Keep the guardrail threshold in sync with CLAUDE.md."""
    assert _GUARDRAIL_MIN_N == 10


# ── report._is_degenerate_rv ────────────────────────────────────────────────


def test_report_detects_degenerate_run():
    result = MagicMock()
    result.cfg = {"timeline": {"dt_model_s": 3600, "dt_stock_s": 3600}}
    is_degen, n_per = _is_degenerate_rv(result)
    assert is_degen is True
    assert n_per == 1


def test_report_detects_healthy_run():
    result = MagicMock()
    result.cfg = {"timeline": {"dt_model_s": 60, "dt_stock_s": 1}}
    is_degen, n_per = _is_degenerate_rv(result)
    assert is_degen is False
    assert n_per == 60


def test_degenerate_banner_mentions_n():
    msg = _degenerate_banner(5)
    assert "N=5" in msg
    assert "DEGENERATE" in msg


# ── Pipeline entry-point guardrail ──────────────────────────────────────────


def test_run_pipeline_raises_on_degenerate_config():
    """``run_pipeline`` must refuse a degenerate cfg even with features_override."""
    from src.pipeline import run_pipeline

    # A cfg that would otherwise pass all downstream validation but has a
    # catastrophic dt ratio.
    cfg = {
        "active_event": {"event_id": "test_evt", "ticker": "FAKE"},
        "active_event_id": "test_evt",
        "polymarket": {},
        "stock": {"ticker": "FAKE", "bar_resolution_s": 3600},
        "timeline": {
            "dt_model_s": 3600,
            "dt_stock_s": 3600,
            "window_duration_s": 3600 * 24,
            "time_0_anchor": "24h_before_announcement",
        },
        "features": {},
        "model": {},
    }
    with pytest.raises(DegenerateRVError):
        run_pipeline(cfg, features_override=pd.DataFrame())


def test_run_pipeline_override_bypasses_guardrail(caplog):
    """With ``allow_degenerate_rv=True`` the raise is skipped (pipeline will
    then fail downstream for its own reasons, but crucially NOT on the
    guardrail)."""
    from src.pipeline import run_pipeline

    cfg = {
        "active_event": {"event_id": "test_evt", "ticker": "FAKE"},
        "active_event_id": "test_evt",
        "polymarket": {},
        "stock": {"ticker": "FAKE", "bar_resolution_s": 3600},
        "timeline": {
            "dt_model_s": 3600,
            "dt_stock_s": 3600,
            "allow_degenerate_rv": True,
            "window_duration_s": 3600 * 24,
            "time_0_anchor": "24h_before_announcement",
        },
        "features": {},
        "model": {},
    }
    with caplog.at_level(logging.WARNING):
        with pytest.raises(Exception) as exc_info:
            # Bogus empty features_override will cause a downstream failure,
            # but NOT a DegenerateRVError — that's the guarantee we want.
            run_pipeline(cfg, features_override=pd.DataFrame())
    assert not isinstance(exc_info.value, DegenerateRVError)
    # And the warning banner must have been logged.
    joined = "\n".join(r.message for r in caplog.records)
    assert "DEGENERATE" in joined
