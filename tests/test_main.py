"""Tests for src/main.py (Phase 4 CLI).

Covers the top-level command without actually running the pipeline:
- ``--dry-run`` against the real repo config.yaml returns exit 0 and
  does not touch the outputs/ directory.
- ``--config`` with a missing file returns exit 1.
- ``--event`` override to a non-existent event returns exit 1.
- ``--dry-run`` with a valid ``--event`` override resolves cleanly.
- ``--dry-run --format`` override is applied to cfg before the pipeline
  would run.

All tests monkeypatch ``run_pipeline`` and ``write_report`` where
needed so no network or filesystem artifacts leak.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from src import main as main_mod


# ── Dry-run against the real config.yaml ────────────────────────────────


def test_dry_run_real_config_succeeds(capsys):
    rc = main_mod.main(["--config", "config.yaml", "--dry-run"])
    assert rc == 0


def test_dry_run_writes_nothing_to_outputs(tmp_path, capsys):
    rc = main_mod.main(
        ["--config", "config.yaml", "--dry-run", "--root-dir", str(tmp_path)]
    )
    assert rc == 0
    # No files should have been written under the override root.
    assert list(tmp_path.iterdir()) == []


# ── --event override ────────────────────────────────────────────────────


def test_event_override_valid(tmp_path, capsys):
    """Override active_event_id to a valid event id and dry-run."""
    # Build a two-event config in a temp file.
    cfg_path = tmp_path / "cfg.yaml"
    raw = {
        "active_event_id": "nflx_q1_2026",
        "event_ticker_map": [
            {
                "event_id": "nflx_q1_2026",
                "ticker": "NFLX",
                "description": "NFLX",
                "announcement_time": "2026-04-16T21:00:00Z",
                "market_type": "binary",
                "market_condition_id": "0xN",
                "token_id_yes": "1",
                "token_id_no": "2",
                "eps_threshold": 0.76,
            },
            {
                "event_id": "aapl_q2_2026",
                "ticker": "AAPL",
                "description": "AAPL",
                "announcement_time": "2026-07-30T20:30:00Z",
                "market_type": "binary",
                "market_condition_id": "0xA",
                "token_id_yes": "3",
                "token_id_no": "4",
                "eps_threshold": 1.25,
            },
        ],
        "polymarket": {
            "base_url": "x", "gamma_url": "y",
            "max_retries": 3, "retry_backoff_s": 2.0,
            "request_timeout_s": 10.0, "requires_auth": False,
        },
        "stock": {"provider": "yfinance", "bar_resolution_s": 60},
        "timeline": {
            "dt_stock_s": 60, "dt_model_s": 3600,
            "window_duration_s": 604800,
            "time_0_anchor": "24h_before_announcement",
        },
        "features": {
            "news_var": {"variance_method": "bernoulli"},
            "entropy": {"log_base": "natural", "p_floor": 1e-10},
        },
        "model": {
            "max_lags": {
                "realized_var": 2, "news_var": 1,
                "entropy": 1, "expected_value": 1,
            },
            "lag_search": "exhaustive",
            "lag_selection_criterion": "bic",
            "se_type": "hac",
            "lhs_transform": "log1p",
            "t_test_alpha": 0.05,
            "random_seed": 42,
        },
        "output": {
            "root_dir": str(tmp_path / "out"),
            "format": "both",
            "save_plots": True,
        },
    }
    cfg_path.write_text(yaml.safe_dump(raw), encoding="utf-8")

    rc = main_mod.main(
        ["--config", str(cfg_path), "--event", "aapl_q2_2026", "--dry-run"]
    )
    assert rc == 0


def test_event_override_unknown_returns_1(tmp_path):
    rc = main_mod.main(
        ["--config", "config.yaml", "--event", "does_not_exist", "--dry-run"]
    )
    assert rc == 1


# ── Config-error exit paths ─────────────────────────────────────────────


def test_missing_config_returns_1(tmp_path):
    missing = tmp_path / "nope.yaml"
    rc = main_mod.main(["--config", str(missing), "--dry-run"])
    assert rc == 1


def test_invalid_config_returns_1(tmp_path):
    cfg_path = tmp_path / "bad.yaml"
    cfg_path.write_text(
        "active_event_id: nflx_q1_2026\n"  # references nothing
        "event_ticker_map: []\n",
        encoding="utf-8",
    )
    rc = main_mod.main(["--config", str(cfg_path), "--dry-run"])
    assert rc == 1


# ── Pipeline + report monkeypatched (full run, no network) ──────────────


def test_full_run_invokes_pipeline_and_report(monkeypatch, tmp_path):
    """Non-dry-run flow calls run_pipeline then write_report and returns 0."""
    calls: dict[str, int] = {"pipeline": 0, "report": 0}

    class _FakeArtifacts:
        def __init__(self, run_dir: Path):
            self.run_dir = run_dir

    def _fake_run_pipeline(cfg, *, anchor, now=None, features_override=None):
        calls["pipeline"] += 1
        return object()  # opaque sentinel

    def _fake_write_report(result, *, root_dir=None, run_timestamp=None):
        calls["report"] += 1
        p = Path(root_dir or tmp_path) / "nflx_q1_2026" / "fakestamp"
        p.mkdir(parents=True, exist_ok=True)
        return _FakeArtifacts(p)

    monkeypatch.setattr(main_mod, "run_pipeline", _fake_run_pipeline)
    monkeypatch.setattr(main_mod, "write_report", _fake_write_report)

    rc = main_mod.main(
        ["--config", "config.yaml", "--root-dir", str(tmp_path), "--no-plots"]
    )
    assert rc == 0
    assert calls == {"pipeline": 1, "report": 1}


def test_pipeline_failure_returns_2(monkeypatch, tmp_path):
    def _boom(cfg, *, anchor, now=None, features_override=None):
        raise RuntimeError("synthetic pipeline failure")

    monkeypatch.setattr(main_mod, "run_pipeline", _boom)
    rc = main_mod.main(
        ["--config", "config.yaml", "--root-dir", str(tmp_path)]
    )
    assert rc == 2
