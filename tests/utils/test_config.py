"""Tests for src/utils/config.py (Phase 4).

Covers:
- load_config happy path (reads the real repo config.yaml).
- resolve_active_event injects the active event's fields into
  polymarket/stock blocks and exposes cfg["active_event"].
- Error cases: missing active_event_id, missing event_ticker_map,
  unknown active_event_id, incomplete event entry, duplicate event_id,
  and conflicting overrides in polymarket/stock blocks.
- Multi-event swap: changing active_event_id picks a different entry
  end-to-end.
"""

from __future__ import annotations

import copy

import pytest

from src.utils.config import load_config, resolve_active_event


# ── Fixtures ─────────────────────────────────────────────────────────────


@pytest.fixture
def two_event_cfg() -> dict:
    """Minimal hand-crafted config with two distinct events."""
    return {
        "active_event_id": "nflx_q1_2026",
        "event_ticker_map": [
            {
                "event_id": "nflx_q1_2026",
                "ticker": "NFLX",
                "description": "Netflix Q1 2026",
                "announcement_time": "2026-04-16T21:00:00Z",
                "market_type": "binary",
                "market_condition_id": "0xNFLX",
                "token_id_yes": "111",
                "token_id_no": "222",
                "eps_threshold": 0.76,
            },
            {
                "event_id": "aapl_q2_2026",
                "ticker": "AAPL",
                "description": "Apple Q2 2026",
                "announcement_time": "2026-07-30T20:30:00Z",
                "market_type": "binary",
                "market_condition_id": "0xAAPL",
                "token_id_yes": "333",
                "token_id_no": "444",
                "eps_threshold": 1.25,
            },
        ],
        "polymarket": {
            "base_url": "https://clob.polymarket.com",
            "gamma_url": "https://gamma-api.polymarket.com",
            "max_retries": 3,
            "retry_backoff_s": 2.0,
            "request_timeout_s": 10.0,
            "requires_auth": False,
        },
        "stock": {
            "provider": "yfinance",
            "bar_resolution_s": 60,
        },
    }


# ── load_config smoke ────────────────────────────────────────────────────


class TestLoadConfig:
    def test_reads_real_config_yaml(self):
        """The repo's checked-in config.yaml must load and resolve cleanly."""
        cfg = load_config("config.yaml")
        # After resolution the polymarket block must carry the injected
        # token IDs from the active event.
        assert "token_id_yes" in cfg["polymarket"]
        assert "token_id_no" in cfg["polymarket"]
        assert "market_condition_id" in cfg["polymarket"]
        # And the stock block must carry the active ticker.
        assert cfg["stock"]["ticker"] == "NFLX"
        assert cfg["active_event"]["event_id"] == "nflx_q1_2026"
        assert cfg["active_event"]["market_type"] == "binary"

    def test_missing_file_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_config(tmp_path / "nonexistent.yaml")


# ── resolve_active_event — happy paths ──────────────────────────────────


class TestResolveActiveEventHappy:
    def test_injects_polymarket_and_stock_fields(self, two_event_cfg):
        out = resolve_active_event(two_event_cfg)
        assert out["polymarket"]["token_id_yes"] == "111"
        assert out["polymarket"]["token_id_no"] == "222"
        assert out["polymarket"]["market_condition_id"] == "0xNFLX"
        assert out["polymarket"]["eps_threshold"] == 0.76
        # Endpoint settings are preserved.
        assert out["polymarket"]["base_url"] == "https://clob.polymarket.com"
        assert out["polymarket"]["max_retries"] == 3
        # Stock ticker injected.
        assert out["stock"]["ticker"] == "NFLX"
        # active_event exposed.
        assert out["active_event"]["event_id"] == "nflx_q1_2026"
        assert out["active_event"]["announcement_time"] == "2026-04-16T21:00:00Z"

    def test_does_not_mutate_input(self, two_event_cfg):
        before = copy.deepcopy(two_event_cfg)
        _ = resolve_active_event(two_event_cfg)
        assert two_event_cfg == before

    def test_swap_active_event_picks_second_entry(self, two_event_cfg):
        two_event_cfg["active_event_id"] = "aapl_q2_2026"
        out = resolve_active_event(two_event_cfg)
        assert out["stock"]["ticker"] == "AAPL"
        assert out["polymarket"]["token_id_yes"] == "333"
        assert out["polymarket"]["token_id_no"] == "444"
        assert out["polymarket"]["market_condition_id"] == "0xAAPL"
        assert out["polymarket"]["eps_threshold"] == 1.25
        assert out["active_event"]["event_id"] == "aapl_q2_2026"

    def test_scalar_market_without_eps_threshold(self, two_event_cfg):
        """eps_threshold is optional — scalar markets omit it."""
        two_event_cfg["event_ticker_map"][0].pop("eps_threshold")
        two_event_cfg["event_ticker_map"][0]["market_type"] = "scalar"
        out = resolve_active_event(two_event_cfg)
        assert "eps_threshold" not in out["polymarket"]
        assert out["active_event"]["market_type"] == "scalar"


# ── resolve_active_event — error cases ──────────────────────────────────


class TestResolveActiveEventErrors:
    def test_missing_active_event_id(self, two_event_cfg):
        del two_event_cfg["active_event_id"]
        with pytest.raises(ValueError, match="active_event_id"):
            resolve_active_event(two_event_cfg)

    def test_empty_active_event_id(self, two_event_cfg):
        two_event_cfg["active_event_id"] = ""
        with pytest.raises(ValueError, match="active_event_id"):
            resolve_active_event(two_event_cfg)

    def test_missing_event_ticker_map(self, two_event_cfg):
        del two_event_cfg["event_ticker_map"]
        with pytest.raises(ValueError, match="event_ticker_map"):
            resolve_active_event(two_event_cfg)

    def test_empty_event_ticker_map(self, two_event_cfg):
        two_event_cfg["event_ticker_map"] = []
        with pytest.raises(ValueError, match="event_ticker_map"):
            resolve_active_event(two_event_cfg)

    def test_unknown_active_event_id(self, two_event_cfg):
        two_event_cfg["active_event_id"] = "tsla_q3_2030"
        with pytest.raises(ValueError, match="tsla_q3_2030"):
            resolve_active_event(two_event_cfg)

    def test_entry_missing_required_field(self, two_event_cfg):
        del two_event_cfg["event_ticker_map"][0]["token_id_yes"]
        with pytest.raises(ValueError, match="token_id_yes"):
            resolve_active_event(two_event_cfg)

    def test_duplicate_event_id_raises(self, two_event_cfg):
        two_event_cfg["event_ticker_map"][1]["event_id"] = "nflx_q1_2026"
        with pytest.raises(ValueError, match="duplicate event_id"):
            resolve_active_event(two_event_cfg)

    def test_conflicting_polymarket_override_raises(self, two_event_cfg):
        two_event_cfg["polymarket"]["token_id_yes"] = "999"  # conflicts
        with pytest.raises(ValueError, match="token_id_yes"):
            resolve_active_event(two_event_cfg)

    def test_conflicting_stock_ticker_override_raises(self, two_event_cfg):
        two_event_cfg["stock"]["ticker"] = "TSLA"  # conflicts with NFLX
        with pytest.raises(ValueError, match="stock.ticker"):
            resolve_active_event(two_event_cfg)

    def test_non_dict_entry_raises(self, two_event_cfg):
        two_event_cfg["event_ticker_map"][0] = "not a dict"
        with pytest.raises(ValueError, match="must be a dict"):
            resolve_active_event(two_event_cfg)
