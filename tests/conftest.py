"""Shared pytest fixtures for the data-layer test suite."""

from __future__ import annotations

import pandas as pd
import pytest


@pytest.fixture
def minimal_config() -> dict:
    """A hermetic config dict containing only the keys the data layer reads.

    Values are literal and do not depend on ``config.yaml`` on disk.
    """
    return {
        "polymarket": {
            "base_url": "https://clob.polymarket.com",
            "gamma_url": "https://gamma-api.polymarket.com",
            "market_condition_id": "0xabc123",
            "token_id_yes": "111111111111111111111111111111",
            "token_id_no": "222222222222222222222222222222",
            "max_retries": 2,
            "retry_backoff_s": 0.0,   # zero backoff in tests — no sleeps
            "request_timeout_s": 5.0,
        },
        "stock": {
            "provider": "yfinance",
            "ticker": "UNTY",
            "bar_resolution_s": 60,
            "ibkr": {"host": "127.0.0.1", "port": 7497, "client_id": 1},
        },
    }


@pytest.fixture
def sample_polymarket_history_yes() -> dict:
    """Canned ``/prices-history`` response for the YES token."""
    return {
        "history": [
            {"t": 1_775_800_000, "p": 0.70},
            {"t": 1_775_803_600, "p": 0.72},
            {"t": 1_775_807_200, "p": 0.73},  # extra point NO does not have
            {"t": 1_775_810_800, "p": 0.71},
            {"t": 1_775_814_400, "p": 0.75},
        ]
    }


@pytest.fixture
def sample_polymarket_history_no() -> dict:
    """Canned ``/prices-history`` response for the NO token (with one gap)."""
    return {
        "history": [
            {"t": 1_775_800_000, "p": 0.30},
            {"t": 1_775_803_600, "p": 0.28},
            # GAP at t=1_775_807_200 — YES has this, NO does not
            {"t": 1_775_810_800, "p": 0.29},
            {"t": 1_775_814_400, "p": 0.25},
        ]
    }


@pytest.fixture
def sample_gamma_markets_response() -> list[dict]:
    """Canned Gamma API /markets array for a single binary market."""
    return [
        {
            "id": "314613",
            "conditionId": "0xabc123",
            "question": "Will UNTY beat $1.37 EPS?",
            "slug": "unty-q1-2026",
            "clobTokenIds": [
                "111111111111111111111111111111",
                "222222222222222222222222222222",
            ],
            "outcomes": ["Yes", "No"],
            "outcomePrices": ["0.72", "0.28"],
            "endDate": "2026-04-10T13:00:00Z",
        }
    ]


@pytest.fixture
def sample_yfinance_frame() -> pd.DataFrame:
    """A tiny DataFrame shaped exactly like the object ``yfinance`` returns."""
    idx = pd.date_range("2026-04-09 13:00:00", periods=5, freq="1min", tz="UTC")
    return pd.DataFrame(
        {
            "Open":   [50.00, 50.10, 50.05, 50.20, 50.25],
            "High":   [50.15, 50.20, 50.15, 50.30, 50.35],
            "Low":    [49.95, 50.05, 49.95, 50.10, 50.15],
            "Close":  [50.10, 50.05, 50.20, 50.25, 50.30],
            "Volume": [1_000, 1_100, 1_200, 1_300, 1_050],
        },
        index=idx,
    )
