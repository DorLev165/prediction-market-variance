"""Shared pytest fixtures for the full test suite.

Phase 1 fixtures (``minimal_config``, ``sample_polymarket_history_*``,
``sample_gamma_markets_response``, ``sample_yfinance_frame``) feed the
data-layer tests. Phase 2 fixtures below (``tiny_grid``, ``dev_grid``,
``fake_log_returns``, ``fake_polymarket_wide``, ``resampled_probs_fixture``)
feed the TimeGrid and feature-layer tests.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.utils.time_grid import TimeGrid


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
            "ticker": "NFLX",
            "bar_resolution_s": 60,
            "ibkr": {"host": "127.0.0.1", "port": 7497, "client_id": 1},
        },
        "timeline": {
            "dt_stock_s": 60,
            "dt_model_s": 3600,
            "window_duration_s": 7 * 24 * 3600,  # 604 800 = 168 hours
            "time_0_anchor": "24h_before_announcement",
        },
        "features": {
            "news_var": {
                "variance_method": "bernoulli",
            },
            "entropy": {
                "log_base": "natural",
                "p_floor": 1e-10,
            },
        },
        "event_ticker_map": [
            {
                "market_condition_id": "0xabc123",  # must match polymarket above
                "ticker": "NFLX",
                "description": "Netflix Q1 2026 GAAP EPS vs $0.76 threshold",
                "announcement_time": "2026-04-16T21:00:00Z",
                "market_type": "binary",
                "eps_threshold": 0.76,
            },
        ],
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
            "question": "Will NFLX beat $0.76 EPS?",
            "slug": "nflx-q1-2026",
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


# ── Phase 2 fixtures ──────────────────────────────────────────────────────


@pytest.fixture
def fixed_now() -> pd.Timestamp:
    """A reproducible ``now`` for sliding_now TimeGrid construction."""
    return pd.Timestamp("2026-04-10T12:00:00Z")


@pytest.fixture
def tiny_grid() -> TimeGrid:
    """A 6-interval grid with ratio=6 (dt_model=60s, dt_stock=10s).

    Small enough that every interval and every stock-edge can be
    enumerated by hand in tests. Anchored at a fixed UTC timestamp so
    the fixture is deterministic across runs.
    """
    return TimeGrid(
        start=pd.Timestamp("2026-01-01T00:00:00Z"),
        dt_model_s=60,
        dt_stock_s=10,
        n_intervals=6,
        anchor_mode="sliding_now",
    )


@pytest.fixture
def dev_grid() -> TimeGrid:
    """A realistic 168-interval dev-mode grid (1-hour model, 1-minute stock).

    Anchored at a fixed UTC timestamp (not ``utcnow``) so every test that
    touches this fixture is reproducible.
    """
    return TimeGrid(
        start=pd.Timestamp("2026-04-03T12:00:00Z"),
        dt_model_s=3600,
        dt_stock_s=60,
        n_intervals=168,
        anchor_mode="sliding_now",
    )


@pytest.fixture
def fake_log_returns(tiny_grid: TimeGrid) -> pd.Series:
    """A synthetic log-return series with exactly ``ratio`` returns per interval.

    Returns are placed at the right edge of each stock bar (one per
    ``stock_edges`` entry, excluding the very first which is the grid
    start). Values are deterministic and distinct per position so
    hand-computed RV sums are checkable.
    """
    # stock_edges has length 37; drop the first (== grid.start, open edge).
    idx = tiny_grid.stock_edges[1:]
    # Return at position j (0-indexed) = (j+1) * 1e-3. Clean numbers for
    # hand arithmetic: RV of interval k (which contains positions
    # k*6 .. k*6+5) is sum of ((k*6+i+1) * 1e-3)^2 for i in 0..5.
    values = (np.arange(len(idx)) + 1) * 1e-3
    s = pd.Series(values, index=idx, name="log_return")
    s.index.name = "timestamp"
    return s


@pytest.fixture
def fake_polymarket_wide(tiny_grid: TimeGrid) -> pd.DataFrame:
    """Irregular Polymarket-shaped ticks inside ``tiny_grid``.

    Layout (times are offsets from ``grid.start``):
      - interval 0 (0-60s):   one tick at +30s   p_yes=0.60
      - interval 1 (60-120s): two ticks at +70s and +110s
                              p_yes=[0.65, 0.70]  (last = 0.70 should win)
      - interval 2 (120-180s): EMPTY — must ffill from interval 1 (=0.70)
      - interval 3 (180-240s): one tick at +200s  p_yes=0.55
      - interval 4 (240-300s): one tick at +299s  p_yes=0.40  (near right edge)
      - interval 5 (300-360s): one tick EXACTLY at +360s (boundary)
                              p_yes=0.35  — must land in interval 5
    """
    start = tiny_grid.start
    rows = [
        (start + pd.Timedelta(seconds=30),  0.60, 0.40),
        (start + pd.Timedelta(seconds=70),  0.65, 0.35),
        (start + pd.Timedelta(seconds=110), 0.70, 0.30),
        (start + pd.Timedelta(seconds=200), 0.55, 0.45),
        (start + pd.Timedelta(seconds=299), 0.40, 0.60),
        (start + pd.Timedelta(seconds=360), 0.35, 0.65),
    ]
    df = pd.DataFrame(rows, columns=["timestamp", "p_yes", "p_no"])
    return df


@pytest.fixture
def resampled_probs_fixture(tiny_grid: TimeGrid) -> pd.DataFrame:
    """A small probability frame already aligned to ``tiny_grid.right_edges``.

    Chosen so NewsVar, Entropy, and EV can be hand-checked to several
    decimal places. Row sums are exactly 1 so the sum-drift validator
    is satisfied.
    """
    p_yes = np.array([0.5, 0.75, 0.90, 0.25, 0.10, 1.00])
    p_no = 1.0 - p_yes
    df = pd.DataFrame(
        {"p_yes": p_yes, "p_no": p_no},
        index=tiny_grid.right_edges,
    )
    df.index.name = "timestamp"
    return df
