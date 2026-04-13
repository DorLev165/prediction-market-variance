"""Unit and live tests for ``src.data.stock``.

Unit tests patch ``src.data.stock._yf_download`` so the ``yfinance`` package
need not be installed and no network traffic is generated. A live smoke test
marked ``@pytest.mark.network`` exercises the real yfinance path and is
skipped by default.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from src.data.stock import compute_log_returns, fetch_stock_bars


# ── unit tests ───────────────────────────────────────────────────────────────


def test_fetch_stock_bars_happy_path_yfinance(minimal_config, sample_yfinance_frame):
    """A normal yfinance frame should pass through with canonical schema."""
    start = datetime(2026, 4, 9, 13, 0, tzinfo=timezone.utc)
    end = datetime(2026, 4, 9, 13, 5, tzinfo=timezone.utc)

    with patch("src.data.stock._yf_download", return_value=sample_yfinance_frame):
        df = fetch_stock_bars(minimal_config, start, end)

    assert list(df.columns) == ["timestamp", "open", "high", "low", "close", "volume"]
    assert len(df) == 5
    assert df["timestamp"].is_monotonic_increasing
    assert df["timestamp"].dt.tz is not None
    assert (df["close"] > 0).all()


def test_fetch_stock_bars_raises_on_empty_frame(minimal_config):
    """An empty yfinance response must raise ValueError."""
    empty = pd.DataFrame()
    start = datetime(2026, 4, 9, 13, 0, tzinfo=timezone.utc)
    end = datetime(2026, 4, 9, 13, 5, tzinfo=timezone.utc)

    with patch("src.data.stock._yf_download", return_value=empty):
        with pytest.raises(ValueError, match="No bars returned"):
            fetch_stock_bars(minimal_config, start, end)


def test_fetch_stock_bars_delegates_to_ibkr_provider(minimal_config):
    """The IBKR branch must dispatch to :mod:`src.data.stock_ibkr`."""
    minimal_config["stock"]["provider"] = "ibkr"
    minimal_config["stock"]["bar_resolution_s"] = 1
    start = datetime(2026, 4, 9, 13, 0, tzinfo=timezone.utc)
    end = datetime(2026, 4, 9, 13, 5, tzinfo=timezone.utc)

    fake_frame = pd.DataFrame({
        "timestamp": pd.date_range(
            "2026-04-09 13:00:00", periods=5, freq="1s", tz="UTC",
        ),
        "open":   [50.00, 50.01, 50.02, 50.03, 50.04],
        "high":   [50.05, 50.06, 50.07, 50.08, 50.09],
        "low":    [49.95, 49.96, 49.97, 49.98, 49.99],
        "close":  [50.02, 50.03, 50.04, 50.05, 50.06],
        "volume": [100, 110, 120, 130, 140],
    })

    with patch(
        "src.data.stock_ibkr.fetch_stock_bars_ibkr",
        return_value=fake_frame,
    ) as mock_fn:
        df = fetch_stock_bars(minimal_config, start, end)

    assert mock_fn.call_count == 1
    assert list(df.columns) == [
        "timestamp", "open", "high", "low", "close", "volume",
    ]
    assert len(df) == 5


def test_fetch_stock_bars_raises_on_unknown_provider(minimal_config):
    minimal_config["stock"]["provider"] = "alpaca"
    start = datetime(2026, 4, 9, 13, 0, tzinfo=timezone.utc)
    end = datetime(2026, 4, 9, 13, 5, tzinfo=timezone.utc)

    with pytest.raises(ValueError, match="Unknown stock.provider"):
        fetch_stock_bars(minimal_config, start, end)


def test_fetch_stock_bars_rejects_naive_datetimes(minimal_config):
    naive_start = datetime(2026, 4, 9, 13, 0)
    naive_end = datetime(2026, 4, 9, 13, 5)
    with pytest.raises(ValueError, match="timezone-aware"):
        fetch_stock_bars(minimal_config, naive_start, naive_end)


def test_fetch_stock_bars_rejects_inverted_window(minimal_config):
    start = datetime(2026, 4, 9, 13, 5, tzinfo=timezone.utc)
    end = datetime(2026, 4, 9, 13, 0, tzinfo=timezone.utc)
    with pytest.raises(ValueError, match="strictly before"):
        fetch_stock_bars(minimal_config, start, end)


def test_fetch_stock_bars_forward_fills_small_gaps(minimal_config, caplog):
    """A short NaN run in close (≤ 5) is forward-filled with a WARNING.

    Uses a 30-row synthetic frame so a single NaN is well under the
    10 % missing-fraction threshold.
    """
    idx = pd.date_range("2026-04-09 13:00:00", periods=30, freq="1min", tz="UTC")
    raw = pd.DataFrame(
        {
            "Open":   np.linspace(50.0, 50.29, 30),
            "High":   np.linspace(50.1, 50.39, 30),
            "Low":    np.linspace(49.9, 50.19, 30),
            "Close":  np.linspace(50.05, 50.34, 30),
            "Volume": np.full(30, 1_000),
        },
        index=idx,
    )
    raw.loc[raw.index[10], "Close"] = np.nan  # single NaN, run length 1

    start = datetime(2026, 4, 9, 13, 0, tzinfo=timezone.utc)
    end = datetime(2026, 4, 9, 13, 30, tzinfo=timezone.utc)

    expected_fill = float(raw["Close"].iloc[9])

    with patch("src.data.stock._yf_download", return_value=raw):
        with caplog.at_level(logging.WARNING, logger="src.data.stock"):
            df = fetch_stock_bars(minimal_config, start, end)

    assert df["close"].isna().sum() == 0
    # ffill carries the previous close into the gap row.
    assert df.iloc[10]["close"] == pytest.approx(expected_fill)
    assert any("Forward-filling" in rec.message for rec in caplog.records)


def test_fetch_stock_bars_raises_on_excessive_gaps(
    minimal_config, sample_yfinance_frame
):
    """Missing > 10% of close values must raise ValueError."""
    raw = sample_yfinance_frame.copy()
    # 5 rows, drop 2 closes → 40% missing.
    raw.loc[raw.index[1], "Close"] = np.nan
    raw.loc[raw.index[3], "Close"] = np.nan

    start = datetime(2026, 4, 9, 13, 0, tzinfo=timezone.utc)
    end = datetime(2026, 4, 9, 13, 5, tzinfo=timezone.utc)

    with patch("src.data.stock._yf_download", return_value=raw):
        with pytest.raises(ValueError, match="Too many missing"):
            fetch_stock_bars(minimal_config, start, end)


def test_compute_log_returns_correctness():
    """Hand-computed log returns from a synthetic close series."""
    bars = pd.DataFrame({
        "timestamp": pd.date_range("2026-04-09 13:00", periods=4, freq="1min", tz="UTC"),
        "close": [100.0, 101.0, 100.5, 102.0],
    })
    s = compute_log_returns(bars)

    assert s.name == "log_return"
    assert len(s) == 3  # one shorter than input
    expected = np.log(np.array([101.0, 100.5, 102.0]) / np.array([100.0, 101.0, 100.5]))
    np.testing.assert_allclose(s.to_numpy(), expected, rtol=1e-12)


def test_compute_log_returns_rejects_non_positive_close():
    bars = pd.DataFrame({
        "timestamp": pd.date_range("2026-04-09 13:00", periods=3, freq="1min", tz="UTC"),
        "close": [100.0, 0.0, 101.0],
    })
    with pytest.raises(ValueError, match="non-positive"):
        compute_log_returns(bars)


def test_compute_log_returns_requires_columns():
    bars = pd.DataFrame({"timestamp": [pd.Timestamp("2026-04-09 13:00", tz="UTC")]})
    with pytest.raises(ValueError, match="missing required columns"):
        compute_log_returns(bars)


# ── live smoke test ──────────────────────────────────────────────────────────


@pytest.mark.network
def test_live_fetch_active_ticker_yfinance():
    """Real fetch of the configured ticker's 1-minute bars over the last 2 h.

    This is a soft assertion: outside of US market hours yfinance may return
    an empty frame, in which case we skip rather than fail.
    """
    import yaml
    from pathlib import Path

    config_path = Path(__file__).resolve().parents[2] / "config.yaml"
    with config_path.open() as f:
        cfg = yaml.safe_load(f)

    end = datetime.now(timezone.utc)
    start = end - timedelta(hours=2)

    try:
        df = fetch_stock_bars(cfg, start, end)
    except ValueError as exc:
        if "No bars returned" in str(exc):
            pytest.skip(f"No bars from yfinance for last 2h: {exc}")
        raise

    assert not df.empty
    assert (df["close"] > 0).all()
    assert df["timestamp"].dt.tz is not None
