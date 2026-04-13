"""
stock — Stock bar ingestion with provider dispatcher.

Role
----
Fetches stock price bars for a configured ticker over a user-specified time
window. A provider dispatcher routes to the active data source:

    * ``"yfinance"`` — free, 1-minute bars, last ~7 days only; used for quick
      dev-mode probes and offline tests.
    * ``"ibkr"`` — production path via TWS / IB Gateway using ``ib_insync``;
      serves 1-second bars for roughly the last 6 months with RTH filtering,
      chunking, and pacing throttles. Implemented in
      :mod:`src.data.stock_ibkr`.

Returned DataFrame schema:

    columns: [timestamp (UTC tz-aware), open, high, low, close, volume]

``compute_log_returns`` produces the log-return series used downstream by
``src/features/realised_var.py`` to aggregate into realised variances over
the shared TimeGrid's non-overlapping intervals.

Implemented in: Phase 1 (yfinance), Phase 4 (IBKR production flip)
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Maximum fraction of missing minute-bars tolerated before raising.
_MAX_MISSING_FRACTION = 0.10

# Maximum run of consecutive NaN close prices that we are willing to forward-fill.
_MAX_FFILL_RUN = 5


def fetch_stock_bars(
    config: dict,
    start: datetime,
    end: datetime,
) -> pd.DataFrame:
    """Fetch stock bars for the configured ticker over ``[start, end]``.

    Dispatches to the provider specified in ``config["stock"]["provider"]``.
    Supported providers: ``"yfinance"`` (legacy dev), ``"ibkr"`` (production,
    delegates to :mod:`src.data.stock_ibkr`).

    Args:
        config: Parsed ``config.yaml`` dict. Must contain ``stock.provider``
            and ``stock.ticker``.
        start: Inclusive lower time bound. Must be a timezone-aware
            ``datetime`` (UTC recommended).
        end: Inclusive upper time bound. Must be timezone-aware.

    Returns:
        A DataFrame with columns ``[timestamp, open, high, low, close, volume]``,
        sorted ascending by timestamp. Timestamps are UTC tz-aware.

    Raises:
        ValueError: If required config keys are missing, the time window is
            invalid, the response is empty, more than
            :data:`_MAX_MISSING_FRACTION` of expected minutes are missing,
            or the configured provider is not recognised.
    """
    stock_cfg = config.get("stock")
    if not isinstance(stock_cfg, dict):
        raise ValueError("config.stock section is missing or not a dict")

    provider = stock_cfg.get("provider")
    ticker = stock_cfg.get("ticker")
    if not ticker:
        raise ValueError("config.stock.ticker is required")

    if start.tzinfo is None or end.tzinfo is None:
        raise ValueError("start/end must be timezone-aware datetimes")
    if start >= end:
        raise ValueError(f"start must be strictly before end ({start} >= {end})")

    if provider == "yfinance":
        df = _fetch_yfinance(ticker, start, end)
        df = _handle_gaps(df, start, end)
    elif provider == "ibkr":
        from src.data.stock_ibkr import fetch_stock_bars_ibkr
        df = fetch_stock_bars_ibkr(config, start, end)
        # IBKR handles its own gap tolerance: RTH-only chunks will return
        # every bar that actually traded. We do NOT pass through
        # _handle_gaps, because that function assumes a uniform 1-minute
        # grid and would panic on the IBKR frame's sub-minute resolution.
    else:
        raise ValueError(f"Unknown stock.provider: {provider!r}")

    if df.empty:
        raise ValueError(f"No bars returned for ticker={ticker!r} in [{start}, {end}]")

    logger.info(
        "Fetched %d stock bars for %s (%s → %s) via %s",
        len(df), ticker, df["timestamp"].min(), df["timestamp"].max(), provider,
    )
    return df


def compute_log_returns(bars: pd.DataFrame) -> pd.Series:
    """Compute log-returns from a bars DataFrame's ``close`` column.

    Args:
        bars: DataFrame with at least ``timestamp`` and ``close`` columns.
            ``close`` must be strictly positive (the log is undefined otherwise).

    Returns:
        A ``pd.Series`` named ``log_return`` indexed by the timestamp of the
        *later* of each consecutive pair (i.e. the series is one element
        shorter than ``bars``). Values are ``ln(close_t / close_{t-1})``.

    Raises:
        ValueError: If required columns are missing or any ``close`` value is
            not strictly positive.
    """
    required = {"timestamp", "close"}
    missing = required - set(bars.columns)
    if missing:
        raise ValueError(f"bars is missing required columns: {sorted(missing)}")
    if (bars["close"] <= 0).any():
        raise ValueError("close column contains non-positive values; log-return undefined")

    close = bars["close"].to_numpy(dtype=float)
    log_ret = np.log(close[1:] / close[:-1])
    # Preserve tz: pd.DatetimeIndex(series) keeps the series' tz; .values would drop it.
    ts_index = pd.DatetimeIndex(bars["timestamp"])
    index = ts_index[1:]
    index.name = "timestamp"
    return pd.Series(log_ret, index=index, name="log_return")


# ── provider-specific fetchers ───────────────────────────────────────────────


def _fetch_yfinance(ticker: str, start: datetime, end: datetime) -> pd.DataFrame:
    """Fetch 1-minute bars from Yahoo Finance via the ``yfinance`` package.

    This is isolated in its own function so unit tests can patch
    ``src.data.stock._yf_download`` (injected below) without touching the
    top-level module.
    """
    raw = _yf_download(ticker=ticker, start=start, end=end)
    if raw is None or raw.empty:
        return pd.DataFrame(
            columns=["timestamp", "open", "high", "low", "close", "volume"]
        )

    df = _normalise_yfinance_frame(raw)
    return df


def _yf_download(ticker: str, start: datetime, end: datetime) -> Any:
    """Thin wrapper around yfinance — isolated for test patching."""
    import yfinance  # imported lazily so tests that patch this need not install yfinance

    yf_ticker = yfinance.Ticker(ticker)
    return yf_ticker.history(
        start=start,
        end=end,
        interval="1m",
        auto_adjust=False,
        prepost=False,
        actions=False,
    )


def _normalise_yfinance_frame(raw: pd.DataFrame) -> pd.DataFrame:
    """Convert a yfinance OHLCV frame into the canonical wide schema."""
    df = raw.copy()
    # yfinance returns a DatetimeIndex; may be tz-aware or tz-naive.
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
    else:
        df.index = df.index.tz_convert("UTC")

    df = df.reset_index()
    # yfinance uses 'Datetime' or 'Date' depending on interval; normalise to 'timestamp'.
    time_col = next(
        (c for c in df.columns if c in ("Datetime", "Date", "index", "timestamp")),
        None,
    )
    if time_col is None:
        raise ValueError(f"yfinance frame has no recognisable time column: {list(df.columns)}")
    df = df.rename(columns={
        time_col: "timestamp",
        "Open": "open",
        "High": "high",
        "Low": "low",
        "Close": "close",
        "Volume": "volume",
    })

    keep = ["timestamp", "open", "high", "low", "close", "volume"]
    missing = [c for c in keep if c not in df.columns]
    if missing:
        raise ValueError(f"yfinance frame missing expected columns: {missing}")

    df = df[keep].sort_values("timestamp").reset_index(drop=True)
    return df


# ── gap handling ─────────────────────────────────────────────────────────────


def _handle_gaps(df: pd.DataFrame, start: datetime, end: datetime) -> pd.DataFrame:
    """Forward-fill small NaN runs in ``close``; raise if too many gaps.

    Intraday bar series from any provider contain gaps during pre-market /
    post-market / weekends. We allow up to ``_MAX_MISSING_FRACTION`` total
    missing minutes relative to expected minutes and a maximum run-length of
    ``_MAX_FFILL_RUN`` consecutive NaNs before forward-filling. Exceeding
    either threshold raises ``ValueError`` — the caller should supply a
    narrower window.
    """
    close = df["close"]
    n = len(close)
    if n == 0:
        return df

    nan_mask = close.isna()
    total_nan = int(nan_mask.sum())
    frac_missing = total_nan / n
    if frac_missing > _MAX_MISSING_FRACTION:
        raise ValueError(
            f"Too many missing close values: {frac_missing:.2%} exceeds "
            f"{_MAX_MISSING_FRACTION:.0%} (n={n}, nan={total_nan})"
        )

    # Compute longest consecutive NaN run.
    longest_run = 0
    current_run = 0
    for is_nan in nan_mask.to_numpy():
        if is_nan:
            current_run += 1
            longest_run = max(longest_run, current_run)
        else:
            current_run = 0
    if longest_run > _MAX_FFILL_RUN:
        raise ValueError(
            f"Longest NaN run in close = {longest_run}, exceeds "
            f"_MAX_FFILL_RUN={_MAX_FFILL_RUN}"
        )

    if total_nan:
        logger.warning("Forward-filling %d NaN close values (longest run %d)",
                       total_nan, longest_run)
        df = df.copy()
        df["close"] = df["close"].ffill()

    return df
