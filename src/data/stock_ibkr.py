"""
stock_ibkr — IBKR (Interactive Brokers) historical-bar data fetcher.

Role
----
Implements the ``"ibkr"`` branch of the :func:`src.data.stock.fetch_stock_bars`
dispatcher. Talks to a locally running **IB Gateway** (or TWS) via
``ib_insync``'s socket client, chunks the requested window to respect IBKR's
per-request duration limits, throttles between chunks to respect pacing
limits, and returns a canonical OHLCV DataFrame matching the yfinance branch's
schema.

Why IBKR
--------
yfinance caps intraday history at 1-minute resolution and only serves ~7 days
of it. IBKR Gateway serves 1-second bars for roughly the last 6 months, which
is the minimum resolution needed to compute meaningful **realized variance**
on 1-minute non-overlapping intervals (``N = 60`` sub-obs per RV interval,
well above the 10-obs guardrail in CLAUDE.md). See
:doc:`CLAUDE.md#hard-guardrail-realized-variance-sample-size`.

IBKR API constraints this module handles
----------------------------------------
1. **Per-request duration caps.** For 1-second bars the single-request limit
   is 1800 seconds (30 minutes). Longer windows must be chunked. We chunk by
   trading-day × 30-min windows so we never request air-gapped non-RTH
   intervals.
2. **Pacing limit.** IBKR rejects > ~60 historical-data requests in any
   rolling 10-minute window (error 162 "pacing violation"). We default to
   ``pacing_sleep_s = 10.5`` between chunks which yields ≤ 57 req/10min with
   margin. Configurable per deployment.
3. **Six-month depth wall.** Sub-minute bars older than ~6 months are
   permanently unavailable; the caller is responsible for not requesting
   them. We raise a clear error if the resulting frame is empty.
4. **Regular trading hours only.** We pass ``useRTH=True``, so off-hours
   ticks (pre/post-market auctions, extended hours) are not returned. This
   matches how realized-variance aggregation expects its input to be shaped.
5. **Read-only API.** ``ib.connect(..., readonly=True)`` tells ib_insync to
   skip the ``reqOpenOrders`` / ``reqCompletedOrders`` probes that Gateway's
   "Read-Only API" setting would otherwise reject with noisy error 321 lines.

Connection lifetime
-------------------
One connection per :func:`fetch_stock_bars_ibkr` call (connect on entry,
disconnect on exit via ``try/finally``). We do not maintain a long-lived
connection — the ib_insync event loop interaction with multi-ticker batch
runs is fragile and a fresh client_id per call avoids the class of bugs
where a stale connection leaks into a later request.

Implemented in: Phase 4 (IBKR production flip)
"""

from __future__ import annotations

import logging
import time
from datetime import datetime, time as dt_time, timedelta, timezone
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd

logger = logging.getLogger(__name__)


# ── Module constants ────────────────────────────────────────────────────────

# IBKR per-request maximum durations, keyed by the barSizeSetting string.
# Source: https://interactivebrokers.github.io/tws-api/historical_limitations.html
# Values are in seconds. Conservative: we pick the smaller of
# IBKR's stated maximum and a value that keeps chunks comfortably small.
_MAX_CHUNK_S: dict[str, int] = {
    "1 secs":   1800,       # 30 min
    "5 secs":   3600,       # 1 hour
    "10 secs":  14400,      # 4 hours
    "15 secs":  14400,      # 4 hours
    "30 secs":  28800,      # 8 hours
    "1 min":    86400,      # 1 day
    "2 mins":   86400,
    "3 mins":   86400,
    "5 mins":   86400,
    "15 mins":  86400 * 10,
    "30 mins":  86400 * 20,
    "1 hour":   86400 * 30,
    "1 day":    86400 * 365,
}

# Map bar_resolution_s (from config) → IBKR barSizeSetting string.
_BAR_SIZE_MAP: dict[int, str] = {
    1: "1 secs",
    5: "5 secs",
    10: "10 secs",
    15: "15 secs",
    30: "30 secs",
    60: "1 min",
    120: "2 mins",
    300: "5 mins",
    900: "15 mins",
    1800: "30 mins",
    3600: "1 hour",
    86400: "1 day",
}

# NYSE regular trading hours (ignores early closes / holidays; IBKR filters
# those server-side when useRTH=True).
_NYSE_TZ = ZoneInfo("America/New_York")
_NYSE_OPEN = dt_time(9, 30)
_NYSE_CLOSE = dt_time(16, 0)


# ── Public entry point ──────────────────────────────────────────────────────


def fetch_stock_bars_ibkr(
    config: dict,
    start: datetime,
    end: datetime,
) -> pd.DataFrame:
    """Fetch OHLCV bars from IBKR Gateway over ``[start, end]``.

    The request window is chunked along trading-day RTH sessions using
    at most :data:`_MAX_CHUNK_S` seconds per IBKR request. Chunks are
    fired sequentially with a ``pacing_sleep_s`` sleep between them to
    stay inside IBKR's historical-data pacing limits.

    Args:
        config: Parsed ``config.yaml``. Must contain ``stock.ticker``,
            ``stock.bar_resolution_s``, and ``stock.ibkr.{host, port,
            client_id, pacing_sleep_s, max_retries, retry_backoff_s}``.
        start: Lower bound (UTC tz-aware). Clipped to RTH per trading day.
        end: Upper bound (UTC tz-aware). Clipped to RTH per trading day.

    Returns:
        A DataFrame with columns ``[timestamp, open, high, low, close,
        volume]``, UTC tz-aware, sorted ascending, deduped on timestamp.
        Only RTH bars are included.

    Raises:
        ValueError: On malformed config / bad time bounds / empty result.
        RuntimeError: On IBKR request failure after all retries exhausted.
        ImportError: If ``ib_insync`` is not installed.
    """
    stock_cfg = config.get("stock")
    if not isinstance(stock_cfg, dict):
        raise ValueError("config.stock section is missing or not a dict")
    ticker = stock_cfg.get("ticker")
    if not ticker:
        raise ValueError("config.stock.ticker is required")

    bar_res = int(stock_cfg.get("bar_resolution_s", 1))
    if bar_res not in _BAR_SIZE_MAP:
        raise ValueError(
            f"unsupported stock.bar_resolution_s={bar_res}; supported: "
            f"{sorted(_BAR_SIZE_MAP.keys())}"
        )
    bar_size = _BAR_SIZE_MAP[bar_res]
    max_chunk_s = _MAX_CHUNK_S[bar_size]

    ibkr_cfg = stock_cfg.get("ibkr") or {}
    host = str(ibkr_cfg.get("host", "127.0.0.1"))
    port = int(ibkr_cfg.get("port", 4001))
    client_id = int(ibkr_cfg.get("client_id", 42))
    pacing_sleep_s = float(ibkr_cfg.get("pacing_sleep_s", 10.5))
    max_retries = int(ibkr_cfg.get("max_retries", 3))
    retry_backoff_s = float(ibkr_cfg.get("retry_backoff_s", 5.0))
    connect_timeout_s = float(ibkr_cfg.get("connect_timeout_s", 10.0))

    if start.tzinfo is None or end.tzinfo is None:
        raise ValueError("start/end must be timezone-aware datetimes")
    if start >= end:
        raise ValueError(f"start must be strictly before end ({start} >= {end})")

    chunks = _generate_rth_chunks(start, end, max_chunk_s=max_chunk_s)
    if not chunks:
        raise ValueError(
            f"No RTH chunks in [{start}, {end}] — window contains no trading "
            f"hours (weekend / holiday / off-hours only?)"
        )

    total_pacing_s = (len(chunks) - 1) * pacing_sleep_s
    logger.info(
        "ibkr: fetching %s bars for %s over %d RTH chunk(s) "
        "(bar_size=%s, max_chunk_s=%d, pacing_sleep_s=%.1f, est_total ~%.0fs)",
        bar_size, ticker, len(chunks), bar_size, max_chunk_s,
        pacing_sleep_s, total_pacing_s + len(chunks) * 0.5,
    )

    # Lazy import — keeps this module importable in test environments that
    # don't have ib_insync installed.
    try:
        from ib_insync import IB, Stock, util
    except ImportError as exc:
        raise ImportError(
            "ib_insync is required for the IBKR provider; "
            "install with `pip install ib_insync`."
        ) from exc

    ib = IB()
    try:
        logger.info(
            "ibkr: connecting to %s:%d (clientId=%d, readonly=True)",
            host, port, client_id,
        )
        ib.connect(
            host, port,
            clientId=client_id,
            timeout=connect_timeout_s,
            readonly=True,
        )
        logger.info("ibkr: connected — server version %d", ib.client.serverVersion())

        contract = Stock(ticker, "SMART", "USD")
        ib.qualifyContracts(contract)
        logger.info(
            "ibkr: contract qualified: %s (conId=%d, primaryExchange=%s)",
            contract.localSymbol, contract.conId, contract.primaryExchange,
        )

        all_bars: list[Any] = []
        for i, (c_start, c_end) in enumerate(chunks):
            chunk_dur_s = int((c_end - c_start).total_seconds())
            end_dt_str = c_end.astimezone(timezone.utc).strftime(
                "%Y%m%d %H:%M:%S UTC"
            )
            bars = _fetch_one_chunk(
                ib, contract,
                end_dt=end_dt_str,
                duration_s=chunk_dur_s,
                bar_size=bar_size,
                max_retries=max_retries,
                retry_backoff_s=retry_backoff_s,
            )
            logger.info(
                "ibkr: chunk %d/%d [%s → %s] got %d bars",
                i + 1, len(chunks),
                c_start.astimezone(_NYSE_TZ).strftime("%Y-%m-%d %H:%M %Z"),
                c_end.astimezone(_NYSE_TZ).strftime("%H:%M %Z"),
                len(bars),
            )
            all_bars.extend(bars)
            if i < len(chunks) - 1 and pacing_sleep_s > 0:
                time.sleep(pacing_sleep_s)

        if not all_bars:
            raise ValueError(
                f"IBKR returned zero bars for {ticker} in [{start}, {end}]. "
                f"Possible causes: (a) window outside ~6-month sub-minute "
                f"depth limit, (b) US equities market-data subscription not "
                f"active on your account, (c) all chunks fell on holidays."
            )

        df = util.df(all_bars)
        df = _normalise_ibkr_frame(df)
        df = df.drop_duplicates(subset=["timestamp"]).sort_values("timestamp")
        start_ts = pd.Timestamp(start).tz_convert("UTC")
        end_ts = pd.Timestamp(end).tz_convert("UTC")
        df = df[(df["timestamp"] >= start_ts) & (df["timestamp"] <= end_ts)]
        df = df.reset_index(drop=True)

        logger.info(
            "ibkr: final frame — %d bars for %s [%s → %s]",
            len(df), ticker,
            df["timestamp"].iloc[0] if len(df) else "n/a",
            df["timestamp"].iloc[-1] if len(df) else "n/a",
        )
        return df

    finally:
        if ib.isConnected():
            ib.disconnect()
            logger.info("ibkr: disconnected")


# ── Chunking ────────────────────────────────────────────────────────────────


def _generate_rth_chunks(
    start: datetime,
    end: datetime,
    *,
    max_chunk_s: int,
) -> list[tuple[datetime, datetime]]:
    """Slice ``[start, end]`` into RTH-only non-overlapping chunks.

    For each US trading day (Mon–Fri) inside the window, produce
    sub-chunks of at most ``max_chunk_s`` seconds covering
    ``[09:30 ET, 16:00 ET]`` clipped to ``[start, end]``. Weekends are
    skipped entirely. Holidays are not filtered client-side — IBKR
    will return empty frames for holiday chunks, which we tolerate.

    Returns:
        List of ``(chunk_start_utc, chunk_end_utc)`` tuples, sorted
        ascending, non-overlapping. Chunk bounds are UTC datetimes.
    """
    if start >= end:
        return []

    chunks: list[tuple[datetime, datetime]] = []

    # Walk business days in ET from start to end, inclusive.
    start_et_date = start.astimezone(_NYSE_TZ).date()
    end_et_date = end.astimezone(_NYSE_TZ).date()

    day = start_et_date
    while day <= end_et_date:
        # Mon=0 ... Fri=4 ... Sat=5, Sun=6
        if day.weekday() >= 5:
            day += timedelta(days=1)
            continue

        day_open_et = datetime.combine(day, _NYSE_OPEN, tzinfo=_NYSE_TZ)
        day_close_et = datetime.combine(day, _NYSE_CLOSE, tzinfo=_NYSE_TZ)
        day_open_utc = day_open_et.astimezone(timezone.utc)
        day_close_utc = day_close_et.astimezone(timezone.utc)

        # Clip the RTH session to the requested window.
        session_start = max(day_open_utc, start)
        session_end = min(day_close_utc, end)
        if session_start >= session_end:
            day += timedelta(days=1)
            continue

        # Sub-chunk the session.
        cursor = session_start
        while cursor < session_end:
            chunk_end = min(
                cursor + timedelta(seconds=max_chunk_s),
                session_end,
            )
            chunks.append((cursor, chunk_end))
            cursor = chunk_end

        day += timedelta(days=1)

    return chunks


# ── Chunk request with retry ────────────────────────────────────────────────


def _fetch_one_chunk(
    ib: Any,
    contract: Any,
    *,
    end_dt: str,
    duration_s: int,
    bar_size: str,
    max_retries: int,
    retry_backoff_s: float,
) -> list[Any]:
    """Fire one ``reqHistoricalData`` call with exponential-backoff retries.

    Treats any exception as transient and retries up to ``max_retries``
    times. The backoff doubles each attempt, seeded from
    ``retry_backoff_s``. IBKR pacing violations (error 162) are wrapped
    by ib_insync as a generic exception, which this catches.
    """
    duration_str = f"{duration_s} S"
    last_err: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            bars = ib.reqHistoricalData(
                contract,
                endDateTime=end_dt,
                durationStr=duration_str,
                barSizeSetting=bar_size,
                whatToShow="TRADES",
                useRTH=True,
                formatDate=1,
            )
            return list(bars) if bars else []
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            if attempt < max_retries:
                sleep_s = retry_backoff_s * (2 ** (attempt - 1))
                logger.warning(
                    "ibkr: chunk request failed (attempt %d/%d): %s — "
                    "retrying in %.1fs",
                    attempt, max_retries, exc, sleep_s,
                )
                time.sleep(sleep_s)
            else:
                logger.error(
                    "ibkr: chunk request failed after %d attempts: %s",
                    max_retries, exc,
                )
    raise RuntimeError(f"IBKR chunk request exhausted retries: {last_err}")


# ── Frame normalisation ─────────────────────────────────────────────────────


def _normalise_ibkr_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Convert the ``ib_insync.util.df(bars)`` frame to the canonical schema.

    Column expectations from ``util.df``:
        date, open, high, low, close, volume, average, barCount

    Canonical schema (matches :mod:`src.data.stock`):
        timestamp (UTC), open, high, low, close, volume
    """
    out = df.copy()
    if "date" not in out.columns:
        raise ValueError(
            f"IBKR frame is missing the 'date' column: {list(out.columns)}"
        )

    ts = pd.to_datetime(out["date"])
    # formatDate=1 returns tz-aware timestamps in the exchange local tz;
    # util.df exposes them as pandas datetimes that may or may not carry tz.
    if getattr(ts.dt, "tz", None) is None:
        # Assume exchange-local (ET) if tz-naive — IBKR docs imply this.
        ts = ts.dt.tz_localize(_NYSE_TZ).dt.tz_convert("UTC")
    else:
        ts = ts.dt.tz_convert("UTC")
    out["timestamp"] = ts

    needed = ["timestamp", "open", "high", "low", "close", "volume"]
    missing = [c for c in needed if c not in out.columns]
    if missing:
        raise ValueError(f"IBKR frame missing expected columns: {missing}")

    out = out[needed].copy()
    # Volume comes back as float in newer ib_insync; leave as float to avoid
    # loss-of-precision issues on very active tickers (> 2^53 intraday).
    return out
