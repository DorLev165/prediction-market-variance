"""Unit tests for ``src.data.stock_ibkr``.

These tests do NOT require ``ib_insync`` to be installed in the test
environment: we inject a fake ``ib_insync`` module into ``sys.modules``
before importing ``src.data.stock_ibkr`` so the lazy import inside
:func:`fetch_stock_bars_ibkr` picks up our fakes. No network traffic
and no Gateway connection is ever made.

Coverage:
    * RTH-chunk generation with weekend / off-hours clipping.
    * Per-chunk duration limits.
    * Fake IB round-trip returning a canonical OHLCV frame.
    * Retry-on-transient-error then success.
    * Retry-exhausted → RuntimeError.
    * Empty-result → ValueError with a helpful message.
    * Rejection of tz-naive inputs and bad bar resolutions.
"""

from __future__ import annotations

import sys
import types
from datetime import datetime, timezone

import pandas as pd
import pytest


# ── Fake ib_insync module (module-scoped session install) ──────────────────


class _FakeBar:
    """Matches the attributes ``ib_insync.util.df`` reads from a BarData."""

    def __init__(self, date, o, h, l, c, v):
        self.date = date
        self.open = o
        self.high = h
        self.low = l
        self.close = c
        self.volume = v
        self.average = c
        self.barCount = 1


class _FakeClient:
    def serverVersion(self) -> int:
        return 176


class _FakeIB:
    """Minimal fake standing in for ``ib_insync.IB``.

    Tests attach a ``hist_handler`` callable to each instance via the
    class attribute before constructing — that callable receives the
    keyword arguments of ``reqHistoricalData`` and returns the bar list
    (or raises) for that chunk.
    """

    hist_handler = None  # type: ignore[assignment]

    def __init__(self) -> None:
        self._connected = False
        self.client = _FakeClient()
        self.connect_calls: list[dict] = []
        self.req_calls: list[dict] = []

    def connect(self, host, port, clientId, timeout, readonly):
        self._connected = True
        self.connect_calls.append(
            {
                "host": host,
                "port": port,
                "clientId": clientId,
                "timeout": timeout,
                "readonly": readonly,
            }
        )

    def disconnect(self):
        self._connected = False

    def isConnected(self):
        return self._connected

    def qualifyContracts(self, contract):
        contract.conId = 265598
        contract.primaryExchange = "NASDAQ"
        contract.localSymbol = contract.symbol
        return [contract]

    def reqHistoricalData(
        self,
        contract,
        *,
        endDateTime,
        durationStr,
        barSizeSetting,
        whatToShow,
        useRTH,
        formatDate,
    ):
        call = {
            "endDateTime": endDateTime,
            "durationStr": durationStr,
            "barSizeSetting": barSizeSetting,
            "whatToShow": whatToShow,
            "useRTH": useRTH,
            "formatDate": formatDate,
        }
        self.req_calls.append(call)
        handler = type(self).hist_handler
        if handler is None:
            return []
        return handler(call)


class _FakeStock:
    def __init__(self, symbol, exchange, currency):
        self.symbol = symbol
        self.exchange = exchange
        self.currency = currency
        self.conId = 0
        self.primaryExchange = ""
        self.localSymbol = symbol


def _fake_util_df(bars: list[_FakeBar]) -> pd.DataFrame:
    """Stand-in for ``ib_insync.util.df``."""
    if not bars:
        return pd.DataFrame()
    return pd.DataFrame(
        {
            "date": [b.date for b in bars],
            "open": [b.open for b in bars],
            "high": [b.high for b in bars],
            "low": [b.low for b in bars],
            "close": [b.close for b in bars],
            "volume": [b.volume for b in bars],
            "average": [b.average for b in bars],
            "barCount": [b.barCount for b in bars],
        }
    )


@pytest.fixture(autouse=True)
def _install_fake_ib_insync(monkeypatch):
    """Install a fake ``ib_insync`` module for every test in this file."""
    fake_mod = types.ModuleType("ib_insync")
    fake_mod.IB = _FakeIB  # type: ignore[attr-defined]
    fake_mod.Stock = _FakeStock  # type: ignore[attr-defined]
    fake_util = types.SimpleNamespace(df=_fake_util_df)
    fake_mod.util = fake_util  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "ib_insync", fake_mod)
    # Also reset the class-level hist_handler between tests.
    _FakeIB.hist_handler = None
    yield


# ── Fixtures ────────────────────────────────────────────────────────────────


@pytest.fixture
def ibkr_config() -> dict:
    """A minimal config dict targeting the IBKR provider path."""
    return {
        "stock": {
            "provider": "ibkr",
            "ticker": "AAPL",
            "bar_resolution_s": 1,
            "ibkr": {
                "host": "127.0.0.1",
                "port": 4001,
                "client_id": 42,
                "pacing_sleep_s": 0.0,      # zero sleeps in tests
                "max_retries": 3,
                "retry_backoff_s": 0.0,     # zero backoff in tests
                "connect_timeout_s": 5.0,
            },
        },
    }


# ── RTH chunker ─────────────────────────────────────────────────────────────


def test_generate_rth_chunks_skips_weekend():
    from src.data.stock_ibkr import _generate_rth_chunks

    # Friday 2026-04-10 14:00 UTC (10:00 ET) → Monday 2026-04-13 14:30 UTC (10:30 ET).
    start = datetime(2026, 4, 10, 14, 0, tzinfo=timezone.utc)
    end = datetime(2026, 4, 13, 14, 30, tzinfo=timezone.utc)
    chunks = _generate_rth_chunks(start, end, max_chunk_s=1800)

    # We should have Friday chunks from 14:00-20:00 UTC (10:00-16:00 ET)
    # plus Monday 13:30-14:30 UTC (09:30-10:30 ET). Saturday + Sunday dropped.
    assert len(chunks) > 0
    # Every chunk must be on a weekday in ET.
    for c_start, c_end in chunks:
        assert c_start < c_end
        wd = c_start.astimezone(_NYSE_TZ()).weekday()
        assert wd < 5


def test_generate_rth_chunks_duration_cap():
    from src.data.stock_ibkr import _generate_rth_chunks

    start = datetime(2026, 4, 10, 13, 30, tzinfo=timezone.utc)  # 09:30 ET
    end = datetime(2026, 4, 10, 20, 0, tzinfo=timezone.utc)     # 16:00 ET
    chunks = _generate_rth_chunks(start, end, max_chunk_s=1800)

    # 6.5h / 30min = 13 chunks exactly.
    assert len(chunks) == 13
    for c_start, c_end in chunks:
        assert (c_end - c_start).total_seconds() <= 1800


def test_generate_rth_chunks_empty_window():
    from src.data.stock_ibkr import _generate_rth_chunks

    # Saturday only → no trading hours at all.
    start = datetime(2026, 4, 11, 13, 30, tzinfo=timezone.utc)
    end = datetime(2026, 4, 11, 20, 0, tzinfo=timezone.utc)
    assert _generate_rth_chunks(start, end, max_chunk_s=1800) == []


def _NYSE_TZ():  # helper — keeps import inside test env
    from zoneinfo import ZoneInfo
    return ZoneInfo("America/New_York")


# ── Happy-path round-trip ───────────────────────────────────────────────────


def test_fetch_stock_bars_ibkr_happy_path(ibkr_config):
    from src.data.stock_ibkr import fetch_stock_bars_ibkr

    # One 30-min slice of Friday 09:30–10:00 ET → exactly one chunk.
    start = datetime(2026, 4, 10, 13, 30, tzinfo=timezone.utc)
    end = datetime(2026, 4, 10, 14, 0, tzinfo=timezone.utc)

    def handler(call):
        # Return 5 fake 1-sec bars (timestamps well inside the window).
        base = pd.Timestamp("2026-04-10 13:30:00", tz="UTC")
        return [
            _FakeBar(
                date=(base + pd.Timedelta(seconds=i)).to_pydatetime(),
                o=100.0 + i * 0.01,
                h=100.05 + i * 0.01,
                l=99.95 + i * 0.01,
                c=100.02 + i * 0.01,
                v=1_000,
            )
            for i in range(5)
        ]

    _FakeIB.hist_handler = handler
    df = fetch_stock_bars_ibkr(ibkr_config, start, end)

    assert list(df.columns) == [
        "timestamp", "open", "high", "low", "close", "volume",
    ]
    assert len(df) == 5
    assert df["timestamp"].is_monotonic_increasing
    assert df["timestamp"].dt.tz is not None
    assert (df["close"] > 0).all()


def test_fetch_stock_bars_ibkr_uses_read_only_connect(ibkr_config):
    """The IBKR connect call must pass ``readonly=True``."""
    from src.data.stock_ibkr import fetch_stock_bars_ibkr

    start = datetime(2026, 4, 10, 13, 30, tzinfo=timezone.utc)
    end = datetime(2026, 4, 10, 14, 0, tzinfo=timezone.utc)

    captured: dict = {}

    orig_connect = _FakeIB.connect

    def capture(self, host, port, clientId, timeout, readonly):  # noqa: ARG001
        captured.update(
            {"host": host, "port": port, "clientId": clientId,
             "timeout": timeout, "readonly": readonly}
        )
        orig_connect(self, host, port, clientId, timeout, readonly)

    _FakeIB.connect = capture  # type: ignore[assignment]
    try:
        _FakeIB.hist_handler = lambda _call: [
            _FakeBar(
                date=pd.Timestamp("2026-04-10 13:30:00", tz="UTC").to_pydatetime(),
                o=100.0, h=100.1, l=99.9, c=100.05, v=1_000,
            )
        ]
        fetch_stock_bars_ibkr(ibkr_config, start, end)
    finally:
        _FakeIB.connect = orig_connect  # type: ignore[assignment]

    assert captured["readonly"] is True
    assert captured["clientId"] == 42
    assert captured["port"] == 4001


# ── Retry / failure behaviour ───────────────────────────────────────────────


def test_fetch_chunk_retries_then_succeeds(ibkr_config):
    from src.data.stock_ibkr import fetch_stock_bars_ibkr

    start = datetime(2026, 4, 10, 13, 30, tzinfo=timezone.utc)
    end = datetime(2026, 4, 10, 14, 0, tzinfo=timezone.utc)

    attempts = {"n": 0}

    def handler(call):
        attempts["n"] += 1
        if attempts["n"] < 2:
            raise RuntimeError("simulated pacing violation")
        return [
            _FakeBar(
                date=pd.Timestamp("2026-04-10 13:30:00", tz="UTC").to_pydatetime(),
                o=1.0, h=1.1, l=0.9, c=1.05, v=10,
            )
        ]

    _FakeIB.hist_handler = handler
    df = fetch_stock_bars_ibkr(ibkr_config, start, end)
    assert len(df) == 1
    assert attempts["n"] == 2


def test_fetch_chunk_retries_exhausted(ibkr_config):
    from src.data.stock_ibkr import fetch_stock_bars_ibkr

    start = datetime(2026, 4, 10, 13, 30, tzinfo=timezone.utc)
    end = datetime(2026, 4, 10, 14, 0, tzinfo=timezone.utc)

    def handler(_call):
        raise RuntimeError("always broken")

    _FakeIB.hist_handler = handler
    with pytest.raises(RuntimeError, match="exhausted retries"):
        fetch_stock_bars_ibkr(ibkr_config, start, end)


def test_fetch_empty_response_raises(ibkr_config):
    from src.data.stock_ibkr import fetch_stock_bars_ibkr

    start = datetime(2026, 4, 10, 13, 30, tzinfo=timezone.utc)
    end = datetime(2026, 4, 10, 14, 0, tzinfo=timezone.utc)

    _FakeIB.hist_handler = lambda _call: []
    with pytest.raises(ValueError, match="zero bars"):
        fetch_stock_bars_ibkr(ibkr_config, start, end)


# ── Input validation ────────────────────────────────────────────────────────


def test_tz_naive_input_raises(ibkr_config):
    from src.data.stock_ibkr import fetch_stock_bars_ibkr

    start = datetime(2026, 4, 10, 13, 30)  # tz-naive
    end = datetime(2026, 4, 10, 14, 0, tzinfo=timezone.utc)
    with pytest.raises(ValueError, match="timezone-aware"):
        fetch_stock_bars_ibkr(ibkr_config, start, end)


def test_unsupported_bar_resolution_raises(ibkr_config):
    from src.data.stock_ibkr import fetch_stock_bars_ibkr

    ibkr_config["stock"]["bar_resolution_s"] = 7  # nonsense
    start = datetime(2026, 4, 10, 13, 30, tzinfo=timezone.utc)
    end = datetime(2026, 4, 10, 14, 0, tzinfo=timezone.utc)
    with pytest.raises(ValueError, match="unsupported stock.bar_resolution_s"):
        fetch_stock_bars_ibkr(ibkr_config, start, end)


def test_no_rth_chunks_raises(ibkr_config):
    from src.data.stock_ibkr import fetch_stock_bars_ibkr

    # Saturday only → no RTH chunks.
    start = datetime(2026, 4, 11, 13, 30, tzinfo=timezone.utc)
    end = datetime(2026, 4, 11, 20, 0, tzinfo=timezone.utc)
    with pytest.raises(ValueError, match="No RTH chunks"):
        fetch_stock_bars_ibkr(ibkr_config, start, end)
