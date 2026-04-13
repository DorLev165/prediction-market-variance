"""
IBKR smoke test — verify Gateway connectivity and historical data access.

What this does
--------------
1. Connects to IB Gateway on 127.0.0.1:4001 (Live Gateway default).
2. Qualifies the AAPL contract at SMART routing.
3. Requests 5 minutes of 1-second TRADES bars ending at Friday 2026-04-10
   15:55 ET (known-good trading session, avoids weekend/holiday empties).
4. Prints the last 10 bars plus a count.

Success criterion
-----------------
You see ~300 rows of OHLCV data with non-zero volume. That means:
  - Gateway is reachable
  - API socket is open
  - AAPL is entitled for historical data
  - The whole stack works end-to-end

Failure modes (and what they mean)
----------------------------------
  "TimeoutError" / cannot connect  → Gateway not running, wrong port, or
                                     API socket not actually enabled
  "No security definition found"   → contract qualify failed (unlikely for AAPL)
  "HMDS query returned no data"    → market data subscription missing;
                                     error 162 in Gateway log
  "Historical Market Data Service  → same as above
   error message: ..."
  len(bars) == 0 but no error      → outside trading hours + useRTH=True +
                                     stale data window; change the end date

Run
---
    python scripts\smoke_ibkr.py
"""

from __future__ import annotations

from ib_insync import IB, Stock, util


HOST = "127.0.0.1"
PORT = 4001          # Live Gateway default. Paper Gateway = 4002.
CLIENT_ID = 42       # arbitrary; avoids collision with other tools

# Last known trading session before today (Saturday 2026-04-11).
# 15:55 ET = 5 min before Friday's close → guaranteed active tape.
END_DT = "20260410 15:55:00 US/Eastern"
DURATION = "300 S"   # 5 minutes
BAR_SIZE = "1 secs"
WHAT_TO_SHOW = "TRADES"


def main() -> int:
    ib = IB()
    try:
        print(f"connecting to {HOST}:{PORT} (clientId={CLIENT_ID}, readonly=True)...")
        # readonly=True tells ib_insync to skip reqOpenOrders/reqCompletedOrders
        # on connect. Those are write-class requests, blocked by the Read-Only
        # API setting in Gateway, and irrelevant to historical-data workflows.
        ib.connect(HOST, PORT, clientId=CLIENT_ID, timeout=10, readonly=True)
        print(f"  connected — server version {ib.client.serverVersion()}")

        contract = Stock("AAPL", "SMART", "USD")
        ib.qualifyContracts(contract)
        print(f"  contract qualified: {contract.localSymbol} "
              f"(conId={contract.conId}, primaryExchange={contract.primaryExchange})")

        print(f"requesting {DURATION} of {BAR_SIZE} {WHAT_TO_SHOW} bars "
              f"ending {END_DT}...")
        bars = ib.reqHistoricalData(
            contract,
            endDateTime=END_DT,
            durationStr=DURATION,
            barSizeSetting=BAR_SIZE,
            whatToShow=WHAT_TO_SHOW,
            useRTH=True,
            formatDate=1,
        )

        print(f"  got {len(bars)} bars")
        if not bars:
            print("\n  !! NO BARS RETURNED !!")
            print("  Scroll up in the Gateway window ('Show log' or 'Show API")
            print("  messages' checkboxes) for the underlying error.")
            print("  Most common cause: US equities data subscription not active.")
            return 2

        df = util.df(bars)
        print("\nlast 10 bars:")
        print(df.tail(10).to_string())
        print(f"\nfirst bar: {bars[0].date}")
        print(f"last bar:  {bars[-1].date}")
        print(f"total volume: {df['volume'].sum():,}")
        print("\nSUCCESS — IBKR historical data path is working.")
        return 0

    finally:
        if ib.isConnected():
            ib.disconnect()
            print("disconnected")


if __name__ == "__main__":
    raise SystemExit(main())
