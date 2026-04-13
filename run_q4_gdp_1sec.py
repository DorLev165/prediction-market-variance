"""
run_q4_gdp_1sec — Re-run the Q4 2025 GDP experiment at 1-sec / 1-min
resolution via IBKR, now that the RV rewrite is in place.

This is the companion to the degenerate hourly baseline captured in
``outputs/us_gdp_q4_2025_summary_2026-04-11T002010Z.csv``. It delegates
to :func:`src.experiment.run_experiment` — no bespoke feature code
here — so the HARD GUARDRAIL and boundary-minute drops come for free
from the shared pipeline.

Window: 7 trading days ending at the BEA Q4 2025 advance release
(2026-01-29 13:30 UTC), well inside the IBKR 1-sec bar depth wall.

Tickers: CAT, JPM, SPY, FDX — matching the baseline so adj R² values
can be compared directly.
"""

from __future__ import annotations

import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src.experiment import ExperimentConfig, run_experiment
from src.utils.config import load_config

logger = logging.getLogger("run_q4_gdp_1sec")

TICKERS: tuple[str, ...] = ("CAT", "JPM", "SPY", "FDX")
MARKET_ID = "us_gdp_q4_2025"
WINDOW_DAYS = 7

# Baseline adj R² from the degenerate hourly run (for side-by-side print).
BASELINE_ADJ_R2 = {"CAT": 0.064, "JPM": 0.275, "SPY": 0.123, "FDX": 0.375}


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    )
    base_cfg = load_config(Path("config.yaml"))

    rows: list[dict] = []
    for ticker in TICKERS:
        exp = ExperimentConfig(
            market_id=MARKET_ID,
            ticker=ticker,
            window_days=WINDOW_DAYS,
            criterion="adj_r2",
            backtest=True,
            backtest_train_frac=0.80,
        )
        try:
            result, run_dir, _ = run_experiment(exp, base_cfg=base_cfg)
        except Exception as exc:  # noqa: BLE001
            logger.exception("ticker %s failed: %s", ticker, exc)
            rows.append({
                "ticker": ticker,
                "event_id": f"{MARKET_ID}_{ticker.lower()}",
                "status": "FAILED",
                "error": str(exc),
                "baseline_adj_r2": BASELINE_ADJ_R2.get(ticker),
            })
            continue

        spec = result.lag_selection.spec
        diag = result.fit.diagnostics
        rows.append({
            "ticker": ticker,
            "event_id": result.event_id,
            "status": "OK",
            "n_obs": diag.n_obs,
            "k": diag.n_params,
            "p_rv": spec.p, "q_nv": spec.q, "r_h": spec.r, "s_ev": spec.s,
            "r_squared": result.fit.r_squared,
            "adj_r_squared": result.fit.adj_r_squared,
            "baseline_adj_r2": BASELINE_ADJ_R2.get(ticker),
            "aic": result.fit.aic,
            "bic": result.fit.bic,
            "hqic": result.fit.hqic,
            "durbin_watson": diag.durbin_watson,
            "bg_pvalue": diag.breusch_godfrey_p,
            "bp_pvalue": diag.breusch_pagan_p,
            "run_dir": str(run_dir) if run_dir else "",
        })
        logger.info(
            "%s done — spec=(p=%d,q=%d,r=%d,s=%d) n=%d R²=%.4f adjR²=%.4f",
            ticker, spec.p, spec.q, spec.r, spec.s,
            diag.n_obs, result.fit.r_squared, result.fit.adj_r_squared,
        )

    summary = pd.DataFrame(rows)
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H%M%SZ")
    summary_path = Path("outputs") / f"{MARKET_ID}_1sec_summary_{stamp}.csv"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(summary_path, index=False, float_format="%.6g")

    print()
    print("=" * 72)
    print(f"CROSS-TICKER ARDL — Q4 2025 GDP, 1-sec/1-min, {WINDOW_DAYS}d window")
    print("=" * 72)
    print(summary.to_string(index=False))
    print()
    print(f"summary CSV: {summary_path}")
    return 0 if (summary["status"] == "OK").all() else 1


if __name__ == "__main__":
    sys.exit(main())
