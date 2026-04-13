"""
Run reverse ARDL experiments on the same market × tickers as the forward model.

Market : us_gdp_q3_2025 (7-bin scalar, resolved 2025-10-30)
Tickers: CAT, JPM, SPY, FDX
LHS    : delta_ev (first-differenced expected value)

Produces a summary CSV in outputs/ and logs each run to stdout.
"""

from __future__ import annotations

import csv
import logging
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path

# ── Logging setup ────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    stream=sys.stdout,
    force=True,
)
logger = logging.getLogger("reverse_gdp_runner")

# ── Imports ──────────────────────────────────────────────────────────────────
from src.reverse_experiment import ReverseExperimentConfig, run_reverse_experiment
from src.utils.config import load_config

# ── Configuration ────────────────────────────────────────────────────────────
MARKET_ID = "us_gdp_q1_2026"
TICKERS = ["SPY"]
WINDOW_DAYS = 7
LHS_VARIABLE = "delta_ev"
DT_MODEL_S = 600         # 10-min intervals (N=10 with yfinance 1-min bars)
CRITERION = "bic"
P_MAX = 10
Q_MAX = 10
R_MAX = 10
S_MAX = 10
SE_TYPE = "hac"
BACKTEST = True
BACKTEST_TRAIN_FRAC = 0.80

# ── yfinance fallback ────────────────────────────────────────────────────────
# When IBKR Gateway is not running, fall back to yfinance 1-min bars.
# With dt_model_s=600 (10 min) each interval has ~10 sub-returns → guardrail OK.
# The forward-model guardrail (dt_model_s/dt_stock_s) reads the *forward*
# timeline config (60/60=1), which trips the hard guardrail.  We set the
# allow_degenerate_rv override because the *reverse* model's RV is computed
# at its own interval (600s/60s = 10 bars per bucket — not degenerate).
USE_YFINANCE = True  # flip to False when IBKR Gateway is up


def main() -> None:
    base_cfg = load_config(Path("config.yaml"))

    if USE_YFINANCE:
        logger.info("YFINANCE FALLBACK: provider=yfinance, bar_resolution_s=60, "
                     "dt_model_s=%d (N=%d per bucket)", DT_MODEL_S, DT_MODEL_S // 60)
        base_cfg["stock"]["provider"] = "yfinance"
        base_cfg["stock"]["bar_resolution_s"] = 60
        base_cfg["timeline"]["dt_stock_s"] = 60
        base_cfg["timeline"]["dt_model_s"] = 60
        base_cfg["timeline"]["allow_degenerate_rv"] = True
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H%M%SZ")
    summary_path = Path("outputs") / f"reverse_gdp_summary_{timestamp}.csv"
    summary_path.parent.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []

    for ticker in TICKERS:
        logger.info("=" * 72)
        logger.info("REVERSE: %s × %s", MARKET_ID, ticker)
        logger.info("=" * 72)

        try:
            exp = ReverseExperimentConfig(
                market_id=MARKET_ID,
                ticker=ticker,
                window_days=WINDOW_DAYS,
                lhs_variable=LHS_VARIABLE,
                dt_model_s=DT_MODEL_S,
                criterion=CRITERION,
                p_max=P_MAX,
                q_max=Q_MAX,
                r_max=R_MAX,
                s_max=S_MAX,
                se_type=SE_TYPE,
                backtest=BACKTEST,
                backtest_train_frac=BACKTEST_TRAIN_FRAC,
                write_report_files=False,
            )

            fit, lag_result, wald, backtest = run_reverse_experiment(
                exp, base_cfg=base_cfg,
            )

            spec = fit.spec
            diag = fit.diagnostics
            row = {
                "market": MARKET_ID,
                "ticker": ticker,
                "status": "OK",
                "lhs": LHS_VARIABLE,
                "interval_s": DT_MODEL_S,
                "n_obs": diag.n_obs,
                "spec": f"({spec.p},{spec.q},{spec.r},{spec.s})",
                "r_squared": round(fit.r_squared, 6),
                "adj_r_squared": round(fit.adj_r_squared, 6),
                "aic": round(fit.aic, 2),
                "bic": round(fit.bic, 2),
                "dw": round(diag.durbin_watson, 4),
                "bg_pvalue": round(diag.breusch_godfrey_p, 6),
                "bp_pvalue": round(diag.breusch_pagan_p, 6),
                "wald_F": round(wald["F_stat"], 4),
                "wald_p": round(wald["F_pvalue"], 6),
                "n_restrictions": wald["n_restrictions"],
            }

            if backtest is not None:
                row.update({
                    "r2_oos": round(backtest.r2_oos, 6),
                    "r2_vs_naive": round(backtest.r2_vs_naive, 6),
                    "dir_acc": round(backtest.direction_accuracy, 4),
                    "n_train": backtest.n_train,
                    "n_test": backtest.n_test,
                })

            # Print coefficient summary
            logger.info("\n%s", fit.summary_frame().to_string())
            logger.info(
                "Wald F=%.4f  p=%.6f  (%d restrictions)",
                wald["F_stat"], wald["F_pvalue"], wald["n_restrictions"],
            )
            if backtest:
                logger.info(
                    "Backtest: R²_oos=%.4f  R²_vs_naive=%.4f  dir_acc=%.2f%%",
                    backtest.r2_oos, backtest.r2_vs_naive,
                    100 * backtest.direction_accuracy,
                )

        except Exception as exc:  # noqa: BLE001
            tb = traceback.format_exc()
            logger.error("FAILED %s:\n%s", ticker, tb)
            row = {
                "market": MARKET_ID,
                "ticker": ticker,
                "status": f"FAILED: {exc}",
            }

        rows.append(row)

    # ── Write summary CSV ────────────────────────────────────────────────────
    if rows:
        all_keys = list(dict.fromkeys(k for r in rows for k in r.keys()))
        with open(summary_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=all_keys)
            writer.writeheader()
            writer.writerows(rows)
        logger.info("Summary written to %s", summary_path)

    # ── Print comparison table ───────────────────────────────────────────────
    logger.info("\n" + "=" * 72)
    logger.info("REVERSE ARDL SUMMARY — %s", MARKET_ID)
    logger.info("=" * 72)
    hdr = f"{'Ticker':<6} {'Status':<8} {'Spec':<16} {'n':>5} {'R²':>8} {'adjR²':>8} {'Wald F':>8} {'Wald p':>10} {'R²oos':>8}"
    logger.info(hdr)
    logger.info("-" * len(hdr))
    for r in rows:
        if r.get("status") == "OK":
            logger.info(
                f"{r['ticker']:<6} {'OK':<8} {r['spec']:<16} "
                f"{r['n_obs']:>5} {r['r_squared']:>8.4f} {r['adj_r_squared']:>8.4f} "
                f"{r['wald_F']:>8.4f} {r['wald_p']:>10.6f} "
                f"{r.get('r2_oos', float('nan')):>8.4f}"
            )
        else:
            logger.info(f"{r['ticker']:<6} FAILED")


if __name__ == "__main__":
    main()
