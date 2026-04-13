"""
run_gdp_multi — Run ARDL experiments on multiple GDP Polymarket markets.

Markets:
  - us_gdp_q3_2025  (Q3 2025, announced 2025-10-30, resolved >=3.5%)
  - us_gdp_annual_2025 (full-year 2025, announced 2026-01-29, resolved 2.0-2.5%)

Tickers: CAT, JPM, SPY, FDX (same as Q4 baseline for comparability).
"""

from __future__ import annotations

import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

from src.experiment import ExperimentConfig, run_experiment
from src.model.ardl import build_design_matrix
from src.model.lag_select import ARDLSpec
from src.utils.config import load_config

logger = logging.getLogger("run_gdp_multi")

TICKERS = ("CAT", "JPM", "SPY", "FDX")
MARKETS = ("us_gdp_q3_2025", "us_gdp_annual_2025")
WINDOW_DAYS = 7


def wald_test_polymarket(features: pd.DataFrame, spec: ARDLSpec) -> dict:
    """Run Wald F-test for joint significance of all Polymarket regressors."""
    y, X, _ = build_design_matrix(features, spec, lhs_transform="log1p")
    model = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": int(len(y) ** (1/3))})

    pm_indices = [i for i, name in enumerate(X.columns)
                  if not name.startswith("realized_var") and name != "const"]
    pm_names = [X.columns[i] for i in pm_indices]

    R = np.zeros((len(pm_indices), len(X.columns)))
    for row, col in enumerate(pm_indices):
        R[row, col] = 1.0

    wald = model.f_test(R)
    return {
        "n_pm_regressors": len(pm_indices),
        "pm_regressors": ", ".join(pm_names),
        "F_stat": float(wald.fvalue),
        "F_pvalue": float(wald.pvalue),
    }


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    )
    base_cfg = load_config(Path("config.yaml"))

    all_rows: list[dict] = []

    for market_id in MARKETS:
        logger.info("=" * 72)
        logger.info("MARKET: %s", market_id)
        logger.info("=" * 72)

        for ticker in TICKERS:
            exp = ExperimentConfig(
                market_id=market_id,
                ticker=ticker,
                window_days=WINDOW_DAYS,
                criterion="adj_r2",
                backtest=True,
                backtest_train_frac=0.80,
            )
            try:
                result, run_dir, bt = run_experiment(exp, base_cfg=base_cfg)
            except Exception as exc:
                logger.exception("%s / %s failed: %s", market_id, ticker, exc)
                all_rows.append({
                    "market": market_id, "ticker": ticker,
                    "status": "FAILED", "error": str(exc),
                })
                continue

            spec = result.lag_selection.spec
            diag = result.fit.diagnostics

            # Wald test
            feat_path = Path(run_dir) / "features.csv" if run_dir else None
            wald = {}
            if feat_path and feat_path.exists():
                features = pd.read_csv(feat_path, index_col=0, parse_dates=True)
                wald = wald_test_polymarket(features, spec)

            row = {
                "market": market_id,
                "ticker": ticker,
                "status": "OK",
                "n_obs": diag.n_obs,
                "spec": spec.as_tuple(),
                "r_squared": result.fit.r_squared,
                "adj_r_squared": result.fit.adj_r_squared,
                "bg_pvalue": diag.breusch_godfrey_p,
                "bp_pvalue": diag.breusch_pagan_p,
                "dw": diag.durbin_watson,
            }
            if bt is not None:
                row.update({
                    "r2_oos": bt.r2_oos,
                    "r2_vs_naive": bt.r2_vs_naive,
                    "dir_acc": bt.direction_accuracy,
                })
            row.update(wald)
            row["run_dir"] = str(run_dir) if run_dir else ""
            all_rows.append(row)

            sig = ""
            pv = wald.get("F_pvalue", 1.0)
            if pv < 0.001: sig = "***"
            elif pv < 0.01: sig = "**"
            elif pv < 0.05: sig = "*"
            elif pv < 0.10: sig = "."

            logger.info(
                "%s/%s done — spec=%s n=%d adjR²=%.4f | Wald F=%.3f p=%.4f %s",
                market_id, ticker, spec.as_tuple(), diag.n_obs,
                result.fit.adj_r_squared,
                wald.get("F_stat", 0), pv, sig,
            )

    summary = pd.DataFrame(all_rows)
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H%M%SZ")
    summary_path = Path("outputs") / f"gdp_multi_summary_{stamp}.csv"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(summary_path, index=False, float_format="%.6g")

    print()
    print("=" * 80)
    print("CROSS-MARKET ARDL RESULTS + WALD TEST (Polymarket joint significance)")
    print("=" * 80)
    cols = ["market", "ticker", "n_obs", "spec", "adj_r_squared",
            "r2_oos", "r2_vs_naive", "n_pm_regressors", "F_stat", "F_pvalue"]
    display_cols = [c for c in cols if c in summary.columns]
    print(summary[display_cols].to_string(index=False))
    print()
    print(f"summary CSV: {summary_path}")
    return 0 if (summary["status"] == "OK").all() else 1


if __name__ == "__main__":
    sys.exit(main())
