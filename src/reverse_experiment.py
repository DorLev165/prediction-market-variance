"""
reverse_experiment — Reverse ARDL experiment runner.

Predicts Polymarket probability movements (ΔEV, ΔH, or EV in levels)
from stock-side regressors (RV, signed return, absolute return).

Uses the same data-fetch pipeline as the forward model (via
:func:`experiment.build_features`), then re-aggregates stock bars at
the reverse model's configurable interval (default 180 s = 3 min) and
first-differences the Polymarket LHS.
"""

from __future__ import annotations

import copy
import functools
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import statsmodels.api as sm

from src.backtest import BacktestResult, run_backtest
from src.data.stock import fetch_stock_bars
from src.experiment import (
    _check_rv_sample_size_guardrail,
    build_features,
    make_ticker_cfg,
)
from src.features.polymarket_lhs import LHSVariable, compute_polymarket_lhs
from src.features.stock_features import (
    compute_interval_abs_return,
    compute_interval_log_return,
    compute_interval_rv,
)
from src.markets import Market, get as get_market
from src.model.ardl import SEType
from src.model.lag_select import Criterion
from src.model.reverse.design_matrix import build_reverse_design_matrix
from src.model.reverse.fit import ReverseFitResult, fit_reverse_ardl
from src.model.reverse.lag_select import (
    ReverseLagBounds,
    ReverseLagSelectionResult,
    select_reverse_lags,
)
from src.model.reverse.spec import ReverseARDLSpec
from src.utils.config import load_config

logger = logging.getLogger(__name__)


# ── Config ─────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class ReverseExperimentConfig:
    """All knobs for one reverse ARDL run."""

    market_id: str
    ticker: str
    window_days: int = 7
    lhs_variable: LHSVariable = "delta_ev"
    dt_model_s: int = 180  # reverse model interval (default 3 min)
    criterion: Criterion = "bic"
    p_max: int = 10  # delta_lhs
    q_max: int = 10  # realized_var
    r_max: int = 10  # log_return
    s_max: int = 10  # abs_return
    se_type: SEType = "hac"
    backtest: bool = False
    backtest_train_frac: float = 0.8
    write_report_files: bool = True


# ── Feature assembly ───────────────────────────────────────────────────────


def build_reverse_features(
    cfg: dict,
    market: Market,
    ticker: str,
    window_days: int,
    lhs_variable: LHSVariable,
    dt_model_s: int = 180,
) -> pd.DataFrame:
    """Assemble the reverse-model feature frame.

    Steps:
        1. Fetch 1-sec bars once.
        2. Call ``build_features`` (forward pipeline) with the pre-fetched
           bars to get EV / Entropy at 1-min resolution.
        3. Resample EV / Entropy to the reverse model's interval using
           last-observation-per-interval.
        4. Aggregate 1-sec bars into RV / log_return / abs_return at the
           reverse interval.
        5. Compute the LHS via ``compute_polymarket_lhs``.
        6. Align, drop NaN, return.

    Args:
        cfg: Resolved config dict.
        market: Market metadata.
        ticker: Stock ticker.
        window_days: Observation window width in calendar days.
        lhs_variable: Which LHS to produce.
        dt_model_s: Reverse model interval in seconds.

    Returns:
        DataFrame with columns ``[<lhs_column>, realized_var, log_return,
        abs_return]``, indexed by interval right-edges (UTC).
    """
    # ── 1. Fetch bars once ────────────────────────────────────────────────
    now = pd.Timestamp.now(tz="UTC")
    window_end = min(market.announcement_utc, now)
    window_start = window_end - pd.Timedelta(days=window_days)

    bars = fetch_stock_bars(
        cfg,
        window_start.to_pydatetime(),
        window_end.to_pydatetime(),
    )
    if bars is None or bars.empty:
        raise RuntimeError(
            f"stock provider returned no bars for {ticker} in "
            f"[{window_start}, {window_end}]"
        )

    # ── 2. Forward features (at 1-min) for Polymarket-side columns ────────
    forward_features = build_features(
        cfg, market, ticker, window_days, bars=bars,
    )

    # ── 3. Resample Polymarket columns to reverse interval ────────────────
    freq = f"{dt_model_s}s"
    ev_resampled = (
        forward_features["expected_value"]
        .resample(freq, closed="right", label="right")
        .last()
        .dropna()
    )
    entropy_resampled = (
        forward_features["entropy"]
        .resample(freq, closed="right", label="right")
        .last()
        .dropna()
    )
    pm_resampled = pd.DataFrame({
        "expected_value": ev_resampled,
        "entropy": entropy_resampled,
    })

    # ── 4. Stock features at reverse interval ─────────────────────────────
    rv = compute_interval_rv(bars, interval_s=dt_model_s)
    log_ret = compute_interval_log_return(bars, interval_s=dt_model_s)
    abs_ret = compute_interval_abs_return(log_ret)

    # ── 5. Compute LHS ───────────────────────────────────────────────────
    lhs = compute_polymarket_lhs(pm_resampled, lhs_variable)

    # ── 6. Align on the reverse interval grid ────────────────────────────
    combined = pd.DataFrame({
        lhs_variable: lhs,
        "realized_var": rv,
        "log_return": log_ret,
        "abs_return": abs_ret,
    })

    n_before = len(combined)
    combined_clean = combined.dropna()
    n_dropped = n_before - len(combined_clean)
    if n_dropped > 0:
        logger.info(
            "reverse features: dropped %d/%d rows with NaN during alignment",
            n_dropped, n_before,
        )

    if len(combined_clean) < 20:
        raise RuntimeError(
            f"too few reverse-feature rows for {ticker}: "
            f"got {len(combined_clean)} (need >= 20). "
            f"Widen window_days or check the data providers."
        )

    # Zero-inflation report.
    if lhs_variable.startswith("delta_"):
        n_zero = int((combined_clean[lhs_variable] == 0).sum())
        n_total = len(combined_clean)
        zero_pct = 100.0 * n_zero / max(n_total, 1)
        if zero_pct > 50:
            logger.warning(
                "ZERO-INFLATION WARNING: %.1f%% of %s observations are "
                "exactly zero (%d/%d). OLS may understate the effect of "
                "stock regressors. Consider coarser intervals or filtering "
                "to trade-only intervals.",
                zero_pct, lhs_variable, n_zero, n_total,
            )
        else:
            logger.info(
                "reverse LHS zero-inflation: %.1f%% (%d/%d zeros)",
                zero_pct, n_zero, n_total,
            )

    # Boundary compression check (binary markets).
    if lhs_variable in ("delta_ev", "ev_level"):
        ev_col = pm_resampled["expected_value"].reindex(combined_clean.index)
        ev_valid = ev_col.dropna()
        if len(ev_valid) > 0:
            near_boundary = ((ev_valid < 0.01) | (ev_valid > 0.99)).sum()
            boundary_pct = 100.0 * near_boundary / len(ev_valid)
            if boundary_pct > 20:
                logger.warning(
                    "BOUNDARY COMPRESSION: %.1f%% of EV observations are "
                    "within 0.01 of 0 or 1 — ΔEV will be mechanically "
                    "compressed near the boundary.",
                    boundary_pct,
                )

    logger.info(
        "reverse feature frame for %s × %s: shape=%s interval=%ds "
        "[%s → %s]",
        ticker, market.id, combined_clean.shape, dt_model_s,
        combined_clean.index[0], combined_clean.index[-1],
    )
    return combined_clean


# ── Wald test ──────────────────────────────────────────────────────────────


def wald_test_stock_regressors(
    features: pd.DataFrame,
    spec: ReverseARDLSpec,
    *,
    lhs_column: str = "delta_ev",
    se_type: SEType = "hac",
) -> dict:
    """Test joint significance of all stock-side regressors.

    Tests H0: all realized_var, log_return, and abs_return coefficients
    are jointly zero (excluding the AR delta_lhs lags and the constant).
    This is the Granger-causality test for the reverse direction.

    Returns:
        ``{"F_stat": float, "F_pvalue": float, "n_restrictions": int}``
    """
    y, X, _ = build_reverse_design_matrix(
        features, spec, lhs_column=lhs_column,
    )

    from src.model.ardl import _newey_west_maxlags

    if se_type == "hac":
        ml = _newey_west_maxlags(len(y))
        model = sm.OLS(y, X).fit(
            cov_type="HAC",
            cov_kwds={"maxlags": ml, "use_correction": True},
        )
    elif se_type == "hc3":
        model = sm.OLS(y, X).fit(cov_type="HC3")
    else:
        model = sm.OLS(y, X).fit()

    # Identify stock-side regressor indices (not const, not delta_lhs).
    stock_indices = [
        i for i, name in enumerate(X.columns)
        if not name.startswith("delta_lhs") and name != "const"
    ]

    if not stock_indices:
        return {"F_stat": float("nan"), "F_pvalue": float("nan"), "n_restrictions": 0}

    R = np.zeros((len(stock_indices), len(X.columns)))
    for row, col in enumerate(stock_indices):
        R[row, col] = 1.0

    wald = model.f_test(R)
    return {
        "F_stat": float(wald.fvalue),
        "F_pvalue": float(wald.pvalue),
        "n_restrictions": len(stock_indices),
    }


# ── Main entry point ──────────────────────────────────────────────────────


def run_reverse_experiment(
    exp: ReverseExperimentConfig,
    base_cfg: dict | None = None,
) -> tuple[ReverseFitResult, ReverseLagSelectionResult, dict, BacktestResult | None]:
    """Run one full reverse ARDL experiment for one market × one ticker.

    Returns ``(fit, lag_result, wald, backtest)``:
        * ``fit`` — the :class:`ReverseFitResult` from the in-sample fit.
        * ``lag_result`` — the :class:`ReverseLagSelectionResult`.
        * ``wald`` — Wald test dict for stock-regressor joint significance.
        * ``backtest`` — a :class:`BacktestResult` if ``exp.backtest``
          is True, else ``None``.
    """
    if base_cfg is None:
        base_cfg = load_config(Path("config.yaml"))

    market = get_market(exp.market_id)
    cfg = make_ticker_cfg(base_cfg, market, exp.ticker, exp.criterion)

    logger.info("=" * 72)
    logger.info(
        "REVERSE experiment: market=%s ticker=%s window=%dd "
        "lhs=%s interval=%ds criterion=%s",
        market.id, exp.ticker, exp.window_days,
        exp.lhs_variable, exp.dt_model_s, exp.criterion,
    )
    logger.info("=" * 72)

    # ── Hard guardrail (stock-side RV still uses 1-sec bars) ──────────────
    _check_rv_sample_size_guardrail(cfg)

    # ── Features ──────────────────────────────────────────────────────────
    features = build_reverse_features(
        cfg, market, exp.ticker, exp.window_days,
        lhs_variable=exp.lhs_variable,
        dt_model_s=exp.dt_model_s,
    )

    # ── Near-zero LHS variance guardrail ──────────────────────────────────
    lhs_std = float(features[exp.lhs_variable].std())
    if lhs_std < 1e-8:
        raise ValueError(
            f"LHS variance too low: std({exp.lhs_variable}) = {lhs_std:.2e}. "
            f"The Polymarket market barely moved during this window."
        )

    # ── Lag selection ─────────────────────────────────────────────────────
    bounds = ReverseLagBounds(
        p_max=exp.p_max, q_max=exp.q_max,
        r_max=exp.r_max, s_max=exp.s_max,
    )
    lag_result = select_reverse_lags(
        features, bounds,
        criterion=exp.criterion,
        lhs_column=exp.lhs_variable,
    )
    logger.info(
        "reverse lag selection: %s %s=%.4f",
        lag_result.spec.as_tuple(),
        lag_result.criterion,
        lag_result.criterion_value,
    )

    # ── Fit with robust SEs ───────────────────────────────────────────────
    fit = fit_reverse_ardl(
        features,
        lag_result.spec,
        se_type=exp.se_type,
        lhs_column=exp.lhs_variable,
    )
    logger.info(
        "reverse fit: n=%d k=%d R²=%.4f adjR²=%.4f DW=%.3f",
        fit.diagnostics.n_obs, fit.diagnostics.n_params,
        fit.r_squared, fit.adj_r_squared,
        fit.diagnostics.durbin_watson,
    )

    # ── Wald test ─────────────────────────────────────────────────────────
    wald = wald_test_stock_regressors(
        features, lag_result.spec,
        lhs_column=exp.lhs_variable,
        se_type=exp.se_type,
    )
    logger.info(
        "Wald test (stock regressors joint): F=%.4f p=%.4f "
        "(%d restrictions)",
        wald["F_stat"], wald["F_pvalue"], wald["n_restrictions"],
    )

    # ── Optional backtest ─────────────────────────────────────────────────
    backtest_result: BacktestResult | None = None
    if exp.backtest:
        try:
            dm_fn = functools.partial(
                build_reverse_design_matrix,
                lhs_column=exp.lhs_variable,
            )
            backtest_result = run_backtest(
                features,
                lag_result.spec,
                train_frac=exp.backtest_train_frac,
                lhs_transform="none",
                design_matrix_fn=dm_fn,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("reverse backtest failed for %s: %s", exp.ticker, exc)

    return fit, lag_result, wald, backtest_result
