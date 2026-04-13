"""
run_q4_gdp_experiment — ARDL on the *resolved* US GDP Q4 2025 Polymarket
market over the final 7 days before the BEA advance-estimate release.

Why a separate driver
---------------------
Two constraints knock out the existing pipeline path:

1. **yfinance 1-minute bars only go back ~7 days.** The Q4 2025 GDP advance
   estimate was released by the BEA on **2026-01-29 at 13:30 UTC**, ~70 days
   ago. We have to use **1-hour** bars (yfinance allows ~720 days back) and
   resampling those to a finer model interval is impossible.

2. **The ``TimeGrid`` partitions wallclock uniformly.** A 7-day, 1-hour
   wallclock grid is ~75% non-trading hours, but ``ardl.build_design_matrix``
   forbids interior NaN rows (D-022). The fix is to abandon the wallclock
   grid and index the feature frame by **trading-hour bar timestamps only**
   — the trading-time axis is naturally contiguous, so the ARDL fit sees
   no interior NaNs.

What this driver does
---------------------
1. Pulls **hourly** price bars from yfinance (interval="1h") for the 7
   trading days ending at the BEA release time.
2. Pulls each of the 7 Polymarket bin Yes-token histories from the CLOB
   (the same private helper the production polymarket client uses).
3. For each trading-hour bar timestamp, asof-merges the most-recent bin
   probabilities, then renormalises onto the simplex.
4. Computes the four features inline (so we never need a TimeGrid):
       realized_var = log_return²            (single-bar realised variance)
       news_var     = Σ p_i [(x_i - μ)² + (b - a)² / 12]
       entropy      = -Σ p_i ln p_i
       expected_value = μ = Σ p_i x_i
5. Fits the ARDL via :func:`select_lags` (criterion = adj_r2) +
   :func:`fit_ardl` directly — no ``run_pipeline``, no ``TimeGrid``.
6. Wraps the result in a :class:`PipelineResult` (with a ``SimpleNamespace``
   grid stub: ``write_report`` only reads four scalar attributes from
   ``grid``, never the ``right_edges``) and hands it to ``write_report``.
7. Writes one consolidated cross-ticker summary CSV.

Final-week hypothesis
---------------------
Prior runs (Q1 2026 market, dev-mode 7-day sliding window) found ~zero
Polymarket effect on CAT/JPM/SPY hourly RV — only FedEx had a significant
contemporaneous EV coefficient. This run picks the *resolved* market and
the final week before the print, hypothesising that proximity to the
announcement amplifies any GDP-implied signal in stock volatility.
"""

from __future__ import annotations

import copy
import logging
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import httpx
import numpy as np
import pandas as pd

from src.data.polymarket import _fetch_single_token_history, _history_to_frame
from src.data.stock import compute_log_returns
from src.model.ardl import fit_ardl
from src.model.lag_select import LagBounds, select_lags
from src.pipeline import PipelineResult
from src.report import write_report
from src.utils.config import load_config

logger = logging.getLogger("run_q4_gdp_experiment")


# ── Q4 2025 GDP market specification ────────────────────────────────────────
# Sourced live from gamma-api.polymarket.com on 2026-04-10. Bin labels and
# Yes-token IDs are taken verbatim from the resolved Polymarket event
# `us-gdp-growth-in-q4-2025`. Resolved bin (per outcomePrices): 1.0–1.5%.

@dataclass(frozen=True)
class GdpBin:
    label: str
    edge_lo: float
    edge_hi: float
    yes_token: str


GDP_BINS: tuple[GdpBin, ...] = (
    GdpBin("<1.0%",   0.5, 1.0,
           "108109840601795668533298198209526209639420920608144596056834106701952879117953"),
    GdpBin("1.0-1.5%", 1.0, 1.5,
           "30562286811855700035900993712827264386249573536460884445334907437246451703247"),
    GdpBin("1.5-2.0%", 1.5, 2.0,
           "1041038790334709164776836936604244352070959549679439959110908925224906154504"),
    GdpBin("2.0-2.5%", 2.0, 2.5,
           "109904554056935272169730378752283666222957145423330594737040772648673696893983"),
    GdpBin("2.5-3.0%", 2.5, 3.0,
           "60265216351447494075409855233645057033695673889295492647790321229267332701037"),
    GdpBin("3.0-3.5%", 3.0, 3.5,
           "108257272430122135280419956220074999273962996588297256824541952787168506122134"),
    GdpBin(">=3.5%",   3.5, 4.0,
           "54680412531366307006412039119846609057746833459452699789103723102102621060411"),
)

GDP_EVENT_ID_PREFIX = "us_gdp_q4_2025"
GDP_DESCRIPTION = "US GDP growth in Q4 2025 (Polymarket 7-bin, resolved)"
# BEA Q4 2025 advance estimate release: 2026-01-29 08:30 ET = 13:30 UTC.
# Resolved bin: [1.0%, 1.5%]  (per gamma outcomePrices on 2026-04-10).
ANNOUNCEMENT_UTC = pd.Timestamp("2026-01-29T13:30:00Z")
WINDOW_DAYS = 7

TICKERS: tuple[str, ...] = ("CAT", "JPM", "SPY", "FDX")


# ── yfinance hourly fetcher ─────────────────────────────────────────────────


def fetch_hourly_bars(ticker: str, start: datetime, end: datetime) -> pd.DataFrame:
    """Fetch 1-hour OHLCV bars from yfinance for ``[start, end]``.

    Returns a DataFrame with columns ``[timestamp, open, high, low, close, volume]``.
    Timestamps are UTC tz-aware. Yahoo only returns trading-hour bars
    (09:30–16:00 ET on weekdays), so the result is naturally non-uniform
    in wallclock — exactly what we want.
    """
    import yfinance

    yf_ticker = yfinance.Ticker(ticker)
    raw = yf_ticker.history(
        start=start,
        end=end,
        interval="1h",
        auto_adjust=False,
        prepost=False,
        actions=False,
    )
    if raw is None or raw.empty:
        raise RuntimeError(f"yfinance returned no 1h bars for {ticker} in [{start}, {end}]")

    df = raw.copy()
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
    else:
        df.index = df.index.tz_convert("UTC")
    df = df.reset_index()
    time_col = next(
        (c for c in df.columns if c in ("Datetime", "Date", "index", "timestamp")), None,
    )
    if time_col is None:
        raise ValueError(f"yfinance frame has no time column: {list(df.columns)}")
    df = df.rename(columns={
        time_col: "timestamp",
        "Open": "open", "High": "high", "Low": "low",
        "Close": "close", "Volume": "volume",
    })
    keep = ["timestamp", "open", "high", "low", "close", "volume"]
    df = df[keep].sort_values("timestamp").reset_index(drop=True)
    # yfinance occasionally injects an end-of-day partial bar duplicating the close;
    # de-duplicate by timestamp to be safe.
    df = df.drop_duplicates(subset=["timestamp"]).reset_index(drop=True)
    logger.info("yfinance 1h: %s → %d bars [%s, %s]",
                ticker, len(df), df["timestamp"].iloc[0], df["timestamp"].iloc[-1])
    return df


# ── Polymarket multi-bin fetcher ────────────────────────────────────────────


def fetch_bin_probs_wide(
    cfg: dict, start_ts: int, end_ts: int, bins: tuple[GdpBin, ...] = GDP_BINS,
) -> pd.DataFrame:
    """Fetch each bin's Yes-price history and return a wide DataFrame."""
    pm = cfg["polymarket"]
    base_url = pm["base_url"]
    timeout = float(pm.get("request_timeout_s", 10.0))
    max_retries = int(pm.get("max_retries", 3))
    backoff = float(pm.get("retry_backoff_s", 2.0))
    # 60 minutes is the natural fidelity for an hourly model.
    fidelity = 60

    series_per_bin: list[pd.Series] = []
    with httpx.Client(base_url=base_url, timeout=timeout) as client:
        for b in bins:
            history = _fetch_single_token_history(
                client,
                token_id=b.yes_token,
                start_ts=start_ts,
                end_ts=end_ts,
                interval=None,
                fidelity=fidelity,
                max_retries=max_retries,
                backoff_s=backoff,
            )
            df = _history_to_frame(history, col_name=b.label)
            if df.empty:
                series_per_bin.append(
                    pd.Series(name=b.label, dtype="float64",
                              index=pd.DatetimeIndex([], tz="UTC", name="timestamp"))
                )
            else:
                series_per_bin.append(df.set_index("timestamp")[b.label])
            logger.info("Polymarket bin %-9s: %4d points", b.label, len(df))

    wide = pd.concat(series_per_bin, axis=1).sort_index()
    wide = wide.ffill().dropna(how="all")
    return wide


def asof_merge_probs_to_bars(
    bars_index: pd.DatetimeIndex, bin_wide: pd.DataFrame, bin_labels: list[str],
) -> pd.DataFrame:
    """For each bar timestamp, take the most recent bin probabilities.

    Uses ``pd.merge_asof`` (backward direction): each bar gets the latest
    Polymarket tick whose timestamp is ``≤`` the bar timestamp.
    """
    left = pd.DataFrame({"timestamp": bars_index})
    right = bin_wide.reset_index().rename(columns={"index": "timestamp"})
    if "timestamp" not in right.columns:
        right = right.rename(columns={right.columns[0]: "timestamp"})
    right = right.sort_values("timestamp")
    merged = pd.merge_asof(
        left.sort_values("timestamp"),
        right,
        on="timestamp",
        direction="backward",
    )
    merged = merged.set_index("timestamp")
    return merged[bin_labels]


def renormalise_rowwise(probs: pd.DataFrame, bin_labels: list[str]) -> pd.DataFrame:
    out = probs.copy()
    mat = out[bin_labels].to_numpy(dtype=float)
    row_sum = np.nansum(mat, axis=1, keepdims=True)
    valid = (row_sum.squeeze() > 0)
    safe = np.where(row_sum > 0, row_sum, 1.0)
    normed = mat / safe
    normed[~valid] = np.nan
    out[bin_labels] = normed
    return out


# ── Inline feature math (no TimeGrid required) ──────────────────────────────


def news_var_bin_corrected(probs: np.ndarray, bin_edges: np.ndarray) -> np.ndarray:
    """Σ p_i [(x_i - μ)² + (b_i - a_i)² / 12]; rows with any NaN → NaN."""
    midpoints = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    widths = bin_edges[1:] - bin_edges[:-1]
    within_per_bin = (widths * widths) / 12.0
    row_has_nan = np.any(np.isnan(probs), axis=1)
    safe = np.where(np.isnan(probs), 0.0, probs)
    mu = safe @ midpoints
    between = np.sum(safe * (midpoints[None, :] - mu[:, None]) ** 2, axis=1)
    within = safe @ within_per_bin
    out = between + within
    out[row_has_nan] = np.nan
    return out


def entropy_natural(probs: np.ndarray, p_floor: float = 1e-10) -> np.ndarray:
    """-Σ p_i ln p_i with a floor to avoid log(0)."""
    row_has_nan = np.any(np.isnan(probs), axis=1)
    clipped = np.clip(np.where(np.isnan(probs), 1.0, probs), p_floor, 1.0)
    h = -np.sum(clipped * np.log(clipped), axis=1)
    h[row_has_nan] = np.nan
    return h


def expected_value_bin(probs: np.ndarray, bin_edges: np.ndarray) -> np.ndarray:
    """μ = Σ p_i x_i with x_i = (a_i + b_i)/2."""
    midpoints = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    row_has_nan = np.any(np.isnan(probs), axis=1)
    safe = np.where(np.isnan(probs), 0.0, probs)
    ev = safe @ midpoints
    ev[row_has_nan] = np.nan
    return ev


# ── Per-ticker driver ───────────────────────────────────────────────────────


def make_ticker_cfg(base_cfg: dict, ticker: str) -> dict:
    cfg = copy.deepcopy(base_cfg)
    event_id = f"{GDP_EVENT_ID_PREFIX}_{ticker.lower()}"
    cfg["active_event_id"] = event_id
    cfg["active_event"] = {
        "event_id": event_id,
        "ticker": ticker,
        "description": f"{ticker} vs {GDP_DESCRIPTION}",
        "announcement_time": ANNOUNCEMENT_UTC.isoformat(),
        "market_type": "scalar",
    }
    cfg["stock"]["ticker"] = ticker
    cfg["features"]["news_var"]["variance_method"] = "bin_corrected"
    cfg["model"]["lag_selection_criterion"] = "adj_r2"
    return cfg


def build_features_q4(cfg: dict, ticker: str) -> tuple[pd.DataFrame, pd.DatetimeIndex]:
    """Assemble the four-column ARDL feature frame in *trading-time*."""
    bin_labels = [b.label for b in GDP_BINS]
    bin_edges = np.array([GDP_BINS[0].edge_lo] + [b.edge_hi for b in GDP_BINS], dtype=float)

    window_end = ANNOUNCEMENT_UTC
    window_start = window_end - pd.Timedelta(days=WINDOW_DAYS)

    # ── Stock side: hourly bars → log returns indexed by later-bar ts ──
    bars = fetch_hourly_bars(
        ticker, window_start.to_pydatetime(), window_end.to_pydatetime(),
    )
    log_ret = compute_log_returns(bars)
    if len(log_ret) < 20:
        raise RuntimeError(
            f"too few hourly returns for {ticker}: {len(log_ret)} (need ≥20)"
        )
    realized_var = (log_ret ** 2).rename("realized_var")

    # ── Polymarket side: 7 bin histories → asof-merge onto return timestamps ──
    start_ts = int(window_start.timestamp())
    end_ts = int(window_end.timestamp())
    bin_wide = fetch_bin_probs_wide(cfg, start_ts, end_ts)
    if bin_wide.empty:
        raise RuntimeError("Polymarket returned zero rows for every Q4 bin")
    aligned = asof_merge_probs_to_bars(log_ret.index, bin_wide, bin_labels)
    aligned = renormalise_rowwise(aligned, bin_labels)
    probs_mat = aligned.to_numpy(dtype=float)

    nv = pd.Series(news_var_bin_corrected(probs_mat, bin_edges),
                   index=log_ret.index, name="news_var")
    h = pd.Series(entropy_natural(probs_mat), index=log_ret.index, name="entropy")
    ev = pd.Series(expected_value_bin(probs_mat, bin_edges),
                   index=log_ret.index, name="expected_value")

    features = pd.DataFrame({
        "realized_var": realized_var,
        "news_var": nv,
        "entropy": h,
        "expected_value": ev,
    })
    features.index.name = "timestamp"

    # Drop any rows where Polymarket has no prior obs (rare; usually only the
    # very first bar).
    features_clean = features.dropna()
    n_dropped = len(features) - len(features_clean)
    if n_dropped:
        logger.info("dropped %d row(s) with leading-NaN Polymarket alignment", n_dropped)
    logger.info(
        "trading-time feature frame for %s: shape=%s [%s → %s]",
        ticker, features_clean.shape,
        features_clean.index[0], features_clean.index[-1],
    )
    return features_clean, log_ret.index


def run_for_ticker(base_cfg: dict, ticker: str) -> tuple[PipelineResult, Path]:
    logger.info("=" * 72)
    logger.info("ticker = %s   (Q4 2025, final %d days pre-announcement)",
                ticker, WINDOW_DAYS)
    logger.info("=" * 72)
    cfg = make_ticker_cfg(base_cfg, ticker)

    features, _ = build_features_q4(cfg, ticker)

    # Use the project's lag bounds from config (5,3,3,3 by default).
    max_lags = cfg["model"]["max_lags"]
    bounds = LagBounds(
        p_max=int(max_lags["realized_var"]),
        q_max=int(max_lags["news_var"]),
        r_max=int(max_lags["entropy"]),
        s_max=int(max_lags["expected_value"]),
    )
    lag_result = select_lags(
        features, bounds,
        criterion=cfg["model"]["lag_selection_criterion"],
        search=cfg["model"].get("lag_search", "exhaustive"),
        lhs_transform=cfg["model"].get("lhs_transform", "log1p"),
    )
    logger.info(
        "lag selection: %s value=%.4f",
        lag_result.spec.as_tuple(), lag_result.criterion_value,
    )

    fit = fit_ardl(
        features,
        lag_result.spec,
        se_type=cfg["model"].get("se_type", "hac"),
        lhs_transform=cfg["model"].get("lhs_transform", "log1p"),
    )
    logger.info(
        "fit: n=%d k=%d R²=%.4f adjR²=%.4f DW=%.3f",
        fit.diagnostics.n_obs, fit.diagnostics.n_params,
        fit.r_squared, fit.adj_r_squared, fit.diagnostics.durbin_watson,
    )

    # SimpleNamespace stub: write_report only reads start, n_intervals,
    # dt_model_s, dt_stock_s from grid (for the summary text). Plots
    # use result.features.index directly.
    fake_grid = SimpleNamespace(
        start=features.index[0],
        end=features.index[-1],
        n_intervals=len(features),
        dt_model_s=3600,   # nominal — bars are spaced ~1h apart
        dt_stock_s=3600,
    )

    result = PipelineResult(
        event_id=cfg["active_event"]["event_id"],
        ticker=ticker,
        grid=fake_grid,  # type: ignore[arg-type]
        features=features,
        lag_selection=lag_result,
        fit=fit,
        cfg=cfg,
        anchor="announcement",
    )
    artifacts = write_report(result)
    return result, artifacts.run_dir


# ── Top-level driver ────────────────────────────────────────────────────────


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    )
    base_cfg = load_config(Path("config.yaml"))

    rows = []
    for ticker in TICKERS:
        try:
            result, run_dir = run_for_ticker(base_cfg, ticker)
        except Exception as exc:  # noqa: BLE001
            logger.exception("ticker %s failed: %s", ticker, exc)
            rows.append({
                "ticker": ticker, "event_id": f"{GDP_EVENT_ID_PREFIX}_{ticker.lower()}",
                "status": "FAILED", "error": str(exc),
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
            "aic": result.fit.aic,
            "bic": result.fit.bic,
            "hqic": result.fit.hqic,
            "durbin_watson": diag.durbin_watson,
            "bg_pvalue": diag.breusch_godfrey_p,
            "bp_pvalue": diag.breusch_pagan_p,
            "run_dir": str(run_dir),
        })
        logger.info(
            "%s done — spec=(p=%d,q=%d,r=%d,s=%d) n=%d R²=%.4f adjR²=%.4f",
            ticker, spec.p, spec.q, spec.r, spec.s,
            diag.n_obs, result.fit.r_squared, result.fit.adj_r_squared,
        )

    summary = pd.DataFrame(rows)
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H%M%SZ")
    summary_path = Path("outputs") / f"{GDP_EVENT_ID_PREFIX}_summary_{stamp}.csv"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(summary_path, index=False, float_format="%.6g")
    print()
    print("=" * 72)
    print(f"CROSS-TICKER ARDL — Q4 2025 GDP, final {WINDOW_DAYS} days pre-print")
    print("=" * 72)
    print(summary.to_string(index=False))
    print()
    print(f"summary CSV: {summary_path}")
    return 0 if (summary["status"] == "OK").all() else 1


if __name__ == "__main__":
    sys.exit(main())
