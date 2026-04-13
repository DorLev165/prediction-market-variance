"""
experiment — Generic ARDL experiment runner: any registered market × any ticker.

Why this module exists
----------------------
The original ``run_q4_gdp_experiment.py`` and ``run_gdp_experiment.py`` are
hard-wired to specific markets and ticker lists. This module factors the
common path into a single :func:`run_experiment` entry point that the
Streamlit UI (``app.py``) — and any future drivers — can call uniformly.

Design decisions
----------------
1. **Trading-time index, not wallclock.** We index features by bar
   timestamps directly (not a uniform :class:`TimeGrid`), so the design
   matrix has zero interior NaNs from overnight / weekend gaps. RTH-only
   stock bars give us a naturally non-uniform-in-wallclock index that
   the ARDL can regress on without forward-fill artifacts.
2. **1-sec stock bars → 1-min RV model intervals.** We fetch 1-second
   bars via the :mod:`src.data.stock` provider dispatcher (IBKR in
   production, yfinance for legacy dev work) and aggregate 60 non-
   overlapping squared log-returns into each 1-minute RealizedVar bin.
   The first and last minute of each trading day are dropped (option C)
   to avoid the overnight-gap return at 09:30:01 and the close-auction
   contamination at 16:00, respectively.
3. **Polymarket snapshot semantics.** At each 1-minute grid tick ``t``,
   we take the *most recent Polymarket tick at or before* ``t`` via
   ``pd.merge_asof(direction='backward')``. These are point-in-time
   snapshots — NOT aggregates over the last minute. If the most-recent
   tick is older than ``features.polymarket_staleness_cap_s`` (default
   300 s), the row is marked NaN and dropped by the ARDL design-matrix
   builder. A staleness report is logged per run.
4. **Hard guardrail.** At entry, :func:`run_experiment` refuses any
   config where ``dt_model_s / dt_stock_s < 10`` unless the
   ``timeline.allow_degenerate_rv`` override is set. See the
   "HARD GUARDRAIL" section in CLAUDE.md.
5. **Window end is announcement-or-now**, whichever is earlier — so a
   live market with a future announcement just uses the most recent
   ``window_days`` of trading data.
"""

from __future__ import annotations

import copy
import logging
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Literal
from zoneinfo import ZoneInfo

import httpx
import numpy as np
import pandas as pd

from src.backtest import BacktestResult, run_backtest, write_backtest_plot
from src.data.polymarket import _fetch_single_token_history, _history_to_frame
from src.data.stock import compute_log_returns, fetch_stock_bars
from src.markets import Market, get as get_market
from src.model.ardl import fit_ardl
from src.model.lag_select import LagBounds, select_lags
from src.pipeline import PipelineResult
from src.report import ReportArtifacts, write_report
from src.utils.config import load_config

logger = logging.getLogger(__name__)

# NYSE regular trading hours (ET) — used to drop first/last minute of each day.
_NYSE_TZ = ZoneInfo("America/New_York")


class DegenerateRVError(ValueError):
    """Raised when ``dt_model_s / dt_stock_s < 10`` without an explicit override.

    See CLAUDE.md "HARD GUARDRAIL — Realized-Variance Sample Size". Low
    obs-per-interval means RealizedVar is reduced to a single squared
    return per bin, an unbiased but catastrophically noisy estimator
    that overfits trivially in sample and vaporizes out-of-sample.
    """


_GUARDRAIL_MIN_N: int = 10


def _check_rv_sample_size_guardrail(cfg: dict) -> int:
    """Enforce the CLAUDE.md HARD GUARDRAIL on RV sample size.

    Computes ``N_per_interval = dt_model_s / dt_stock_s`` from the
    resolved config. If ``N_per_interval < 10`` the function raises
    :class:`DegenerateRVError` unless the explicit override
    ``timeline.allow_degenerate_rv: true`` is set, in which case a
    loud warning banner is logged but execution proceeds.

    Args:
        cfg: Resolved config dict.

    Returns:
        The computed ``N_per_interval`` (so callers can stamp it on
        reports).

    Raises:
        DegenerateRVError: When ``N_per_interval < 10`` and no override.
    """
    timeline = cfg.get("timeline") or {}
    dt_model_s = int(timeline.get("dt_model_s", 60))
    dt_stock_s = int(timeline.get("dt_stock_s", 1))
    if dt_stock_s <= 0:
        raise ValueError(
            f"timeline.dt_stock_s must be > 0, got {dt_stock_s}"
        )
    n_per = dt_model_s // dt_stock_s
    allow_degenerate = bool(timeline.get("allow_degenerate_rv", False))

    if n_per < _GUARDRAIL_MIN_N:
        bar = "=" * 72
        banner = (
            f"\n{bar}\n"
            f"⚠️  DEGENERATE REALIZED VARIANCE — N_per_interval = {n_per}\n"
            f"   dt_model_s = {dt_model_s} s, dt_stock_s = {dt_stock_s} s\n"
            f"   Minimum required: {_GUARDRAIL_MIN_N} "
            f"(got {n_per}, ratio {n_per}/{_GUARDRAIL_MIN_N})\n"
            f"{bar}"
        )
        if not allow_degenerate:
            raise DegenerateRVError(
                f"{banner}\n\n"
                "RealizedVar with < 10 sub-interval observations per "
                "bucket is effectively a single squared return: an "
                "unbiased but catastrophically noisy estimator that "
                "overfits in-sample and vaporizes out-of-sample "
                "(see DECISIONS.md Q4 2025 post-mortem).\n\n"
                "To proceed anyway, set `timeline.allow_degenerate_rv: "
                "true` in config.yaml — but be aware reports will be "
                "stamped ⚠️ DEGENERATE RV across every table and plot."
            )
        logger.warning(banner)
        logger.warning(
            "DEGENERATE RV OVERRIDE ACTIVE — reports will be stamped. "
            "This is only meant for post-mortem replication of the "
            "Q4 2025 incident. Do NOT trust OOS metrics from this run."
        )
    return n_per


# ── Public configuration ────────────────────────────────────────────────────


@dataclass(frozen=True)
class ExperimentConfig:
    """All knobs the UI exposes for one ARDL run."""

    market_id: str
    ticker: str
    window_days: int = 7
    criterion: Literal["adj_r2", "aic", "bic", "hqic"] = "adj_r2"
    p_max: int = 5
    q_max: int = 3
    r_max: int = 3
    s_max: int = 3
    se_type: Literal["hac", "hc3", "nonrobust"] = "hac"
    lhs_transform: Literal["none", "log1p"] = "log1p"
    write_report_files: bool = True
    backtest: bool = False
    backtest_train_frac: float = 0.8


# ── Stock-bar → 1-minute realized variance ─────────────────────────────────


def compute_minute_rv_from_second_bars(
    bars: pd.DataFrame,
    *,
    drop_boundary_minutes: bool = True,
) -> pd.Series:
    """Aggregate 1-sec OHLCV bars into non-overlapping 1-minute RealizedVar.

    For each 1-minute bucket ``(t-1min, t]``, we compute the sum of squared
    1-sec log returns ``Σ r_j²`` whose timestamps fall inside the bucket.
    The bucket label is its **right** edge ``t`` — consistent with the
    convention in :mod:`src.utils.time_grid`.

    Boundary drops (option C from the Q1 design review)
    ----------------------------------------------------
    The very first 1-sec return of each trading day straddles the
    overnight gap (``close_{t-1 day 16:00}`` → ``open_{t 09:30:01}``) and
    is essentially the overnight jump, not a diffusion increment. Summing
    it into the 09:31 RV bucket injects a massive outlier. Symmetrically,
    the 16:00 close bucket is contaminated by the closing auction. With
    ``drop_boundary_minutes=True`` (the default) we drop the first minute
    (09:31 ET) and the last minute (16:00 ET) of each trading day from
    the RV series.

    Args:
        bars: DataFrame with columns ``timestamp`` (UTC tz-aware) and
            ``close``. Must be sorted ascending.
        drop_boundary_minutes: If True, drop the 09:31 ET and 16:00 ET
            minute labels per trading day.

    Returns:
        A ``pd.Series`` named ``"realized_var"`` indexed by the 1-minute
        right-edge timestamps (UTC tz-aware).

    Raises:
        ValueError: If the frame is empty or missing required columns.
    """
    if bars is None or bars.empty:
        raise ValueError("compute_minute_rv_from_second_bars: empty bar frame")
    if len(bars) < 2:
        raise ValueError(
            "compute_minute_rv_from_second_bars: need at least 2 bars"
        )

    # Delegate return computation to the canonical helper so the
    # "indexed-by-later-timestamp" convention stays in one place.
    log_ret = compute_log_returns(bars)
    sq = (log_ret ** 2)

    # Each squared return lands in the 1-minute bucket whose right edge
    # is its ceil("1min") — e.g. a return at 10:04:37 → bucket (10:04, 10:05].
    rv = sq.groupby(sq.index.ceil("1min")).sum().rename("realized_var")
    rv.index.name = "timestamp"

    # Drop the 09:31 (overnight) and 16:00 (closing auction) minute
    # labels per trading day. We do this by looking at each label's
    # wall time in America/New_York (handles DST automatically).
    if drop_boundary_minutes and len(rv) > 0:
        et = rv.index.tz_convert(_NYSE_TZ)
        drop_mask = (
            ((et.hour == 9) & (et.minute == 31))
            | ((et.hour == 16) & (et.minute == 0))
        )
        n_drop = int(drop_mask.sum())
        if n_drop > 0:
            rv = rv.loc[~drop_mask]
            logger.info(
                "minute RV: dropped %d boundary-minute bucket(s) "
                "(09:31 open-gap + 16:00 close-auction)",
                n_drop,
            )

    logger.info(
        "minute RV: %d buckets [%s → %s], median=%.3e, max=%.3e",
        len(rv),
        rv.index[0] if len(rv) else "n/a",
        rv.index[-1] if len(rv) else "n/a",
        float(np.nanmedian(rv.values)) if len(rv) else float("nan"),
        float(np.nanmax(rv.values)) if len(rv) else float("nan"),
    )
    return rv


# ── Polymarket multi-bin fetcher ────────────────────────────────────────────


def fetch_bin_probs_wide(
    cfg: dict, market: Market, start_ts: int, end_ts: int,
) -> pd.DataFrame:
    """Fetch each bin's Yes-price history and return a wide DataFrame."""
    pm = cfg["polymarket"]
    base_url = pm["base_url"]
    timeout = float(pm.get("request_timeout_s", 10.0))
    max_retries = int(pm.get("max_retries", 3))
    backoff = float(pm.get("retry_backoff_s", 2.0))
    fidelity = int(cfg.get("timeline", {}).get("dt_model_s", 60)) // 60 or 1  # match model dt

    series_per_bin: list[pd.Series] = []
    with httpx.Client(base_url=base_url, timeout=timeout) as client:
        for b in market.bins:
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
                    pd.Series(
                        name=b.label, dtype="float64",
                        index=pd.DatetimeIndex([], tz="UTC", name="timestamp"),
                    )
                )
            else:
                s = df.set_index("timestamp")[b.label]
                # Deduplicate timestamps (Polymarket can return dupes);
                # keep last observation at each timestamp.
                if s.index.duplicated().any():
                    n_dup = int(s.index.duplicated().sum())
                    logger.debug(
                        "Polymarket bin %s: dropping %d duplicate timestamps",
                        b.label, n_dup,
                    )
                    s = s[~s.index.duplicated(keep="last")]
                series_per_bin.append(s)
            logger.info("Polymarket bin %-9s: %4d points", b.label, len(df))

    wide = pd.concat(series_per_bin, axis=1).sort_index()
    wide = wide.ffill().dropna(how="all")
    return wide


def asof_merge_probs_to_bars(
    bars_index: pd.DatetimeIndex,
    bin_wide: pd.DataFrame,
    bin_labels: list[str],
    *,
    staleness_cap_s: float | None = None,
) -> pd.DataFrame:
    """For each bar, take the most-recent prior Polymarket tick (asof backward).

    When ``staleness_cap_s`` is provided, any bucket whose nearest prior
    Polymarket tick is older than the cap has its bin probabilities set
    to NaN (so the ARDL design-matrix builder drops the row). A summary
    log message reports how many buckets were marked stale, what
    fraction of the total that is, and the oldest staleness observed.

    Args:
        bars_index: The RV bucket right edges (1-minute grid).
        bin_wide: Wide Polymarket probability frame indexed by tick time.
        bin_labels: The ordered bin labels to select out of ``bin_wide``.
        staleness_cap_s: Optional max age (seconds) of the most recent
            Polymarket tick behind each bar. Rows exceeding the cap are
            set to NaN.

    Returns:
        A DataFrame indexed by ``bars_index`` with one column per bin.
    """
    left = pd.DataFrame({"timestamp": bars_index})
    right = bin_wide.reset_index().rename(columns={"index": "timestamp"})
    if "timestamp" not in right.columns:
        right = right.rename(columns={right.columns[0]: "timestamp"})
    right = right.sort_values("timestamp").copy()
    # Stash a copy of the right-side timestamp so we can compute the
    # age of each merged tick after merge_asof consumes it.
    right["_tick_ts"] = right["timestamp"]
    merged = pd.merge_asof(
        left.sort_values("timestamp"),
        right,
        on="timestamp",
        direction="backward",
    )
    merged = merged.set_index("timestamp")

    if staleness_cap_s is not None and len(merged) > 0:
        age_s = (
            merged.index.to_series() - merged["_tick_ts"]
        ).dt.total_seconds()
        stale_mask = age_s > float(staleness_cap_s)
        n_stale = int(stale_mask.sum())
        n_total = len(merged)
        if n_stale > 0:
            oldest_age = float(age_s[stale_mask].max())
            logger.warning(
                "POLYMARKET STALENESS: %d/%d buckets (%.1f%%) exceeded "
                "staleness cap of %.0fs — oldest prior tick was %.0fs old. "
                "These buckets are marked NaN and will be dropped by the "
                "ARDL design matrix.",
                n_stale, n_total, 100.0 * n_stale / n_total,
                float(staleness_cap_s), oldest_age,
            )
            # Summarise contiguous stale runs via a state-change cumsum:
            # the group id changes each time the stale flag flips.
            group_id = (stale_mask != stale_mask.shift()).cumsum()
            runs: list[tuple[pd.Timestamp, pd.Timestamp, int]] = [
                (grp.index[0], grp.index[-1], len(grp))
                for _, grp in stale_mask[stale_mask].groupby(
                    group_id[stale_mask]
                )
            ]
            for r_start, r_end, r_len in runs[:5]:  # cap log noise at 5 runs
                logger.warning(
                    "  stale run: [%s → %s] (%d buckets)",
                    r_start, r_end, r_len,
                )
            if len(runs) > 5:
                logger.warning("  ... and %d more stale run(s)", len(runs) - 5)

            merged.loc[stale_mask, bin_labels] = np.nan

    return merged[bin_labels]


def renormalise_rowwise(probs: pd.DataFrame, bin_labels: list[str]) -> pd.DataFrame:
    """Project each row of bin probabilities onto the simplex."""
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
    """Σ p_i [(x_i − μ)² + (b_i − a_i)² / 12]; rows with any NaN → NaN."""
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
    """−Σ p_i ln p_i with a floor to avoid log(0)."""
    row_has_nan = np.any(np.isnan(probs), axis=1)
    clipped = np.clip(np.where(np.isnan(probs), 1.0, probs), p_floor, 1.0)
    h = -np.sum(clipped * np.log(clipped), axis=1)
    h[row_has_nan] = np.nan
    return h


def expected_value_bin(probs: np.ndarray, bin_edges: np.ndarray) -> np.ndarray:
    """μ = Σ p_i x_i with x_i = (a_i + b_i) / 2."""
    midpoints = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    row_has_nan = np.any(np.isnan(probs), axis=1)
    safe = np.where(np.isnan(probs), 0.0, probs)
    ev = safe @ midpoints
    ev[row_has_nan] = np.nan
    return ev


# ── Per-ticker config customisation ─────────────────────────────────────────


def make_ticker_cfg(base_cfg: dict, market: Market, ticker: str, criterion: str) -> dict:
    """Build the per-ticker resolved config the rest of the run reads from."""
    cfg = copy.deepcopy(base_cfg)
    event_id = f"{market.id}_{ticker.lower()}"
    cfg["active_event_id"] = event_id
    cfg["active_event"] = {
        "event_id": event_id,
        "ticker": ticker,
        "description": f"{ticker} vs {market.description}",
        "announcement_time": market.announcement_utc.isoformat(),
        "market_type": market.market_type,
    }
    cfg["stock"]["ticker"] = ticker
    cfg["features"]["news_var"]["variance_method"] = "bin_corrected"
    cfg["model"]["lag_selection_criterion"] = criterion
    return cfg


# ── Feature assembly ────────────────────────────────────────────────────────


def build_features(
    cfg: dict,
    market: Market,
    ticker: str,
    window_days: int,
    *,
    bars: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Assemble the four-column ARDL feature frame for one ticker × market.

    Window: ``[window_end − window_days, window_end]`` where
    ``window_end = min(market.announcement_utc, now)``.

    Stock path: 1-sec IBKR bars → boundary-dropped 1-min RealizedVar.
    Polymarket path: snapshot-at-t via asof-backward merge with a
    configurable staleness cap (``features.polymarket_staleness_cap_s``).

    Args:
        cfg: Resolved config dict.
        market: Market metadata.
        ticker: Stock ticker.
        window_days: Observation window width in calendar days.
        bars: Optional pre-fetched stock bars. When provided, the
            internal ``fetch_stock_bars`` call is skipped, avoiding a
            duplicate IBKR fetch when the reverse experiment needs
            both the forward features and the raw bars.
    """
    bin_labels = market.bin_labels
    bin_edges = np.array(market.bin_edges, dtype=float)

    now = pd.Timestamp.now(tz="UTC")
    window_end = min(market.announcement_utc, now)
    window_start = window_end - pd.Timedelta(days=window_days)

    # ── Stock side: 1-sec bars → 1-min RV ─────────────────────────────────
    if bars is None:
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

    bar_res = int(cfg.get("stock", {}).get("bar_resolution_s", 1))
    if bar_res == 1:
        rv = compute_minute_rv_from_second_bars(bars, drop_boundary_minutes=True)
    else:
        # Legacy / degenerate path (yfinance, coarser bars): compute a
        # single squared return per bar. The hard guardrail in
        # run_experiment will block this unless the override flag is set.
        log_ret = compute_log_returns(bars)
        rv = (log_ret ** 2).rename("realized_var")
        logger.warning(
            "build_features: bar_resolution_s=%d > 1 — using legacy "
            "squared-return RV path (1 obs per interval). This is "
            "guardrail-blocked unless allow_degenerate_rv is set.",
            bar_res,
        )

    if len(rv) < 20:
        raise RuntimeError(
            f"too few RV buckets for {ticker}: got {len(rv)} (need ≥20). "
            f"Widen window_days or check the bar provider."
        )

    # ── Polymarket side ───────────────────────────────────────────────────
    start_ts = int(window_start.timestamp())
    end_ts = int(window_end.timestamp())
    bin_wide = fetch_bin_probs_wide(cfg, market, start_ts, end_ts)
    if bin_wide.empty:
        raise RuntimeError(
            f"Polymarket returned zero rows for every bin in {market.id}"
        )

    features_cfg = cfg.get("features") or {}
    staleness_cap_s = features_cfg.get("polymarket_staleness_cap_s")
    if staleness_cap_s is not None:
        staleness_cap_s = float(staleness_cap_s)

    aligned = asof_merge_probs_to_bars(
        rv.index,
        bin_wide,
        bin_labels,
        staleness_cap_s=staleness_cap_s,
    )
    aligned = renormalise_rowwise(aligned, bin_labels)
    probs_mat = aligned.to_numpy(dtype=float)

    nv = pd.Series(
        news_var_bin_corrected(probs_mat, bin_edges),
        index=rv.index, name="news_var",
    )
    h = pd.Series(entropy_natural(probs_mat), index=rv.index, name="entropy")
    ev = pd.Series(
        expected_value_bin(probs_mat, bin_edges),
        index=rv.index, name="expected_value",
    )

    features = pd.DataFrame({
        "realized_var": rv,
        "news_var": nv,
        "entropy": h,
        "expected_value": ev,
    })
    features.index.name = "timestamp"

    features_clean = features.dropna()
    n_dropped = len(features) - len(features_clean)
    if n_dropped:
        logger.info(
            "dropped %d row(s) with NaN features "
            "(leading Polymarket alignment or staleness-cap)",
            n_dropped,
        )
    logger.info(
        "trading-time feature frame for %s × %s: shape=%s [%s → %s]",
        ticker, market.id, features_clean.shape,
        features_clean.index[0], features_clean.index[-1],
    )
    return features_clean


# ── Main entry point ────────────────────────────────────────────────────────


def run_experiment(
    exp: ExperimentConfig,
    base_cfg: dict | None = None,
) -> tuple[PipelineResult, Path | None, BacktestResult | None]:
    """Run one full ARDL experiment for one market × one ticker.

    Returns ``(result, run_dir, backtest)``:
        * ``result`` — the :class:`PipelineResult` from the in-sample fit.
        * ``run_dir`` — path to the on-disk report directory if
          ``write_report_files`` is True, else ``None``.
        * ``backtest`` — a :class:`BacktestResult` if ``exp.backtest``
          is True, else ``None``. The backtest plot is also saved to
          ``<run_dir>/plots/backtest.png`` whenever both flags are on.
    """
    if base_cfg is None:
        base_cfg = load_config(Path("config.yaml"))

    market = get_market(exp.market_id)
    cfg = make_ticker_cfg(base_cfg, market, exp.ticker, exp.criterion)

    logger.info("=" * 72)
    logger.info(
        "experiment: market=%s ticker=%s window=%dd criterion=%s",
        market.id, exp.ticker, exp.window_days, exp.criterion,
    )
    logger.info("=" * 72)

    # ── HARD GUARDRAIL: realized-variance sample size ─────────────────────
    # See CLAUDE.md "HARD GUARDRAIL — Realized-Variance Sample Size".
    _check_rv_sample_size_guardrail(cfg)

    features = build_features(cfg, market, exp.ticker, exp.window_days)

    bounds = LagBounds(
        p_max=int(exp.p_max),
        q_max=int(exp.q_max),
        r_max=int(exp.r_max),
        s_max=int(exp.s_max),
    )
    lag_result = select_lags(
        features,
        bounds,
        criterion=exp.criterion,
        search=cfg["model"].get("lag_search", "exhaustive"),
        lhs_transform=exp.lhs_transform,
    )
    logger.info(
        "lag selection: %s value=%.4f",
        lag_result.spec.as_tuple(), lag_result.criterion_value,
    )

    fit = fit_ardl(
        features,
        lag_result.spec,
        se_type=exp.se_type,
        lhs_transform=exp.lhs_transform,
    )
    logger.info(
        "fit: n=%d k=%d R²=%.4f adjR²=%.4f DW=%.3f",
        fit.diagnostics.n_obs, fit.diagnostics.n_params,
        fit.r_squared, fit.adj_r_squared, fit.diagnostics.durbin_watson,
    )

    timeline_cfg = cfg.get("timeline") or {}
    fake_grid = SimpleNamespace(
        start=features.index[0],
        end=features.index[-1],
        n_intervals=len(features),
        dt_model_s=int(timeline_cfg.get("dt_model_s", 60)),
        dt_stock_s=int(timeline_cfg.get("dt_stock_s", 1)),
    )

    result = PipelineResult(
        event_id=cfg["active_event"]["event_id"],
        ticker=exp.ticker,
        grid=fake_grid,  # type: ignore[arg-type]
        features=features,
        lag_selection=lag_result,
        fit=fit,
        cfg=cfg,
        anchor="announcement" if market.is_resolved else "sliding_now",
    )

    run_dir: Path | None = None
    if exp.write_report_files:
        artifacts: ReportArtifacts = write_report(result)
        run_dir = artifacts.run_dir

    backtest_result: BacktestResult | None = None
    if exp.backtest:
        try:
            backtest_result = run_backtest(
                features,
                lag_result.spec,
                train_frac=float(exp.backtest_train_frac),
                lhs_transform=exp.lhs_transform,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("backtest failed for %s: %s", exp.ticker, exc)
            backtest_result = None

        if backtest_result is not None and run_dir is not None:
            try:
                plot_path = run_dir / "plots" / "backtest.png"
                plot_path.parent.mkdir(parents=True, exist_ok=True)
                write_backtest_plot(
                    backtest_result, plot_path,
                    title=f"{exp.ticker} — backtest (train {backtest_result.train_frac:.0%})",
                )
                logger.info("backtest plot written to %s", plot_path)
            except Exception as exc:  # noqa: BLE001
                logger.warning("backtest plot write failed: %s", exc)

    return result, run_dir, backtest_result
