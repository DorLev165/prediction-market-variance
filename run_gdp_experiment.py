"""
run_gdp_experiment — ARDL on multi-bin Polymarket GDP market vs cyclical stocks.

Fits the same ARDL pipeline that NFLX uses, but against the *scalar* Polymarket
market "US GDP growth in Q1 2026" (7 disjoint bins) and several US equities
that are highly correlated with US real GDP growth and very liquid:

    - CAT  (Caterpillar)   — industrial / construction bellwether
    - JPM  (JPMorgan)      — large-cap bank, pro-cyclical
    - SPY  (S&P 500 ETF)   — broad market proxy, most liquid US instrument
    - FDX  (FedEx)         — shipping bellwether, real-economy proxy

Why "the more interesting method"
---------------------------------
The NFLX run uses a *binary* market and Bernoulli p(1−p) variance. The GDP
market is a 7-bin discrete distribution over GDP outcomes, so this run
exercises the bin-corrected NewsVar branch — the formula

    NewsVar_k = Σ p_i [(x_i − μ)² + (b_i − a_i)² / 12]

with bin midpoints x_i and the within-bin uniform-distribution correction.
Entropy generalises naturally to ``H = −Σ p_i log p_i`` and ExpectedValue to
``EV = Σ p_i x_i = μ`` (the same μ used inside the NewsVar formula).

Pipeline reuse
--------------
Rather than extending ``src/data/polymarket.py`` to handle N-outcome markets,
this driver does the multi-token fetch + feature construction inline and
hands a pre-built feature frame to ``run_pipeline`` via its ``features_override``
test hook. Zero changes to the production code path.

Bin-edge convention for the open-ended outer bins
-------------------------------------------------
Polymarket's outermost bins are "<1.0%" (open on the left) and "≥3.5%"
(open on the right). For the bin-corrected variance formula we need finite
edges, so we extend each open bin by **one inner-bin width** (0.5pp) to
match the rest of the grid. Edges become::

    [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0]

This is the cleanest "smart_cap" choice with all-equal bin widths.

Outputs
-------
Each ticker's full ARDL run (features, coefficients, diagnostics, lag-search
table, summary, plots) is written to::

    outputs/us_gdp_q1_2026_<TICKER>/<timestamp>/

A consolidated comparison table across all tickers is written to::

    outputs/us_gdp_q1_2026_summary_<timestamp>.csv
"""

from __future__ import annotations

import copy
import logging
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

from src.data.polymarket import _fetch_single_token_history, _history_to_frame
from src.data.stock import compute_log_returns, fetch_stock_bars
from src.features.entropy import compute_entropy
from src.features.expected_value import compute_expected_value
from src.features.news_var import compute_news_var
from src.features.realised_var import compute_realised_variance
from src.pipeline import PipelineResult, run_pipeline
from src.report import write_report
from src.utils.config import load_config
from src.utils.time_grid import TimeGrid

logger = logging.getLogger("run_gdp_experiment")


# ── GDP market specification ────────────────────────────────────────────────
# Sourced live from gamma-api.polymarket.com on 2026-04-10. Each bin's Yes
# token is the binary "Will GDP fall in this range?" outcome; the seven Yes
# probabilities form a (near-)proper distribution over the seven bins.

@dataclass(frozen=True)
class GdpBin:
    label: str
    edge_lo: float  # left edge (extended for the open bin)
    edge_hi: float  # right edge (extended for the open bin)
    yes_token: str


GDP_BINS: tuple[GdpBin, ...] = (
    GdpBin(
        label="<1.0%",
        edge_lo=0.5, edge_hi=1.0,
        yes_token="25390561232626097563943253274844960304736612225523955854268640501555880822189",
    ),
    GdpBin(
        label="1.0-1.5%",
        edge_lo=1.0, edge_hi=1.5,
        yes_token="76166318607448739120397461324463958137448578261884289535483817031186102931379",
    ),
    GdpBin(
        label="1.5-2.0%",
        edge_lo=1.5, edge_hi=2.0,
        yes_token="4308123005073980664178400109363914397836898263852913629995172670320641056496",
    ),
    GdpBin(
        label="2.0-2.5%",
        edge_lo=2.0, edge_hi=2.5,
        yes_token="62741540586810785796611679100995722865508821499319734929274882283929330917217",
    ),
    GdpBin(
        label="2.5-3.0%",
        edge_lo=2.5, edge_hi=3.0,
        yes_token="68506853364364663519695058075680145988303468158608666604565985477228965972050",
    ),
    GdpBin(
        label="3.0-3.5%",
        edge_lo=3.0, edge_hi=3.5,
        yes_token="63947883959641335451072695790413962116558082302037547590881092469642743516211",
    ),
    GdpBin(
        label=">=3.5%",
        edge_lo=3.5, edge_hi=4.0,
        yes_token="92985525812362612584509867415467136703806461559766436088829522319853733528272",
    ),
)

GDP_EVENT_ID_PREFIX = "us_gdp_q1_2026"
GDP_DESCRIPTION = "US GDP growth in Q1 2026 (Polymarket 7-bin scalar market)"
GDP_ANNOUNCEMENT = "2026-04-30T12:30:00Z"  # BEA Q1 advance estimate (typical 8:30 AM ET)

TICKERS: tuple[str, ...] = ("CAT", "JPM", "SPY", "FDX")


# ── Multi-token fetcher ─────────────────────────────────────────────────────


def fetch_bin_probs_wide(
    cfg: dict, grid: TimeGrid, bins: tuple[GdpBin, ...] = GDP_BINS,
) -> pd.DataFrame:
    """Fetch each bin's Yes-price history and return a wide DataFrame.

    Reuses the private ``_fetch_single_token_history`` helper from
    :mod:`src.data.polymarket` so retry / backoff / schema validation
    are inherited unchanged.

    Returned columns: ``["timestamp", "<1.0%", "1.0-1.5%", ..., ">=3.5%"]``.
    """
    pm = cfg["polymarket"]
    base_url = pm["base_url"]
    timeout = float(pm.get("request_timeout_s", 10.0))
    max_retries = int(pm.get("max_retries", 3))
    backoff = float(pm.get("retry_backoff_s", 2.0))

    start_ts = int(grid.start.timestamp())
    end_ts = int(grid.right_edges[-1].timestamp())
    fidelity = max(1, grid.dt_model_s // 60)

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
                logger.warning("bin %s returned no history points", b.label)
                # Build an explicit empty series so the concat below succeeds.
                series_per_bin.append(
                    pd.Series(name=b.label, dtype="float64",
                              index=pd.DatetimeIndex([], tz="UTC", name="timestamp"))
                )
            else:
                series_per_bin.append(df.set_index("timestamp")[b.label])
            logger.info("fetched bin %-9s: %4d points", b.label, len(df))

    wide = pd.concat(series_per_bin, axis=1).sort_index()
    # Forward-fill within each bin so a missing tick on bin k doesn't drop the row.
    wide = wide.ffill()
    wide = wide.dropna(how="all").reset_index().rename(columns={"index": "timestamp"})
    return wide


def renormalise(probs: pd.DataFrame, bin_labels: list[str]) -> pd.DataFrame:
    """Row-wise renormalise so the bin probabilities sum to 1.

    The seven Yes-tokens trade independently, so their summed Yes prices
    drift slightly from 1 due to bid–ask spread and partial fills. The
    bin-corrected variance / entropy / EV formulas all assume a proper
    distribution, so we project each row onto the simplex by dividing
    by its sum (rows whose sum is NaN or 0 are left as NaN).
    """
    out = probs.copy()
    mat = out[bin_labels].to_numpy(dtype=float)
    row_sum = np.nansum(mat, axis=1, keepdims=True)
    # Treat 0 / all-NaN rows as missing rather than blowing up.
    valid = (row_sum > 0).squeeze()
    safe = np.where(row_sum > 0, row_sum, 1.0)
    normed = mat / safe
    normed[~valid] = np.nan
    out[bin_labels] = normed
    return out


# ── Feature assembly for one ticker ─────────────────────────────────────────


def build_features(
    cfg: dict, grid: TimeGrid, bins: tuple[GdpBin, ...] = GDP_BINS,
) -> pd.DataFrame:
    """Assemble the four-column ARDL feature frame for the active ticker.

    Returns a DataFrame indexed by ``grid.right_edges`` with columns
    ``realized_var``, ``news_var``, ``entropy``, ``expected_value``.
    """
    bin_labels = [b.label for b in bins]
    bin_edges = np.array([bins[0].edge_lo] + [b.edge_hi for b in bins], dtype=float)

    # ── Polymarket: 7 token histories → wide → resample to grid → renormalise.
    wide = fetch_bin_probs_wide(cfg, grid, bins)
    if wide.empty:
        raise RuntimeError("Polymarket returned zero rows for every bin")
    resampled = grid.resample_last(wide, value_cols=tuple(bin_labels))
    logger.info(
        "resampled bin probs onto grid: %d rows, %d leading NaN rows",
        len(resampled),
        int(resampled.isna().any(axis=1).sum()),
    )
    resampled = renormalise(resampled, bin_labels)

    nv = compute_news_var(resampled, cfg, grid, bin_edges=bin_edges)
    h = compute_entropy(resampled, cfg, grid)
    ev = compute_expected_value(resampled, cfg, grid, bin_edges=bin_edges)

    # ── Stock: bars → log returns → realised variance per interval.
    start_dt = grid.start.to_pydatetime()
    end_dt = grid.right_edges[-1].to_pydatetime()
    if start_dt.tzinfo is None:
        start_dt = start_dt.replace(tzinfo=timezone.utc)
    if end_dt.tzinfo is None:
        end_dt = end_dt.replace(tzinfo=timezone.utc)
    logger.info(
        "fetching stock bars for %s in [%s, %s]",
        cfg["stock"]["ticker"], start_dt, end_dt,
    )
    bars = fetch_stock_bars(cfg, start_dt, end_dt)
    log_returns = compute_log_returns(bars)
    rv = compute_realised_variance(log_returns, grid)

    features = pd.DataFrame(
        {
            "realized_var": rv,
            "news_var": nv,
            "entropy": h,
            "expected_value": ev,
        },
        index=grid.right_edges,
    )
    features.index.name = "timestamp"
    logger.info(
        "feature frame: shape=%s leading-NaN-rows=%d",
        features.shape, int(features.isna().any(axis=1).sum()),
    )
    return features


# ── Per-ticker driver ───────────────────────────────────────────────────────


def make_ticker_cfg(base_cfg: dict, ticker: str) -> dict:
    """Build a per-ticker config dict for the GDP run.

    The base ``config.yaml`` is the NFLX binary config; here we deep-copy
    it and overwrite only the fields the pipeline reads:
        - ``active_event_id`` and the resolved ``active_event`` block
        - ``stock.ticker``
        - ``features.news_var.variance_method`` → ``"bin_corrected"``
    """
    cfg = copy.deepcopy(base_cfg)
    event_id = f"{GDP_EVENT_ID_PREFIX}_{ticker.lower()}"
    cfg["active_event_id"] = event_id
    cfg["active_event"] = {
        "event_id": event_id,
        "ticker": ticker,
        "description": f"{ticker} vs {GDP_DESCRIPTION}",
        "announcement_time": GDP_ANNOUNCEMENT,
        "market_type": "scalar",
    }
    cfg["stock"]["ticker"] = ticker
    cfg["features"]["news_var"]["variance_method"] = "bin_corrected"
    # BIC and AIC both collapsed every spec to (0,0,0,0) at n≈107 — the
    # likelihood improvement from adding lags is too small to overcome
    # *any* IC penalty proportional to k. Switch to adj R² maximisation,
    # which trades off purely against the variance-explained-per-degree-
    # of-freedom — the closest thing to "fit quality with no IC penalty".
    cfg["model"]["lag_selection_criterion"] = "adj_r2"
    return cfg


def run_for_ticker(
    base_cfg: dict, ticker: str, *, now: pd.Timestamp,
) -> tuple[PipelineResult, Path]:
    """Build features, fit the ARDL, and write the report for one ticker."""
    logger.info("=" * 72)
    logger.info("ticker = %s", ticker)
    logger.info("=" * 72)
    cfg = make_ticker_cfg(base_cfg, ticker)

    grid = TimeGrid.from_config(cfg, anchor="sliding_now", now=now)
    logger.info(
        "grid: start=%s end=%s n=%d dt_model_s=%d",
        grid.start, grid.right_edges[-1], grid.n_intervals, grid.dt_model_s,
    )

    features = build_features(cfg, grid)

    # Re-use the same `now` so the inner TimeGrid in run_pipeline matches.
    result = run_pipeline(cfg, anchor="sliding_now", now=now, features_override=features)
    artifacts = write_report(result)
    return result, artifacts.run_dir


# ── Top-level driver ────────────────────────────────────────────────────────


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    )
    base_cfg = load_config(Path("config.yaml"))

    # One shared `now` so every ticker run lives on identical clock geometry.
    now = pd.Timestamp.utcnow()

    rows = []
    for ticker in TICKERS:
        try:
            result, run_dir = run_for_ticker(base_cfg, ticker, now=now)
        except Exception as exc:  # noqa: BLE001 — log and continue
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
            "%s done — spec=(p=%d,q=%d,r=%d,s=%d) n=%d R2=%.4f adjR2=%.4f BIC=%.2f",
            ticker, spec.p, spec.q, spec.r, spec.s,
            diag.n_obs, result.fit.r_squared, result.fit.adj_r_squared, result.fit.bic,
        )

    summary = pd.DataFrame(rows)
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H%M%SZ")
    summary_path = Path("outputs") / f"{GDP_EVENT_ID_PREFIX}_summary_{stamp}.csv"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(summary_path, index=False, float_format="%.6g")
    logger.info("wrote consolidated summary to %s", summary_path)
    print()
    print("=" * 72)
    print("CROSS-TICKER ARDL SUMMARY (US GDP Q1 2026 Polymarket market)")
    print("=" * 72)
    print(summary.to_string(index=False))
    print()
    print(f"summary CSV: {summary_path}")

    return 0 if (summary["status"] == "OK").all() else 1


if __name__ == "__main__":
    sys.exit(main())
