"""
app — Streamlit UI for the Polymarket × ARDL experiment runner.

Run with::

    streamlit run app.py

Two modes:

1. **Run new experiment** — pick a market, pick one or more tickers,
   adjust window / criterion / lag bounds, hit ▶ Run. Each ticker gets
   its own per-ticker tab with metrics, plots, and tables. The full
   report bundle is also written to ``outputs/<event_id>/<timestamp>/``
   as before.

2. **Browse past runs** — every existing report directory under
   ``outputs/`` shows up in the dropdowns. Pick an event and a run
   timestamp and the same per-ticker panel renders straight from the
   on-disk artifacts (no recomputation).

The UI is a thin shim over :func:`src.experiment.run_experiment` and
the on-disk reports written by :func:`src.report.write_report`. All
the science lives in the existing modules.
"""

from __future__ import annotations

import logging
import sys
import traceback
from pathlib import Path

import pandas as pd
import streamlit as st

from src.backtest import BacktestResult
from src.experiment import ExperimentConfig, run_experiment
from src.markets import Market, get as get_market, list_markets
from src.pipeline import PipelineResult
from src.utils.config import load_config

# Make sure logs from src.* show up in the terminal Streamlit was launched from.
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    stream=sys.stdout,
    force=True,
)

OUTPUTS_ROOT = Path("outputs")
DEFAULT_TICKERS = ["CAT", "JPM", "SPY", "FDX"]
EXTRA_TICKER_OPTIONS = [
    "AAPL", "AMZN", "GOOGL", "META", "MSFT", "NVDA", "TSLA",
    "XLF", "XLI", "XLE", "XLY", "DIA", "QQQ", "IWM",
]
CRITERION_OPTIONS = ["adj_r2", "aic", "bic", "hqic"]


# ── Streamlit page setup ────────────────────────────────────────────────────


st.set_page_config(
    page_title="Polymarket × ARDL",
    page_icon="📈",
    layout="wide",
)

st.title("Polymarket News-Variance ARDL")
st.caption(
    "Fit ARDL(p, q, r, s) of stock realized variance on Polymarket-derived "
    "NewsVar / Entropy / ExpectedValue signals."
)


# ── Sidebar — experiment configuration ──────────────────────────────────────


st.sidebar.header("Experiment configuration")

markets: list[Market] = list_markets()
market_id = st.sidebar.selectbox(
    "Market",
    options=[m.id for m in markets],
    format_func=lambda mid: (
        f"{get_market(mid).name} "
        f"({'resolved' if get_market(mid).is_resolved else 'live'})"
    ),
)
market = get_market(market_id)

with st.sidebar.expander("Market details", expanded=True):
    st.markdown(f"[{market.name}]({market.polymarket_url})")
    st.write(market.description)
    st.write(f"**Announcement:** `{market.announcement_utc}`")
    st.write(f"**Bins:** {len(market.bins)}")
    st.write(f"**Status:** {'✅ resolved' if market.is_resolved else '🟢 live'}")

ticker_pool = list(dict.fromkeys(DEFAULT_TICKERS + EXTRA_TICKER_OPTIONS))
selected_tickers = st.sidebar.multiselect(
    "Tickers",
    options=ticker_pool,
    default=DEFAULT_TICKERS,
)
custom_input = st.sidebar.text_input(
    "Custom tickers (comma-separated)",
    placeholder="e.g. NFLX, BAC, GE",
)
if custom_input.strip():
    custom_tickers = [t.strip().upper() for t in custom_input.split(",") if t.strip()]
    selected_tickers = list(dict.fromkeys(selected_tickers + custom_tickers))

window_days = st.sidebar.slider(
    "Window (days before announcement / now)",
    min_value=3, max_value=30, value=7,
)
criterion = st.sidebar.selectbox("Lag selection criterion", options=CRITERION_OPTIONS)

with st.sidebar.expander("Advanced — lag bounds & estimator"):
    p_max = st.slider("p — RealizedVar lags", 0, 8, 5)
    q_max = st.slider("q — NewsVar lags", 0, 5, 3)
    r_max = st.slider("r — Entropy lags", 0, 5, 3)
    s_max = st.slider("s — ExpectedValue lags", 0, 5, 3)
    se_type = st.selectbox("SE type", ["hac", "hc3", "nonrobust"], index=0)
    lhs_transform = st.selectbox("LHS transform", ["log1p", "none"], index=0)

with st.sidebar.expander("🧪 Backtest", expanded=True):
    backtest_enabled = st.checkbox(
        "Run backtest after fit",
        value=True,
        help=(
            "Train OLS on the first `train_frac` of the post-warm-up rows "
            "and predict the remainder. Returns out-of-sample R², "
            "R²-vs-naive (persistence baseline), RMSE, and direction accuracy."
        ),
    )
    backtest_train_frac = st.slider(
        "Train fraction",
        min_value=0.50, max_value=0.95, value=0.80, step=0.05,
        disabled=not backtest_enabled,
    )

run_clicked = st.sidebar.button(
    "▶ Run experiment", type="primary", use_container_width=True,
)

st.sidebar.divider()
st.sidebar.caption(
    "Each run also writes a full report bundle to "
    "`outputs/<event_id>/<timestamp>/`."
)


# ── Per-ticker rendering helpers ────────────────────────────────────────────


def _render_metrics(
    *,
    spec: tuple[int, int, int, int],
    n_obs: int,
    k: int,
    r_squared: float,
    adj_r_squared: float,
    dw: float,
    bg_p: float,
    bp_p: float,
) -> None:
    cols = st.columns(5)
    cols[0].metric("R²", f"{r_squared:.4f}")
    cols[1].metric("adj R²", f"{adj_r_squared:.4f}")
    cols[2].metric("n", n_obs)
    cols[3].metric("k", k)
    cols[4].metric("DW", f"{dw:.2f}")
    st.caption(
        f"Spec: ARDL(p={spec[0]}, q={spec[1]}, r={spec[2]}, s={spec[3]})  •  "
        f"Breusch–Godfrey p={bg_p:.4g}  •  Breusch–Pagan p={bp_p:.4g}"
    )


def _render_plots(plots_dir: Path) -> None:
    plot_files = ["features.png", "fit_vs_actual.png", "residuals.png"]
    cols = st.columns(3)
    for col, name in zip(cols, plot_files):
        path = plots_dir / name
        if path.exists():
            col.image(str(path), caption=name, use_container_width=True)
        else:
            col.warning(f"missing: {name}")


def _render_tables(run_dir: Path) -> None:
    coef_path = run_dir / "coefficients.csv"
    if coef_path.exists():
        st.markdown("**Coefficients**")
        coef = pd.read_csv(coef_path, index_col=0)
        st.dataframe(coef, use_container_width=True)

    diag_path = run_dir / "diagnostics.csv"
    feat_path = run_dir / "features.csv"
    lag_path = run_dir / "lag_candidates.csv"
    sum_path = run_dir / "summary.txt"

    with st.expander("Diagnostics"):
        if diag_path.exists():
            st.dataframe(pd.read_csv(diag_path), use_container_width=True)
        else:
            st.info("no diagnostics.csv")

    with st.expander("Features (raw)"):
        if feat_path.exists():
            feat = pd.read_csv(feat_path, index_col=0)
            st.dataframe(feat, use_container_width=True)
            st.line_chart(feat)
        else:
            st.info("no features.csv")

    with st.expander("Lag selection candidates"):
        if lag_path.exists():
            lag = pd.read_csv(lag_path)
            st.caption(f"{len(lag)} candidate specs scored")
            st.dataframe(lag, use_container_width=True)
        else:
            st.info("no lag_candidates.csv")

    with st.expander("Run summary (text)"):
        if sum_path.exists():
            st.code(sum_path.read_text(), language="text")
        else:
            st.info("no summary.txt")


def _render_backtest_panel(
    bt: BacktestResult, run_dir: Path | None,
) -> None:
    st.markdown("**🧪 Out-of-sample backtest**")
    cols = st.columns(5)
    cols[0].metric(
        "R² (oos)",
        f"{bt.r2_oos:.3f}",
        help="1 − SS_res/SS_tot on the held-out test slice (vs the test mean).",
    )
    cols[1].metric(
        "R² vs naive",
        f"{bt.r2_vs_naive:.3f}",
        delta="beats persistence" if bt.beats_naive else "loses to persistence",
        delta_color="normal" if bt.beats_naive else "inverse",
        help="Skill vs the ŷ_t = y_{t-1} baseline. >0 means model beats persistence.",
    )
    cols[2].metric(
        "Direction acc.",
        f"{bt.direction_accuracy:.0%}",
        help="Fraction of test points where the model correctly predicted the sign of y_t − y_{t-1}.",
    )
    cols[3].metric("n_train / n_test", f"{bt.n_train} / {bt.n_test}")
    cols[4].metric("RMSE (test)", f"{bt.rmse_test:.4g}")

    st.caption(
        f"R² (train, in-sample) = {bt.r2_train:.3f}  •  "
        f"RMSE_train = {bt.rmse_train:.4g}  •  "
        f"MAE_test = {bt.mae_test:.4g}  •  "
        f"RMSE_test (raw RV) = {bt.rmse_test_raw:.4g}  •  "
        f"train fraction = {bt.train_frac:.0%}"
    )

    if run_dir is not None:
        plot_path = run_dir / "plots" / "backtest.png"
        if plot_path.exists():
            st.image(str(plot_path), caption="backtest.png", use_container_width=True)


def render_ticker_panel_from_result(
    result: PipelineResult,
    run_dir: Path | None,
    backtest: BacktestResult | None = None,
) -> None:
    spec = result.lag_selection.spec
    diag = result.fit.diagnostics
    _render_metrics(
        spec=(spec.p, spec.q, spec.r, spec.s),
        n_obs=diag.n_obs,
        k=diag.n_params,
        r_squared=result.fit.r_squared,
        adj_r_squared=result.fit.adj_r_squared,
        dw=diag.durbin_watson,
        bg_p=diag.breusch_godfrey_p,
        bp_p=diag.breusch_pagan_p,
    )
    if run_dir is not None:
        _render_plots(run_dir / "plots")
        _render_tables(run_dir)
    else:
        st.info("Reports were not written to disk for this run.")
    if backtest is not None:
        st.divider()
        _render_backtest_panel(backtest, run_dir)


_SPEC_LINE_PREFIX = "Selected spec"


def _parse_spec_from_summary(sum_path: Path) -> tuple[int, int, int, int]:
    """Pull ``(p, q, r, s)`` from a ``summary.txt`` line like::

        Selected spec    : (p,q,r,s) = (0, 0, 1, 1)
    """
    if not sum_path.exists():
        return (0, 0, 0, 0)
    for line in sum_path.read_text().splitlines():
        if line.startswith(_SPEC_LINE_PREFIX) and "(" in line:
            inside = line.rsplit("(", 1)[-1].rstrip(")").strip()
            try:
                parts = [int(x.strip()) for x in inside.split(",")]
                if len(parts) == 4:
                    return tuple(parts)  # type: ignore[return-value]
            except ValueError:
                pass
    return (0, 0, 0, 0)


def render_ticker_panel_from_disk(run_dir: Path) -> None:
    diag_path = run_dir / "diagnostics.csv"
    if not diag_path.exists():
        st.warning(f"no diagnostics.csv at {run_dir}")
        return
    # diagnostics.csv is a key/value table: first column = metric name, second = value.
    diag = pd.read_csv(diag_path, index_col=0)
    if "value" not in diag.columns:
        st.warning(f"unexpected diagnostics.csv schema: columns={list(diag.columns)}")
        return
    v = diag["value"]

    def _get(name: str, default: float = float("nan")) -> float:
        if name in v.index:
            try:
                return float(v[name])
            except (TypeError, ValueError):
                return default
        return default

    spec = _parse_spec_from_summary(run_dir / "summary.txt")
    _render_metrics(
        spec=spec,
        n_obs=int(_get("n_obs", 0)),
        k=int(_get("n_params", 0)),
        r_squared=_get("R^2"),
        adj_r_squared=_get("Adj R^2"),
        dw=_get("Durbin-Watson"),
        bg_p=_get("Breusch-Godfrey p"),
        bp_p=_get("Breusch-Pagan p"),
    )
    _render_plots(run_dir / "plots")
    backtest_path = run_dir / "plots" / "backtest.png"
    if backtest_path.exists():
        st.markdown("**🧪 Backtest plot**")
        st.image(str(backtest_path), use_container_width=True)
    _render_tables(run_dir)


# ── Main panel — run handler ────────────────────────────────────────────────


def _summary_row(
    ticker: str,
    result: PipelineResult,
    run_dir: Path | None,
    backtest: BacktestResult | None,
) -> dict:
    spec = result.lag_selection.spec
    diag = result.fit.diagnostics
    row = {
        "ticker": ticker,
        "status": "OK",
        "spec": f"({spec.p},{spec.q},{spec.r},{spec.s})",
        "n_obs": diag.n_obs,
        "k": diag.n_params,
        "R²": round(result.fit.r_squared, 4),
        "adj R²": round(result.fit.adj_r_squared, 4),
        "AIC": round(result.fit.aic, 2),
        "BIC": round(result.fit.bic, 2),
        "DW": round(diag.durbin_watson, 3),
        "BG p": round(diag.breusch_godfrey_p, 4),
        "BP p": round(diag.breusch_pagan_p, 4),
    }
    if backtest is not None:
        row.update({
            "R² (oos)": round(backtest.r2_oos, 4),
            "R² vs naive": round(backtest.r2_vs_naive, 4),
            "dir. acc.": round(backtest.direction_accuracy, 3),
            "RMSE (test)": round(backtest.rmse_test, 6),
        })
    row["run_dir"] = str(run_dir) if run_dir else ""
    return row


if run_clicked:
    if not selected_tickers:
        st.error("Pick at least one ticker.")
        st.stop()

    base_cfg = load_config(Path("config.yaml"))

    summary_rows: list[dict] = []
    results_by_ticker: dict[
        str, tuple[PipelineResult, Path | None, BacktestResult | None]
    ] = {}

    progress = st.progress(0.0, text="Starting…")
    log_box = st.empty()

    for i, ticker in enumerate(selected_tickers):
        progress.progress(
            i / len(selected_tickers),
            text=f"Running {ticker}  ({i + 1}/{len(selected_tickers)})…",
        )
        log_box.info(f"⏳ Fetching data and fitting ARDL for **{ticker}**…")
        try:
            exp_cfg = ExperimentConfig(
                market_id=market_id,
                ticker=ticker,
                window_days=int(window_days),
                criterion=criterion,
                p_max=int(p_max),
                q_max=int(q_max),
                r_max=int(r_max),
                s_max=int(s_max),
                se_type=se_type,
                lhs_transform=lhs_transform,
                backtest=bool(backtest_enabled),
                backtest_train_frac=float(backtest_train_frac),
            )
            result, run_dir, backtest_result = run_experiment(
                exp_cfg, base_cfg=base_cfg,
            )
            results_by_ticker[ticker] = (result, run_dir, backtest_result)
            summary_rows.append(
                _summary_row(ticker, result, run_dir, backtest_result)
            )
        except Exception as exc:  # noqa: BLE001
            tb = traceback.format_exc()
            summary_rows.append({"ticker": ticker, "status": f"FAILED: {exc}"})
            log_box.error(f"❌ {ticker} failed:\n```\n{tb}\n```")

    progress.progress(1.0, text="Done.")
    log_box.empty()

    st.session_state["last_run"] = {
        "summary_rows": summary_rows,
        "results_by_ticker": results_by_ticker,
        "market_id": market_id,
        "window_days": int(window_days),
        "criterion": criterion,
    }


# ── Render last run (if any) ───────────────────────────────────────────────


last_run = st.session_state.get("last_run")
if last_run is not None:
    st.subheader(
        f"Cross-ticker summary — {get_market(last_run['market_id']).name} "
        f"(last {last_run['window_days']} d, criterion={last_run['criterion']})"
    )
    summary_df = pd.DataFrame(last_run["summary_rows"])
    st.dataframe(summary_df, use_container_width=True)

    results_by_ticker = last_run["results_by_ticker"]
    if results_by_ticker:
        st.subheader("Per-ticker results")
        tabs = st.tabs(list(results_by_ticker.keys()))
        for tab, ticker in zip(tabs, results_by_ticker.keys()):
            with tab:
                result, run_dir, backtest_result = results_by_ticker[ticker]
                render_ticker_panel_from_result(
                    result, run_dir, backtest=backtest_result,
                )


# ── Browse past runs section ────────────────────────────────────────────────


st.divider()
st.subheader("📂 Browse past runs")

if not OUTPUTS_ROOT.exists():
    st.info("No `outputs/` directory yet — run an experiment to populate it.")
else:
    event_dirs = sorted(
        [d for d in OUTPUTS_ROOT.iterdir() if d.is_dir()],
        key=lambda d: d.name,
    )
    if not event_dirs:
        st.info("`outputs/` is empty — run an experiment to populate it.")
    else:
        col_a, col_b = st.columns(2)
        event_choice = col_a.selectbox(
            "Event",
            options=[d.name for d in event_dirs],
            key="browse_event",
        )
        event_path = OUTPUTS_ROOT / event_choice
        run_dirs = sorted(
            [d for d in event_path.iterdir() if d.is_dir()],
            key=lambda d: d.name,
            reverse=True,
        )
        if not run_dirs:
            st.info(f"No runs found under `{event_path}`.")
        else:
            run_choice = col_b.selectbox(
                "Run timestamp",
                options=[d.name for d in run_dirs],
                key="browse_run",
            )
            run_path = event_path / run_choice
            st.caption(f"📁 `{run_path}`")
            render_ticker_panel_from_disk(run_path)
