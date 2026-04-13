"""
report — Phase 4 reporting: tables (CSV + LaTeX) and plots.

Role
----
Consumes a :class:`src.pipeline.PipelineResult` and writes every
deliverable artifact under ``<root_dir>/<event_id>/<timestamp>/`` so
multiple runs never collide:

    outputs/
      nflx_q1_2026/
        2026-04-10T123456Z/
          features.csv
          coefficients.csv / coefficients.tex
          diagnostics.csv  / diagnostics.tex
          lag_candidates.csv / lag_candidates.tex
          summary.txt
          summary.tex
          plots/
            features.png
            fit_vs_actual.png
            residuals.png
            lag_heatmap.png   (only for binary grids)

Output format
-------------
Controlled by ``cfg["output"]["format"]``:

    "csv"   : CSV tables only, no LaTeX.
    "latex" : LaTeX tables only, no CSV.
    "both"  : Both (default — D-028).

Plot rendering
--------------
All plots use matplotlib with a seaborn style. The module forces the
non-interactive ``Agg`` backend at import time so it is safe to import
from CLI / CI without a display. ``cfg["output"]["save_plots"] = false``
skips the plot stage entirely.

Implemented in: Phase 4
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import matplotlib

matplotlib.use("Agg")  # noqa: E402  # must come before pyplot import
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402

from src.pipeline import PipelineResult  # noqa: E402

logger = logging.getLogger(__name__)

OutputFormat = Literal["csv", "latex", "both"]

_VALID_FORMATS: frozenset[str] = frozenset({"csv", "latex", "both"})


# ── Degenerate-RV detection & stamping ──────────────────────────────────


def _is_degenerate_rv(result: PipelineResult) -> tuple[bool, int]:
    """Return ``(is_degenerate, n_per_interval)`` for one run.

    Degeneracy is defined exactly as in CLAUDE.md's HARD GUARDRAIL:
    ``dt_model_s / dt_stock_s < 10``. When the pipeline runs under
    this condition the guardrail has raised, unless the user set
    ``timeline.allow_degenerate_rv: true`` to override — in which case
    we stamp every artifact so downstream readers can't miss it.
    """
    timeline = (result.cfg or {}).get("timeline") or {}
    try:
        dt_model_s = int(timeline.get("dt_model_s", 60))
        dt_stock_s = int(timeline.get("dt_stock_s", 1))
    except (TypeError, ValueError):
        return (False, 0)
    if dt_stock_s <= 0:
        return (False, 0)
    n_per = dt_model_s // dt_stock_s
    return (n_per < 10, n_per)


def _degenerate_banner(n_per: int) -> str:
    return f"WARNING: DEGENERATE RV (N={n_per}) — results are unreliable."


# ── Public entry point ──────────────────────────────────────────────────


@dataclass
class ReportArtifacts:
    """Paths to everything :func:`write_report` wrote to disk."""

    run_dir: Path
    tables: dict[str, Path]
    plots: dict[str, Path]
    summary: Path


def write_report(
    result: PipelineResult,
    *,
    root_dir: str | Path | None = None,
    run_timestamp: datetime | None = None,
) -> ReportArtifacts:
    """Write every deliverable for a single pipeline run to disk.

    Args:
        result: The :class:`PipelineResult` returned by
            :func:`src.pipeline.run_pipeline`.
        root_dir: Override for ``cfg["output"]["root_dir"]``. Defaults to
            the value in the pipeline's config.
        run_timestamp: Override for the timestamp used in the output
            directory name. Defaults to ``datetime.now(timezone.utc)``.
            Tests should always pass this for determinism.

    Returns:
        A :class:`ReportArtifacts` listing every file written.

    Raises:
        ValueError: If ``cfg["output"]["format"]`` is not one of
            ``{"csv", "latex", "both"}``.
    """
    cfg = result.cfg
    output_cfg = cfg.get("output") or {}
    fmt = output_cfg.get("format", "both")
    if fmt not in _VALID_FORMATS:
        raise ValueError(
            f"cfg.output.format must be one of {sorted(_VALID_FORMATS)}, "
            f"got {fmt!r}"
        )
    save_plots = bool(output_cfg.get("save_plots", True))
    if root_dir is None:
        root_dir = output_cfg.get("root_dir", "outputs")

    if run_timestamp is None:
        run_timestamp = datetime.now(timezone.utc)
    stamp = run_timestamp.strftime("%Y-%m-%dT%H%M%SZ")

    run_dir = Path(root_dir) / result.event_id / stamp
    run_dir.mkdir(parents=True, exist_ok=True)
    logger.info("report: writing artifacts to %s", run_dir)

    is_degen, n_per = _is_degenerate_rv(result)
    if is_degen:
        logger.warning(
            "report: ⚠️ DEGENERATE RV detected (N_per_interval=%d < 10) — "
            "every table, plot, and summary will be stamped. "
            "Override is active via timeline.allow_degenerate_rv.",
            n_per,
        )

    tables: dict[str, Path] = {}
    tables.update(_write_features_table(result, run_dir, fmt, is_degen, n_per))
    tables.update(_write_coefficients_table(result, run_dir, fmt, is_degen, n_per))
    tables.update(_write_diagnostics_table(result, run_dir, fmt, is_degen, n_per))
    tables.update(_write_lag_candidates_table(result, run_dir, fmt, is_degen, n_per))

    summary_path = _write_summary(result, run_dir, fmt, is_degen, n_per)

    plots: dict[str, Path] = {}
    if save_plots:
        plots_dir = run_dir / "plots"
        plots_dir.mkdir(exist_ok=True)
        plots.update(_plot_features(result, plots_dir, is_degen, n_per))
        plots.update(_plot_fit_vs_actual(result, plots_dir, is_degen, n_per))
        plots.update(_plot_residuals(result, plots_dir, is_degen, n_per))

    return ReportArtifacts(
        run_dir=run_dir,
        tables=tables,
        plots=plots,
        summary=summary_path,
    )


# ── Table writers ───────────────────────────────────────────────────────


def _write_table(
    df: pd.DataFrame,
    run_dir: Path,
    stem: str,
    fmt: OutputFormat,
    *,
    float_format: str = "%.6g",
    caption: str | None = None,
    label: str | None = None,
) -> dict[str, Path]:
    """Write a DataFrame as CSV and/or LaTeX according to ``fmt``."""
    written: dict[str, Path] = {}
    if fmt in ("csv", "both"):
        csv_path = run_dir / f"{stem}.csv"
        df.to_csv(csv_path, float_format=float_format)
        written[f"{stem}_csv"] = csv_path
    if fmt in ("latex", "both"):
        tex_path = run_dir / f"{stem}.tex"
        tex_path.write_text(
            df.to_latex(
                float_format=float_format,
                caption=caption,
                label=label,
                escape=True,
            ),
            encoding="utf-8",
        )
        written[f"{stem}_tex"] = tex_path
    return written


def _write_features_table(
    result: PipelineResult,
    run_dir: Path,
    fmt: OutputFormat,
    is_degen: bool = False,
    n_per: int = 0,
) -> dict[str, Path]:
    prefix = f"[{_degenerate_banner(n_per)}] " if is_degen else ""
    return _write_table(
        result.features,
        run_dir,
        "features",
        fmt,
        caption=(
            f"{prefix}Feature frame for {result.event_id} "
            f"({result.ticker}). Rows are model intervals; columns are "
            "RealizedVar, NewsVar, Entropy, ExpectedValue."
        ),
        label=f"tab:features-{result.event_id}",
    )


def _write_coefficients_table(
    result: PipelineResult,
    run_dir: Path,
    fmt: OutputFormat,
    is_degen: bool = False,
    n_per: int = 0,
) -> dict[str, Path]:
    coefs = result.fit.summary_frame()
    # Add significance stars for at-a-glance scanning.
    def _stars(p: float) -> str:
        if not np.isfinite(p):
            return ""
        if p < 0.01:
            return "***"
        if p < 0.05:
            return "**"
        if p < 0.10:
            return "*"
        return ""

    coefs = coefs.copy()
    coefs["sig"] = coefs["p"].map(_stars)
    prefix = f"[{_degenerate_banner(n_per)}] " if is_degen else ""
    return _write_table(
        coefs,
        run_dir,
        "coefficients",
        fmt,
        caption=(
            f"{prefix}ARDL({result.fit.spec.as_tuple()}) coefficients for "
            f"{result.ticker}. SEs: {result.fit.se_type}. Stars: "
            "*** p<0.01, ** p<0.05, * p<0.10."
        ),
        label=f"tab:coefs-{result.event_id}",
    )


def _write_diagnostics_table(
    result: PipelineResult,
    run_dir: Path,
    fmt: OutputFormat,
    is_degen: bool = False,
    n_per: int = 0,
) -> dict[str, Path]:
    d = result.fit.diagnostics
    rows = {
        "n_obs": d.n_obs,
        "n_params": d.n_params,
        "R^2": result.fit.r_squared,
        "Adj R^2": result.fit.adj_r_squared,
        "AIC": result.fit.aic,
        "BIC": result.fit.bic,
        "HQIC": result.fit.hqic,
        "Log-likelihood": result.fit.log_likelihood,
        "Durbin-Watson": d.durbin_watson,
        "Breusch-Godfrey LM": d.breusch_godfrey_lm,
        "Breusch-Godfrey p": d.breusch_godfrey_p,
        "Breusch-Pagan LM": d.breusch_pagan_lm,
        "Breusch-Pagan p": d.breusch_pagan_p,
    }
    diag_df = pd.DataFrame(
        {"value": list(rows.values())}, index=list(rows.keys())
    )
    prefix = f"[{_degenerate_banner(n_per)}] " if is_degen else ""
    return _write_table(
        diag_df,
        run_dir,
        "diagnostics",
        fmt,
        caption=(
            f"{prefix}Fit diagnostics for {result.ticker} "
            f"ARDL({result.fit.spec.as_tuple()})."
        ),
        label=f"tab:diag-{result.event_id}",
    )


def _write_lag_candidates_table(
    result: PipelineResult,
    run_dir: Path,
    fmt: OutputFormat,
    is_degen: bool = False,
    n_per: int = 0,
) -> dict[str, Path]:
    cand = result.lag_selection.candidates.copy()
    # Sort by the criterion that was actually used so the selected spec
    # is at the top of the table.
    crit_col = result.lag_selection.criterion
    if crit_col in cand.columns:
        cand = cand.sort_values(crit_col)
    prefix = f"[{_degenerate_banner(n_per)}] " if is_degen else ""
    return _write_table(
        cand,
        run_dir,
        "lag_candidates",
        fmt,
        caption=(
            f"{prefix}Lag-order candidates scored by "
            f"{result.lag_selection.criterion.upper()} for "
            f"{result.ticker}. Grid: "
            f"p<={result.lag_selection.bounds.p_max}, "
            f"q<={result.lag_selection.bounds.q_max}, "
            f"r<={result.lag_selection.bounds.r_max}, "
            f"s<={result.lag_selection.bounds.s_max}."
        ),
        label=f"tab:lags-{result.event_id}",
    )


def _write_summary(
    result: PipelineResult,
    run_dir: Path,
    fmt: OutputFormat,
    is_degen: bool = False,
    n_per: int = 0,
) -> Path:
    """Write a human-readable run summary (plain text + optional LaTeX)."""
    fit = result.fit
    lag = result.lag_selection
    lines: list[str] = []
    if is_degen:
        banner_bar = "!" * 72
        lines.extend([
            banner_bar,
            f"!!  ⚠️  DEGENERATE RV (N_per_interval = {n_per}) — DO NOT TRUST  !!",
            "!!  dt_model_s / dt_stock_s < 10                                 !!",
            "!!  This run was only possible because                           !!",
            "!!  timeline.allow_degenerate_rv was set to override the guard.  !!",
            "!!  See CLAUDE.md HARD GUARDRAIL and DECISIONS.md Q4 post-mortem. !!",
            banner_bar,
            "",
        ])
    lines += [
        f"ARDL run summary — {result.event_id}",
        "=" * 60,
        f"Ticker           : {result.ticker}",
        f"Anchor mode      : {result.anchor}",
        f"Grid             : start={result.grid.start} "
        f"n_intervals={result.grid.n_intervals} "
        f"dt_model_s={result.grid.dt_model_s} dt_stock_s={result.grid.dt_stock_s}",
        f"Features shape   : {result.features.shape}",
        "",
        f"Selected spec    : (p,q,r,s) = {fit.spec.as_tuple()}",
        f"Selection crit   : {lag.criterion} = {lag.criterion_value:.4f}",
        f"Search mode      : {lag.search_mode}",
        f"Lag bounds       : p<={lag.bounds.p_max} q<={lag.bounds.q_max} "
        f"r<={lag.bounds.r_max} s<={lag.bounds.s_max}",
        "",
        f"Effective n      : {fit.diagnostics.n_obs}",
        f"k (params)       : {fit.diagnostics.n_params}",
        f"Leading NaN drop : {fit.n_leading_dropped}",
        f"LHS transform    : {fit.lhs_transform}",
        f"SE type          : {fit.se_type}"
        + (f" (hac_maxlags={fit.hac_maxlags})" if fit.se_type == "hac" else ""),
        "",
        f"R^2              : {fit.r_squared:.4f}",
        f"Adj R^2          : {fit.adj_r_squared:.4f}",
        f"AIC              : {fit.aic:.4f}",
        f"BIC              : {fit.bic:.4f}",
        f"HQIC             : {fit.hqic:.4f}",
        f"Log-likelihood   : {fit.log_likelihood:.4f}",
        "",
        f"Durbin-Watson    : {fit.diagnostics.durbin_watson:.4f}",
        f"Breusch-Godfrey  : LM={fit.diagnostics.breusch_godfrey_lm:.4f} "
        f"p={fit.diagnostics.breusch_godfrey_p:.4f}",
        f"Breusch-Pagan    : LM={fit.diagnostics.breusch_pagan_lm:.4f} "
        f"p={fit.diagnostics.breusch_pagan_p:.4f}",
    ]
    if is_degen:
        lines.append("")
        lines.append("!" * 72)
        lines.append(
            f"!!  REMINDER: ⚠️ DEGENERATE RV (N={n_per}) — metrics above are "
            f"noise-on-noise."
        )
        lines.append("!" * 72)
    txt_path = run_dir / "summary.txt"
    txt_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    if fmt in ("latex", "both"):
        tex_path = run_dir / "summary.tex"
        try:
            sm_latex = fit.statsmodels_result.summary().as_latex()
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning("report: statsmodels as_latex() failed: %s", exc)
            sm_latex = "% statsmodels summary.as_latex() failed\n"
        tex_path.write_text(sm_latex, encoding="utf-8")

    return txt_path


# ── Plot writers ────────────────────────────────────────────────────────


def _set_style() -> None:
    sns.set_theme(
        context="paper",
        style="whitegrid",
        palette="deep",
        rc={"figure.dpi": 120, "savefig.dpi": 150},
    )


def _stamp_degenerate(fig, n_per: int) -> None:
    """Overlay a diagonal ⚠️ DEGENERATE RV watermark across a figure."""
    fig.text(
        0.5, 0.5,
        f"⚠️ DEGENERATE RV (N={n_per})",
        fontsize=30,
        color="red",
        alpha=0.25,
        ha="center",
        va="center",
        rotation=30,
        weight="bold",
        zorder=100,
    )


def _plot_features(
    result: PipelineResult,
    plots_dir: Path,
    is_degen: bool = False,
    n_per: int = 0,
) -> dict[str, Path]:
    _set_style()
    feats = result.features
    fig, axes = plt.subplots(4, 1, figsize=(9, 10), sharex=True)
    titles = [
        ("realized_var", "RealizedVar"),
        ("news_var", "NewsVar"),
        ("entropy", "Entropy (nats)"),
        ("expected_value", "ExpectedValue"),
    ]
    for ax, (col, title) in zip(axes, titles):
        ax.plot(feats.index, feats[col], lw=1.2)
        ax.set_ylabel(title)
        ax.grid(True, alpha=0.4)
    axes[-1].set_xlabel("timestamp (UTC)")
    suptitle = f"{result.ticker} features ({result.event_id})"
    if is_degen:
        suptitle = f"⚠️ DEGENERATE RV (N={n_per}) — {suptitle}"
    fig.suptitle(suptitle, fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    if is_degen:
        _stamp_degenerate(fig, n_per)
    path = plots_dir / "features.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return {"features_png": path}


def _plot_fit_vs_actual(
    result: PipelineResult,
    plots_dir: Path,
    is_degen: bool = False,
    n_per: int = 0,
) -> dict[str, Path]:
    _set_style()
    fit = result.fit
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(fit.y.index, fit.y.values, label="actual (log1p RV)", lw=1.3)
    ax.plot(
        fit.fitted.index, fit.fitted.values,
        label="fitted", lw=1.3, linestyle="--",
    )
    title = f"{result.ticker} — ARDL{fit.spec.as_tuple()} fit vs actual"
    if is_degen:
        title = f"⚠️ DEGENERATE RV (N={n_per}) — {title}"
    ax.set_title(title)
    ax.set_xlabel("timestamp (UTC)")
    ax.set_ylabel("log1p(RealizedVar)")
    ax.legend(loc="best")
    ax.grid(True, alpha=0.4)
    fig.tight_layout()
    if is_degen:
        _stamp_degenerate(fig, n_per)
    path = plots_dir / "fit_vs_actual.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return {"fit_vs_actual_png": path}


def _plot_residuals(
    result: PipelineResult,
    plots_dir: Path,
    is_degen: bool = False,
    n_per: int = 0,
) -> dict[str, Path]:
    _set_style()
    r = result.fit.residuals
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    # Residuals over time.
    axes[0].plot(r.index, r.values, lw=1.0)
    axes[0].axhline(0.0, color="k", lw=0.6, alpha=0.7)
    axes[0].set_title("Residuals over time")
    axes[0].set_xlabel("timestamp (UTC)")
    axes[0].set_ylabel("residual")
    axes[0].grid(True, alpha=0.4)
    # Residual histogram + KDE.
    sns.histplot(r.values, kde=True, ax=axes[1], bins=20)
    axes[1].set_title("Residual distribution")
    axes[1].set_xlabel("residual")
    suptitle = f"{result.ticker} — ARDL{result.fit.spec.as_tuple()} residuals"
    if is_degen:
        suptitle = f"⚠️ DEGENERATE RV (N={n_per}) — {suptitle}"
    fig.suptitle(suptitle)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    if is_degen:
        _stamp_degenerate(fig, n_per)
    path = plots_dir / "residuals.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return {"residuals_png": path}
