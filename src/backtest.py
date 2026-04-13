"""
backtest — Out-of-sample evaluation of an ARDL specification.

Why this module
---------------
The headline ARDL fit reports *in-sample* R², adj R², AIC/BIC. Those
numbers are necessary but not sufficient: a flexible-enough model can
overfit any 30-observation sample. The honest test is whether the
selected spec, with its coefficients fitted on a *training* slice,
generates predictions that are better than chance on a *held-out* test
slice.

What this does
--------------
:func:`run_backtest` takes a feature frame and an :class:`ARDLSpec`,
splits the post-warm-up rows into ``train_frac`` train + the rest
test, fits OLS on train, predicts on test, and returns a
:class:`BacktestResult` with both the raw series (for plotting) and
a basket of metrics:

* ``r2_oos``      — coefficient of determination on test, vs the test mean
* ``r2_vs_naive`` — vs the persistence baseline ŷ_t = y_{t-1}
* ``rmse_test``, ``mae_test`` — on the model's transformed scale
* ``rmse_test_raw``, ``mae_test_raw`` — back-transformed to RV units
* ``direction_accuracy`` — fraction of test points where the model
  correctly predicted whether y rose or fell from y_{t-1}

Caveat (documented honestly)
----------------------------
We use the spec already selected on the *full* sample, not a spec
re-selected on train alone. This is mildly leaky (the integer lag
order saw the test set), but the leakage is small and re-selecting
lags inside every backtest would 100× the runtime. The coefficients
themselves are clean — they only ever see train rows.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
import pandas as pd
import statsmodels.api as sm

from src.model.ardl import ARDLSpec, build_design_matrix

logger = logging.getLogger(__name__)


# ── Result container ────────────────────────────────────────────────────────


@dataclass
class BacktestResult:
    """Output of :func:`run_backtest`."""

    spec: ARDLSpec
    train_frac: float
    n_train: int
    n_test: int
    lhs_transform: str

    # Coefficients fitted on train only.
    coef_train: pd.Series

    # Series on the model's *transformed* scale (e.g. log1p RV).
    train_actual: pd.Series
    train_fitted: pd.Series
    test_actual: pd.Series
    test_pred: pd.Series

    # Series back-transformed to the original RV scale (for the raw plot).
    test_actual_raw: pd.Series
    test_pred_raw: pd.Series

    # In-sample (train) metrics — sanity check.
    rmse_train: float
    mae_train: float
    r2_train: float

    # Out-of-sample (test) metrics — the headline numbers.
    rmse_test: float
    mae_test: float
    r2_oos: float
    r2_vs_naive: float
    direction_accuracy: float

    # Out-of-sample metrics on the raw RV scale.
    rmse_test_raw: float
    mae_test_raw: float

    @property
    def beats_naive(self) -> bool:
        """True iff the model has lower MSE than the persistence baseline."""
        return self.r2_vs_naive > 0


# ── Metric helpers ──────────────────────────────────────────────────────────


def _rmse(actual: pd.Series, pred: pd.Series) -> float:
    return float(np.sqrt(np.mean((actual.to_numpy() - pred.to_numpy()) ** 2)))


def _mae(actual: pd.Series, pred: pd.Series) -> float:
    return float(np.mean(np.abs(actual.to_numpy() - pred.to_numpy())))


def _r2_vs_mean(actual: pd.Series, pred: pd.Series) -> float:
    a = actual.to_numpy()
    p = pred.to_numpy()
    ss_res = float(np.sum((a - p) ** 2))
    ss_tot = float(np.sum((a - a.mean()) ** 2))
    if ss_tot <= 0.0:
        return float("nan")
    return 1.0 - ss_res / ss_tot


# ── Main entry point ────────────────────────────────────────────────────────


def run_backtest(
    features: pd.DataFrame,
    spec: Any,
    *,
    train_frac: float = 0.8,
    lhs_transform: str = "log1p",
    design_matrix_fn: Callable | None = None,
) -> BacktestResult:
    """Fit on the first ``train_frac`` of usable rows, predict the rest.

    The split happens *after* the design-matrix builder has done its
    leading-NaN trim and lag warm-up drop, so train and test rows are
    both well-formed and contiguous in trading time.

    Args:
        features: Feature frame compatible with the chosen design-matrix
            builder.
        spec: The lag specification to evaluate. Must expose
            ``.n_coefficients`` and ``.as_tuple()`` (both
            :class:`ARDLSpec` and :class:`ReverseARDLSpec` do).
        train_frac: Fraction of usable rows in the training slice.
            Clamped so that train has at least ``spec.n_coefficients + 1``
            rows and test has at least 3.
        lhs_transform: Forwarded to the default design-matrix builder
            (forward model). Ignored when ``design_matrix_fn`` is given.
        design_matrix_fn: Optional callable
            ``(features, spec) -> (y, X, n_dropped)``. When ``None``
            (default), uses the forward model's
            :func:`build_design_matrix` with ``lhs_transform``. The
            reverse model passes a partial of
            :func:`build_reverse_design_matrix`.

    Returns:
        A :class:`BacktestResult` with the fitted train coefficients,
        train/test series, and the full metric basket.

    Raises:
        ValueError: If the post-warm-up sample is too small to support
            both a fittable train slice and ≥3 test points.
    """
    if not (0.05 <= train_frac <= 0.95):
        raise ValueError(f"train_frac must be in [0.05, 0.95], got {train_frac}")

    if design_matrix_fn is not None:
        y, X, _ = design_matrix_fn(features, spec)
    else:
        y, X, _ = build_design_matrix(features, spec, lhs_transform=lhs_transform)
    n = len(y)

    n_min_train = spec.n_coefficients + 1
    n_train = int(round(n * train_frac))
    n_train = max(n_min_train, min(n_train, n - 3))
    n_test = n - n_train
    if n_test < 3:
        raise ValueError(
            f"too few rows to backtest: n={n}, n_train={n_train}, n_test={n_test} "
            f"(need ≥{n_min_train} train and ≥3 test)"
        )

    y_train, y_test = y.iloc[:n_train], y.iloc[n_train:]
    X_train, X_test = X.iloc[:n_train], X.iloc[n_train:]

    model = sm.OLS(y_train, X_train).fit()
    coef_train = pd.Series(model.params, name="coef_train")

    train_fitted = pd.Series(model.predict(X_train), index=y_train.index, name="train_fit")
    test_pred = pd.Series(model.predict(X_test), index=y_test.index, name="test_pred")

    # ── Persistence baseline: predict y_{t-1} for each test point.
    # The very first test point uses the last train value as its "prior".
    prev_y_values = np.concatenate([[y_train.iloc[-1]], y_test.iloc[:-1].to_numpy()])
    prev_y = pd.Series(prev_y_values, index=y_test.index, name="prev_y")

    naive_resid_sq = float(np.sum((y_test.to_numpy() - prev_y.to_numpy()) ** 2))
    model_resid_sq = float(np.sum((y_test.to_numpy() - test_pred.to_numpy()) ** 2))
    if naive_resid_sq > 0:
        r2_vs_naive = 1.0 - model_resid_sq / naive_resid_sq
    else:
        r2_vs_naive = float("nan")

    actual_change = y_test.to_numpy() - prev_y.to_numpy()
    pred_change = test_pred.to_numpy() - prev_y.to_numpy()
    nonzero_mask = (actual_change != 0) | (pred_change != 0)
    if nonzero_mask.any():
        same_sign = (np.sign(actual_change[nonzero_mask])
                     == np.sign(pred_change[nonzero_mask]))
        direction_accuracy = float(same_sign.mean())
    else:
        direction_accuracy = float("nan")

    # ── Back-transform for the raw-scale plot.
    if lhs_transform == "log1p":
        test_actual_raw = pd.Series(
            np.expm1(y_test.to_numpy()), index=y_test.index, name="rv_actual",
        )
        test_pred_raw = pd.Series(
            np.expm1(test_pred.to_numpy()), index=y_test.index, name="rv_pred",
        )
    else:
        test_actual_raw = y_test.rename("rv_actual")
        test_pred_raw = test_pred.rename("rv_pred")

    rmse_train = _rmse(y_train, train_fitted)
    rmse_test = _rmse(y_test, test_pred)
    mae_train = _mae(y_train, train_fitted)
    mae_test = _mae(y_test, test_pred)
    r2_train = _r2_vs_mean(y_train, train_fitted)
    r2_oos = _r2_vs_mean(y_test, test_pred)
    rmse_test_raw = _rmse(test_actual_raw, test_pred_raw)
    mae_test_raw = _mae(test_actual_raw, test_pred_raw)

    logger.info(
        "backtest spec=%s train_frac=%.2f n_train=%d n_test=%d "
        "R²_oos=%.4f R²_vs_naive=%.4f dir_acc=%.2f rmse_test=%.5g",
        spec.as_tuple(), train_frac, n_train, n_test,
        r2_oos, r2_vs_naive, direction_accuracy, rmse_test,
    )

    return BacktestResult(
        spec=spec,
        train_frac=train_frac,
        n_train=n_train,
        n_test=n_test,
        lhs_transform=lhs_transform,
        coef_train=coef_train,
        train_actual=y_train,
        train_fitted=train_fitted,
        test_actual=y_test,
        test_pred=test_pred,
        test_actual_raw=test_actual_raw,
        test_pred_raw=test_pred_raw,
        rmse_train=rmse_train,
        mae_train=mae_train,
        r2_train=r2_train,
        rmse_test=rmse_test,
        mae_test=mae_test,
        r2_oos=r2_oos,
        r2_vs_naive=r2_vs_naive,
        direction_accuracy=direction_accuracy,
        rmse_test_raw=rmse_test_raw,
        mae_test_raw=mae_test_raw,
    )


# ── Plotting ────────────────────────────────────────────────────────────────


def write_backtest_plot(
    result: BacktestResult,
    out_path,
    *,
    title: str = "",
    dpi: int = 110,
) -> None:
    """Render the standard backtest plot to ``out_path`` (PNG).

    Two stacked panels:
        1. Train fit + test prediction overlaid on actuals, with a
           vertical line at the train/test boundary.
        2. One-step residuals over time, color-coded train vs test.
    """
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 6.5), sharex=True)

    # Panel 1: actual + fit + prediction
    full_actual = pd.concat([result.train_actual, result.test_actual])
    ax1.plot(
        full_actual.index, full_actual.values,
        color="#1f1f1f", linewidth=1.4, label="actual (log1p RV)",
    )
    ax1.plot(
        result.train_fitted.index, result.train_fitted.values,
        color="#1f77b4", linewidth=1.2, linestyle="--",
        label=f"train fit (n={result.n_train})",
    )
    ax1.plot(
        result.test_pred.index, result.test_pred.values,
        color="#d62728", linewidth=1.4, linestyle="--",
        label=f"test prediction (n={result.n_test})",
    )
    boundary = result.test_actual.index[0]
    ax1.axvline(boundary, color="grey", linestyle=":", linewidth=1.0)
    ax1.set_ylabel("log1p(RealizedVar)")
    ax1.set_title(
        title
        or f"Backtest — ARDL{result.spec.as_tuple()} "
           f"(train {result.train_frac:.0%}, R²_oos={result.r2_oos:.3f}, "
           f"R²_vs_naive={result.r2_vs_naive:.3f})"
    )
    ax1.legend(loc="best", fontsize=8)
    ax1.grid(alpha=0.3)

    # Panel 2: residuals
    train_resid = result.train_actual - result.train_fitted
    test_resid = result.test_actual - result.test_pred
    ax2.axhline(0.0, color="grey", linewidth=0.8)
    ax2.plot(
        train_resid.index, train_resid.values,
        color="#1f77b4", linewidth=1.0, label="train residuals",
    )
    ax2.plot(
        test_resid.index, test_resid.values,
        color="#d62728", linewidth=1.4, label="test residuals",
    )
    ax2.axvline(boundary, color="grey", linestyle=":", linewidth=1.0)
    ax2.set_ylabel("residual")
    ax2.set_xlabel("timestamp (UTC)")
    ax2.legend(loc="best", fontsize=8)
    ax2.grid(alpha=0.3)

    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
