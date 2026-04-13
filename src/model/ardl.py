"""
ardl — ARDL specification, OLS estimation, and diagnostics.

Role
----
Estimates the Autoregressive Distributed Lag (ARDL) model:

    y_t = alpha
        + sum_{i=1}^{p} beta_i  * RealizedVar_{t-i}
        + sum_{j=0}^{q} gamma_j * NewsVar_{t-j}
        + sum_{k=0}^{r} delta_k * Entropy_{t-k}
        + sum_{l=0}^{s} lambda_l * ExpectedValue_{t-l}
        + eps_t

where ``y_t`` is ``log1p(RealizedVar_t)`` under the default LHS transform
(D-023) and ``(p, q, r, s)`` are the per-regressor-group lag orders chosen
by :mod:`src.model.lag_select`.

Design decisions
----------------
- **D-019** — ExpectedValue is the fourth regressor group (lag order ``s``).
- **D-020** — Lag ceilings tightened to ``(p=5, q=3, r=3, s=3)`` for the
  168-observation dev-mode sample.
- **D-021** — Default robust SE is Newey-West HAC; HC3 and nonrobust are
  exposed via ``cfg.model.se_type``.
- **D-022** — Leading NaN rows are trimmed before the fit; interior NaNs
  raise ``ValueError``.
- **D-023** — LHS is ``log1p(RV)`` by default (config key
  ``cfg.model.lhs_transform``). ``ARDLFitResult.predict_rv`` back-transforms
  with ``expm1`` for forecasts on the original RV scale.
- **D-024** — We build the design matrix explicitly and fit with
  :class:`statsmodels.regression.linear_model.OLS` rather than
  :class:`statsmodels.tsa.ardl.ARDL` (which forces a single shared max lag
  across all distributed-lag regressors).
- **D-025** — ``fit_ardl`` and ``build_design_matrix`` are pure functions:
  calling them twice on different row slices produces independent results.
  This keeps the API walk-forward-ready for a future backtesting phase.

Implemented in: Phase 3
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.regression.linear_model import RegressionResultsWrapper
from statsmodels.stats.diagnostic import (
    acorr_breusch_godfrey,
    het_breuschpagan,
)
from statsmodels.stats.stattools import durbin_watson

from src.utils.validation import validate_aligned_features
from src.utils.time_grid import TimeGrid

logger = logging.getLogger(__name__)

SEType = Literal["hac", "hc3", "nonrobust"]
LHSTransform = Literal["log1p", "none"]

_VALID_SE_TYPES: frozenset[str] = frozenset({"hac", "hc3", "nonrobust"})
_VALID_LHS_TRANSFORMS: frozenset[str] = frozenset({"log1p", "none"})

# Names of the four regressor groups in a fixed order. The design matrix
# column order mirrors this ordering so callers can slice coefficients
# deterministically.
REGRESSOR_GROUPS: tuple[str, ...] = (
    "realized_var",
    "news_var",
    "entropy",
    "expected_value",
)


# ── Specification container ──────────────────────────────────────────────


@dataclass(frozen=True)
class ARDLSpec:
    """Immutable ARDL lag specification.

    Attributes:
        p: Number of autoregressive lags of ``realized_var`` (``1..p``).
            ``p = 0`` means no AR term.
        q: Number of distributed lags of ``news_var`` (``0..q``, inclusive
            of the contemporaneous term).
        r: Number of distributed lags of ``entropy`` (``0..r``).
        s: Number of distributed lags of ``expected_value`` (``0..s``).
    """

    p: int
    q: int
    r: int
    s: int

    def __post_init__(self) -> None:
        for name in ("p", "q", "r", "s"):
            val = getattr(self, name)
            if not isinstance(val, int) or val < 0:
                raise ValueError(f"{name} must be a non-negative int, got {val!r}")

    @property
    def max_lag(self) -> int:
        """Largest lag appearing anywhere in the spec (drives warm-up drop)."""
        return max(self.p, self.q, self.r, self.s)

    @property
    def n_coefficients(self) -> int:
        """Number of columns in the design matrix including the intercept."""
        return 1 + self.p + (self.q + 1) + (self.r + 1) + (self.s + 1)

    def as_tuple(self) -> tuple[int, int, int, int]:
        return (self.p, self.q, self.r, self.s)


# ── Result container ─────────────────────────────────────────────────────


@dataclass
class DiagnosticBundle:
    """Residual diagnostics for a fitted ARDL."""

    durbin_watson: float
    breusch_godfrey_lm: float
    breusch_godfrey_p: float
    breusch_pagan_lm: float
    breusch_pagan_p: float
    n_obs: int
    n_params: int


@dataclass
class ARDLFitResult:
    """Outcome of :func:`fit_ardl` — coefficients, SEs, diagnostics, metadata."""

    spec: ARDLSpec
    coefficients: pd.Series  # indexed by column name
    std_errors: pd.Series
    t_values: pd.Series
    p_values: pd.Series
    r_squared: float
    adj_r_squared: float
    aic: float
    bic: float
    hqic: float
    log_likelihood: float
    residuals: pd.Series
    fitted: pd.Series
    y: pd.Series  # the LHS used in the fit (post-transform)
    design: pd.DataFrame  # the design matrix after trimming + warm-up drop
    se_type: SEType
    lhs_transform: LHSTransform
    hac_maxlags: int | None
    n_leading_dropped: int
    diagnostics: DiagnosticBundle
    statsmodels_result: RegressionResultsWrapper = field(repr=False)

    # ---- Reporting helpers ----

    def summary_frame(self) -> pd.DataFrame:
        """Coefficient table as a tidy DataFrame (coef, se, t, p)."""
        return pd.DataFrame(
            {
                "coef": self.coefficients,
                "std_err": self.std_errors,
                "t": self.t_values,
                "p": self.p_values,
            }
        )

    def predict_rv(self) -> pd.Series:
        """Back-transform fitted values onto the original RV scale."""
        if self.lhs_transform == "log1p":
            rv = np.expm1(self.fitted.to_numpy())
        elif self.lhs_transform == "none":
            rv = self.fitted.to_numpy()
        else:  # pragma: no cover - guarded at fit time
            raise ValueError(f"unknown lhs_transform: {self.lhs_transform!r}")
        return pd.Series(rv, index=self.fitted.index, name="realized_var_hat")

    def lag_group_coefs(self, group: str) -> pd.Series:
        """Return the coefficients belonging to one of ``REGRESSOR_GROUPS``."""
        if group not in REGRESSOR_GROUPS:
            raise ValueError(
                f"group must be one of {REGRESSOR_GROUPS}, got {group!r}"
            )
        mask = self.coefficients.index.str.startswith(f"{group}_L")
        return self.coefficients[mask]


# ── Design-matrix construction ───────────────────────────────────────────


def build_design_matrix(
    features: pd.DataFrame,
    spec: ARDLSpec,
    *,
    lhs_transform: LHSTransform = "log1p",
) -> tuple[pd.Series, pd.DataFrame, int]:
    """Build ``(y, X)`` from a fully-aligned feature frame under ``spec``.

    This is a **pure function**: it does not consult the config, does not
    mutate ``features``, and can be called on any row slice (including
    arbitrary rolling windows, which is the future walk-forward entry
    point — see D-025).

    Args:
        features: A DataFrame indexed by grid right-edges with the four
            required columns ``realized_var``, ``news_var``, ``entropy``,
            ``expected_value``. Leading NaN blocks (dev-mode artefact) are
            trimmed here; interior NaNs raise ``ValueError``.
        spec: The :class:`ARDLSpec` fixing the per-group lag orders.
        lhs_transform: LHS transform to apply to ``realized_var``.
            ``"log1p"`` (default) applies ``log(1 + RV)``; ``"none"`` keeps
            RV raw.

    Returns:
        ``(y, X, n_leading_dropped)`` where ``y`` is a pandas Series, ``X``
        a DataFrame whose first column is ``const`` and whose remaining
        columns are named ``{group}_L{lag}`` in the order
        :data:`REGRESSOR_GROUPS`, and ``n_leading_dropped`` is the number
        of leading NaN rows removed before the lag warm-up.

    Raises:
        ValueError: If required columns are missing, if interior NaNs
            appear after trimming leading NaNs, or if the surviving sample
            has fewer rows than coefficients.
    """
    if lhs_transform not in _VALID_LHS_TRANSFORMS:
        raise ValueError(
            f"lhs_transform must be one of {sorted(_VALID_LHS_TRANSFORMS)}, "
            f"got {lhs_transform!r}"
        )
    missing = [c for c in REGRESSOR_GROUPS if c not in features.columns]
    if missing:
        raise ValueError(
            f"features DataFrame missing required columns: {missing}; "
            f"got columns {list(features.columns)}"
        )
    if not isinstance(features.index, pd.DatetimeIndex):
        raise ValueError(
            f"features must be indexed by DatetimeIndex, "
            f"got {type(features.index).__name__}"
        )

    frame = features[list(REGRESSOR_GROUPS)].copy()

    # ---- D-022: trim leading NaN block, forbid interior NaN ----
    n_rows = len(frame)
    nan_any = frame.isna().any(axis=1).to_numpy()
    if nan_any.all():
        raise ValueError("features DataFrame has no fully non-NaN rows")
    first_clean = int(np.argmax(~nan_any))  # first False (non-NaN)
    n_leading_dropped = first_clean
    if n_leading_dropped > 0:
        logger.info(
            "ARDL: trimming %d leading NaN row(s); first clean row = %s",
            n_leading_dropped,
            frame.index[first_clean],
        )
    frame = frame.iloc[first_clean:]
    if frame.isna().any().any():
        n_interior = int(frame.isna().any(axis=1).sum())
        raise ValueError(
            f"features DataFrame has {n_interior} interior NaN row(s) "
            f"after trimming the leading block; interior NaNs are forbidden "
            f"(see DECISIONS.md D-022)"
        )

    # ---- LHS ----
    rv_raw = frame["realized_var"].astype(float)
    if lhs_transform == "log1p":
        if (rv_raw < 0).any():
            raise ValueError(
                "realized_var contains negative values; cannot apply log1p"
            )
        y_full = np.log1p(rv_raw)
    else:
        y_full = rv_raw
    y_full = y_full.rename("y")

    # ---- RHS columns in the fixed group order ----
    columns: dict[str, pd.Series] = {}
    # (a) AR term — lags 1..p of RV on its raw scale (D-019/D-020).
    # Note: we lag the *raw* RV (or the transformed LHS? see below).
    # For interpretability and because AR(log RV) vs AR(RV) is a modelling
    # choice, we lag the post-transform LHS so AR coefficients are on the
    # same scale as y. That is the standard treatment when the LHS is
    # transformed.
    for i in range(1, spec.p + 1):
        columns[f"realized_var_L{i}"] = y_full.shift(i)
    # (b) Distributed lags of the remaining groups, lagged on raw scale.
    for lag in range(spec.q + 1):
        columns[f"news_var_L{lag}"] = frame["news_var"].astype(float).shift(lag)
    for lag in range(spec.r + 1):
        columns[f"entropy_L{lag}"] = frame["entropy"].astype(float).shift(lag)
    for lag in range(spec.s + 1):
        columns[f"expected_value_L{lag}"] = (
            frame["expected_value"].astype(float).shift(lag)
        )

    X = pd.DataFrame(columns, index=frame.index)
    # Constant first.
    X.insert(0, "const", 1.0)

    # ---- Warm-up drop: rows with any NaN from the .shift() calls ----
    y_aligned, X_aligned = y_full.align(X, join="inner", axis=0)
    warm_mask = X_aligned.notna().all(axis=1) & y_aligned.notna()
    X_aligned = X_aligned[warm_mask]
    y_aligned = y_aligned[warm_mask]

    if len(y_aligned) < spec.n_coefficients:
        raise ValueError(
            f"effective sample size {len(y_aligned)} is smaller than "
            f"n_coefficients={spec.n_coefficients} for spec {spec.as_tuple()}; "
            f"original rows={n_rows}, leading dropped={n_leading_dropped}, "
            f"warm-up drop={spec.max_lag}"
        )

    # Sanity: warm-up drop should equal spec.max_lag.
    expected_warm = spec.max_lag
    actual_warm = len(frame) - len(y_aligned)
    if actual_warm != expected_warm:  # pragma: no cover - defensive
        logger.debug(
            "ARDL warm-up drop = %d rows (spec.max_lag = %d)",
            actual_warm, expected_warm,
        )

    return y_aligned, X_aligned, n_leading_dropped


# ── Estimation ───────────────────────────────────────────────────────────


def _newey_west_maxlags(n: int) -> int:
    """Newey-West (1994) lag-truncation rule of thumb, capped at ``n // 4``."""
    if n < 4:
        return 0
    rule = int(math.floor(4 * (n / 100.0) ** (2.0 / 9.0)))
    return max(0, min(rule, n // 4))


def _hqic(log_likelihood: float, n: int, k: int) -> float:
    """Hannan-Quinn information criterion.

    HQIC = -2·ln L + 2·k·ln(ln(n)). ``statsmodels.OLSResults`` exposes
    ``aic`` and ``bic`` but not ``hqic``, so we compute it here from the
    log-likelihood. Requires ``n > e`` so that ``log(log(n)) > 0``; at
    smaller samples the penalty collapses toward zero or goes negative,
    so we clamp ``log(log(n))`` at 0.0 in that (unused) corner.
    """
    if n <= math.e:
        loglog = 0.0
    else:
        loglog = math.log(math.log(n))
    return float(-2.0 * log_likelihood + 2.0 * k * loglog)


# ── Shared OLS core (used by both forward and reverse models) ────────────


@dataclass
class _OLSCoreResult:
    """Internal result from :func:`_fit_ols_core`.

    Carries everything a model-specific wrapper needs to build its own
    result container, without being tied to any particular spec type.
    """

    statsmodels_result: RegressionResultsWrapper
    coefficients: pd.Series
    std_errors: pd.Series
    t_values: pd.Series
    p_values: pd.Series
    r_squared: float
    adj_r_squared: float
    aic: float
    bic: float
    hqic: float
    log_likelihood: float
    residuals: pd.Series
    fitted: pd.Series
    diagnostics: DiagnosticBundle
    se_type: SEType
    hac_maxlags: int | None


def _fit_ols_core(
    y: pd.Series,
    X: pd.DataFrame,
    *,
    se_type: SEType = "hac",
    hac_maxlags: int | None = None,
    compute_diagnostics: bool = True,
) -> _OLSCoreResult:
    """Fit OLS with robust SEs, compute diagnostics and HQIC.

    This is the shared estimation core used by both the forward ARDL
    (:func:`fit_ardl`) and the reverse ARDL
    (:func:`src.model.reverse.fit.fit_reverse_ardl`). It is intentionally
    model-agnostic: it takes ``(y, X)`` rather than a feature frame + spec.

    Args:
        y: LHS series (already transformed if applicable).
        X: Design matrix (must include a constant column).
        se_type: Robust SE type — ``"hac"``, ``"hc3"``, or ``"nonrobust"``.
        hac_maxlags: Override for Newey-West lag truncation.
        compute_diagnostics: If False, skip DW/BG/BP tests.

    Returns:
        An :class:`_OLSCoreResult` with all estimation outputs.
    """
    if se_type not in _VALID_SE_TYPES:
        raise ValueError(
            f"se_type must be one of {sorted(_VALID_SE_TYPES)}, got {se_type!r}"
        )

    model = sm.OLS(y, X, hasconst=True)

    used_hac_maxlags: int | None = None
    if se_type == "hac":
        if hac_maxlags is None:
            used_hac_maxlags = _newey_west_maxlags(len(y))
        else:
            used_hac_maxlags = int(hac_maxlags)
        result = model.fit(
            cov_type="HAC",
            cov_kwds={"maxlags": used_hac_maxlags, "use_correction": True},
        )
    elif se_type == "hc3":
        result = model.fit(cov_type="HC3")
    else:  # nonrobust
        result = model.fit()

    coefs = pd.Series(result.params, name="coef")
    ses = pd.Series(result.bse, name="std_err")
    ts = pd.Series(result.tvalues, name="t")
    ps = pd.Series(result.pvalues, name="p")

    fitted = pd.Series(result.fittedvalues, index=y.index, name="fitted")
    residuals = pd.Series(result.resid, index=y.index, name="residual")

    if compute_diagnostics:
        diagnostics = _compute_diagnostics(result, X)
    else:
        diagnostics = DiagnosticBundle(
            durbin_watson=float("nan"),
            breusch_godfrey_lm=float("nan"),
            breusch_godfrey_p=float("nan"),
            breusch_pagan_lm=float("nan"),
            breusch_pagan_p=float("nan"),
            n_obs=int(result.nobs),
            n_params=int(X.shape[1]),
        )

    hqic_value = _hqic(
        log_likelihood=float(result.llf),
        n=int(result.nobs),
        k=int(X.shape[1]),
    )

    return _OLSCoreResult(
        statsmodels_result=result,
        coefficients=coefs,
        std_errors=ses,
        t_values=ts,
        p_values=ps,
        r_squared=float(result.rsquared),
        adj_r_squared=float(result.rsquared_adj),
        aic=float(result.aic),
        bic=float(result.bic),
        hqic=hqic_value,
        log_likelihood=float(result.llf),
        residuals=residuals,
        fitted=fitted,
        diagnostics=diagnostics,
        se_type=se_type,
        hac_maxlags=used_hac_maxlags,
    )


# ── Forward ARDL estimation ─────────────────────────────────────────────


def fit_ardl(
    features: pd.DataFrame,
    spec: ARDLSpec,
    *,
    se_type: SEType = "hac",
    lhs_transform: LHSTransform = "log1p",
    hac_maxlags: int | None = None,
    compute_diagnostics: bool = True,
) -> ARDLFitResult:
    """Fit an ARDL(p,q,r,s) model with OLS on a built design matrix.

    Pure function (D-025): no hidden state, safe to call on arbitrary row
    slices of ``features`` for future walk-forward backtesting.

    Args:
        features: Aligned feature frame with columns ``realized_var``,
            ``news_var``, ``entropy``, ``expected_value``. Leading NaN
            rows are trimmed automatically (D-022).
        spec: The :class:`ARDLSpec` fixing the lag orders.
        se_type: Robust SE type — ``"hac"`` (default, Newey-West),
            ``"hc3"``, or ``"nonrobust"`` (synthetic-DGP unit tests).
        lhs_transform: LHS transform — ``"log1p"`` (default, D-023) or
            ``"none"``.
        hac_maxlags: Override for the Newey-West lag truncation. If ``None``
            and ``se_type="hac"``, uses :func:`_newey_west_maxlags`.
        compute_diagnostics: If ``False``, skip Breusch-Godfrey /
            Breusch-Pagan / Durbin-Watson computation and set the
            :class:`DiagnosticBundle` fields to ``NaN``. Used by
            :mod:`src.model.lag_select` to keep the inner loop fast.

    Returns:
        An :class:`ARDLFitResult` with coefficients, diagnostics, and the
        raw :class:`statsmodels` result object for advanced inspection.

    Raises:
        ValueError: On unknown ``se_type``, malformed ``features``, or an
            effective sample too small for ``spec``.
    """
    y, X, n_leading_dropped = build_design_matrix(
        features, spec, lhs_transform=lhs_transform
    )

    core = _fit_ols_core(
        y, X,
        se_type=se_type,
        hac_maxlags=hac_maxlags,
        compute_diagnostics=compute_diagnostics,
    )

    logger.info(
        "ARDL fit: spec=%s n=%d k=%d R2=%.4f adjR2=%.4f "
        "AIC=%.2f BIC=%.2f HQIC=%.2f se=%s%s",
        spec.as_tuple(),
        int(core.statsmodels_result.nobs),
        int(X.shape[1]),
        core.r_squared,
        core.adj_r_squared,
        core.aic,
        core.bic,
        core.hqic,
        se_type,
        f" hac_maxlags={core.hac_maxlags}" if se_type == "hac" else "",
    )

    return ARDLFitResult(
        spec=spec,
        coefficients=core.coefficients,
        std_errors=core.std_errors,
        t_values=core.t_values,
        p_values=core.p_values,
        r_squared=core.r_squared,
        adj_r_squared=core.adj_r_squared,
        aic=core.aic,
        bic=core.bic,
        hqic=core.hqic,
        log_likelihood=core.log_likelihood,
        residuals=core.residuals,
        fitted=core.fitted,
        y=y,
        design=X,
        se_type=se_type,
        lhs_transform=lhs_transform,
        hac_maxlags=core.hac_maxlags,
        n_leading_dropped=n_leading_dropped,
        diagnostics=core.diagnostics,
        statsmodels_result=core.statsmodels_result,
    )


def _compute_diagnostics(
    result: RegressionResultsWrapper,
    X: pd.DataFrame,
) -> DiagnosticBundle:
    """Durbin-Watson, Breusch-Godfrey, and Breusch-Pagan diagnostics."""
    resid = np.asarray(result.resid)
    dw = float(durbin_watson(resid))
    # BG with a small fixed lag (4) for residual autocorrelation.
    bg_nlags = max(1, min(4, len(resid) // 5))
    try:
        bg_lm, bg_p, _, _ = acorr_breusch_godfrey(result, nlags=bg_nlags)
    except Exception:  # pragma: no cover - defensive
        bg_lm, bg_p = float("nan"), float("nan")
    try:
        bp_lm, bp_p, _, _ = het_breuschpagan(resid, X.to_numpy())
    except Exception:  # pragma: no cover - defensive
        bp_lm, bp_p = float("nan"), float("nan")
    return DiagnosticBundle(
        durbin_watson=dw,
        breusch_godfrey_lm=float(bg_lm),
        breusch_godfrey_p=float(bg_p),
        breusch_pagan_lm=float(bp_lm),
        breusch_pagan_p=float(bp_p),
        n_obs=int(result.nobs),
        n_params=int(X.shape[1]),
    )


# ── Config-driven convenience entry point ───────────────────────────────


def fit_ardl_from_config(
    features: pd.DataFrame,
    cfg: dict,
    *,
    spec: ARDLSpec,
    grid: TimeGrid | None = None,
) -> ARDLFitResult:
    """Config-driven wrapper around :func:`fit_ardl`.

    Reads ``cfg['model']['se_type']`` and ``cfg['model']['lhs_transform']``
    and forwards the rest to :func:`fit_ardl`. If ``grid`` is supplied, the
    feature frame is first validated against it via
    :func:`validate_aligned_features`.

    Args:
        features: Aligned feature DataFrame. Must contain the four
            required columns (will be validated by ``build_design_matrix``).
        cfg: Parsed config dict.
        spec: Lag specification to fit. Typically produced by
            :func:`src.model.lag_select.select_lags_from_config`.
        grid: Optional :class:`TimeGrid` for a pre-fit index sanity check.

    Returns:
        An :class:`ARDLFitResult`.

    Raises:
        ValueError: On malformed config, malformed features, or spec too
            large for the surviving sample.
    """
    model_cfg = cfg.get("model") or {}
    se_type = model_cfg.get("se_type", "hac")
    lhs_transform = model_cfg.get("lhs_transform", "log1p")
    if grid is not None:
        required = [c for c in REGRESSOR_GROUPS if c in features.columns]
        validate_aligned_features(
            grid, *[features[c].rename(c) for c in required]
        )
    return fit_ardl(
        features,
        spec,
        se_type=se_type,
        lhs_transform=lhs_transform,
    )
