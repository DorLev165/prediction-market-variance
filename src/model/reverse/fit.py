"""
fit — OLS estimation for the reverse ARDL model.

Uses the shared :func:`src.model.ardl._fit_ols_core` for the heavy
lifting (statsmodels OLS, robust SEs, diagnostics, HQIC) and wraps
results into a :class:`ReverseFitResult`.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import pandas as pd
from statsmodels.regression.linear_model import RegressionResultsWrapper

from src.model.ardl import (
    DiagnosticBundle,
    SEType,
    _fit_ols_core,
)
from src.model.reverse.design_matrix import build_reverse_design_matrix
from src.model.reverse.spec import REVERSE_REGRESSOR_GROUPS, ReverseARDLSpec

logger = logging.getLogger(__name__)


@dataclass
class ReverseFitResult:
    """Outcome of :func:`fit_reverse_ardl`."""

    spec: ReverseARDLSpec
    lhs_variable: str  # "delta_ev", "delta_entropy", or "ev_level"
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
    y: pd.Series
    design: pd.DataFrame
    se_type: SEType
    hac_maxlags: int | None
    n_leading_dropped: int
    diagnostics: DiagnosticBundle
    statsmodels_result: RegressionResultsWrapper = field(repr=False)

    def summary_frame(self) -> pd.DataFrame:
        """Coefficient table as a tidy DataFrame (coef, se, t, p)."""
        return pd.DataFrame({
            "coef": self.coefficients,
            "std_err": self.std_errors,
            "t": self.t_values,
            "p": self.p_values,
        })

    def lag_group_coefs(self, group: str) -> pd.Series:
        """Return the coefficients belonging to one regressor group."""
        if group not in REVERSE_REGRESSOR_GROUPS:
            raise ValueError(
                f"group must be one of {REVERSE_REGRESSOR_GROUPS}, "
                f"got {group!r}"
            )
        mask = self.coefficients.index.str.startswith(f"{group}_L")
        return self.coefficients[mask]


def fit_reverse_ardl(
    features: pd.DataFrame,
    spec: ReverseARDLSpec,
    *,
    se_type: SEType = "hac",
    lhs_column: str = "delta_ev",
    hac_maxlags: int | None = None,
    compute_diagnostics: bool = True,
) -> ReverseFitResult:
    """Fit the reverse ARDL via OLS on a built design matrix.

    Pure function: no hidden state, safe to call on arbitrary row slices.

    Args:
        features: Feature frame with columns ``[lhs_column, realized_var,
            log_return, abs_return]``.
        spec: The :class:`ReverseARDLSpec` fixing the lag orders.
        se_type: Robust SE type — ``"hac"`` (default), ``"hc3"``, or
            ``"nonrobust"``.
        lhs_column: Name of the LHS column (``"delta_ev"``,
            ``"delta_entropy"``, or ``"ev_level"``).
        hac_maxlags: Override for Newey-West lag truncation.
        compute_diagnostics: If False, skip DW/BG/BP tests.

    Returns:
        A :class:`ReverseFitResult`.
    """
    y, X, n_leading_dropped = build_reverse_design_matrix(
        features, spec, lhs_column=lhs_column,
    )

    core = _fit_ols_core(
        y, X,
        se_type=se_type,
        hac_maxlags=hac_maxlags,
        compute_diagnostics=compute_diagnostics,
    )

    logger.info(
        "reverse ARDL fit: spec=%s lhs=%s n=%d k=%d R2=%.4f adjR2=%.4f "
        "AIC=%.2f BIC=%.2f HQIC=%.2f se=%s%s",
        spec.as_tuple(),
        lhs_column,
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

    return ReverseFitResult(
        spec=spec,
        lhs_variable=lhs_column,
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
        hac_maxlags=core.hac_maxlags,
        n_leading_dropped=n_leading_dropped,
        diagnostics=core.diagnostics,
        statsmodels_result=core.statsmodels_result,
    )
