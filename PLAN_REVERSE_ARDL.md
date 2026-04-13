# Reverse ARDL Implementation Plan

## Goal

Build a reverse ARDL model that predicts **Polymarket probability movements**
from **stock data** — the causal inverse of the existing forward model
(which predicts stock RV from Polymarket features).

The forward model's key finding: Polymarket variables are NOT jointly
significant for any ticker in the Q4 GDP experiment. All explanatory power
comes from lagged RV (volatility clustering). The reverse model tests whether
the information flows the other way.

---

## Dependent Variables (LHS) — Run Two

### Primary: **ΔEV** (first-differenced expected value)

```
ΔEV_t = EV_t − EV_{t−1}
```

- Works for both binary and scalar markets (collapses to Δp_yes for binary)
- Captures directional belief shift
- Economically interpretable: "did the market's point estimate move?"

### Secondary: **ΔEntropy** (first-differenced Shannon entropy)

```
ΔH_t = H_t − H_{t−1}
```

- Captures *uncertainty resolution* regardless of direction
- The more novel question: does stock volatility predict whether prediction
  markets are *learning*?
- Complementary to ΔEV — together they answer both "which way?" and "how fast?"

Both are computed as simple first-differences of series already produced by
the existing feature pipeline.

Config key: `reverse_model.lhs_variable` → `"delta_ev"` (default) | `"delta_entropy"`

---

## Regressors (RHS) — Four Stock-Side Feature Groups

| Group | Column name | Description | Lag range | Rationale |
|-------|-------------|-------------|-----------|-----------|
| Autoregressive | `delta_lhs` | Lagged LHS (ΔEV or ΔH) | L1..p | Persistence in probability movements |
| Realized Variance | `realized_var` | 1-min stock RV from 1-sec bars | L0..q | Volatility = information arrival |
| Signed Return | `log_return` | 1-min log-return of the stock | L0..r | Directional price signal |
| Absolute Return | `abs_return` | |log_return| | L0..s | Unsigned information intensity |

All four are computable from the 1-sec bar data already fetched by `build_features`.

---

## Architecture — Reuse Existing Infrastructure

The reverse model reuses the existing estimation machinery with a new
design-matrix builder. It lives in `src/model/reverse/` to keep separation clean.

### New Files

```
src/
  features/
    stock_features.py      # minute-level log_return, abs_return from 1-sec bars
    polymarket_lhs.py      # first-difference computation for ΔEV, ΔH
  model/
    reverse/
      __init__.py
      spec.py              # ReverseARDLSpec dataclass
      design_matrix.py     # build_reverse_design_matrix
      fit.py               # fit_reverse_ardl (delegates to OLS, reuses diagnostics)
      lag_select.py         # select_reverse_lags (same grid-search pattern)
  reverse_experiment.py    # orchestrator (analogous to experiment.py)
```

### Modified Files

```
app.py                     # Streamlit UI: add model direction toggle
config.yaml                # Add reverse_model section
```

---

## Detailed Module Specifications

### 1. `src/features/stock_features.py` (NEW)

Compute minute-level stock features from 1-sec bars. The existing pipeline
already computes `realized_var` per minute; this module adds the two new series.

```python
def compute_minute_log_return(bars: pd.DataFrame) -> pd.Series:
    """
    Aggregate 1-sec bars into 1-min log-return.
    
    log_return_k = log(close_last_in_minute / close_last_in_prev_minute)
    
    Args:
        bars: DataFrame with DatetimeIndex and 'close' column (1-sec bars)
    Returns:
        pd.Series named "log_return", indexed by minute right-edges (UTC)
    """

def compute_minute_abs_return(minute_log_returns: pd.Series) -> pd.Series:
    """Absolute value of minute log-returns."""
    return minute_log_returns.abs().rename("abs_return")
```

**Implementation notes:**
- Group 1-sec bars by `ceil("1min")`, take last close per group
- Log-return = `np.log(close_grouped / close_grouped.shift(1))`
- First minute is NaN (from shift) — dropped downstream during NaN trim

**Tests (`tests/features/test_stock_features.py`):**
1. `test_minute_log_return_correct_values` — synthetic 120 1-sec bars → 2 returns
2. `test_minute_log_return_index_alignment` — right-edges match RV index
3. `test_abs_return_is_nonnegative`
4. `test_minute_log_return_handles_gaps` — missing seconds within a minute

### 2. `src/features/polymarket_lhs.py` (NEW)

Compute the first-differenced LHS variable.

```python
LHSVariable = Literal["delta_ev", "delta_entropy"]

def compute_polymarket_lhs(
    features: pd.DataFrame,
    lhs_variable: LHSVariable,
) -> pd.Series:
    """
    Compute first-differenced Polymarket LHS from the aligned feature frame.
    
    Args:
        features: DataFrame containing 'expected_value' and/or 'entropy' columns
        lhs_variable: which series to difference
    Returns:
        pd.Series named by lhs_variable (e.g., "delta_ev"), first row NaN
    """
```

**Implementation:**
```python
if lhs_variable == "delta_ev":
    return features["expected_value"].diff().rename("delta_ev")
elif lhs_variable == "delta_entropy":
    return features["entropy"].diff().rename("delta_entropy")
```

**Tests (`tests/features/test_polymarket_lhs.py`):**
1. `test_delta_ev_correctness` — known input → known output
2. `test_delta_entropy_correctness`
3. `test_first_row_is_nan`
4. `test_raises_on_missing_column`

### 3. `src/model/reverse/spec.py` (NEW)

```python
from __future__ import annotations
from dataclasses import dataclass

REVERSE_REGRESSOR_GROUPS: tuple[str, ...] = (
    "delta_lhs",      # autoregressive lags of the LHS
    "realized_var",   # stock RV
    "log_return",     # signed return
    "abs_return",     # absolute return
)

@dataclass(frozen=True)
class ReverseARDLSpec:
    """Lag orders for the reverse ARDL(p, q, r, s)."""
    p: int   # delta_lhs lags (1..p, autoregressive — no lag 0)
    q: int   # realized_var lags (0..q)
    r: int   # log_return lags (0..r)
    s: int   # abs_return lags (0..s)

    @property
    def max_lag(self) -> int:
        return max(self.p, self.q, self.r, self.s)

    @property
    def n_coefficients(self) -> int:
        """Total regressors including constant."""
        return 1 + self.p + (self.q + 1) + (self.r + 1) + (self.s + 1)

    def as_tuple(self) -> tuple[int, int, int, int]:
        return (self.p, self.q, self.r, self.s)
```

### 4. `src/model/reverse/design_matrix.py` (NEW)

```python
def build_reverse_design_matrix(
    features: pd.DataFrame,
    spec: ReverseARDLSpec,
    *,
    lhs_column: str = "delta_ev",
) -> tuple[pd.Series, pd.DataFrame, int]:
    """
    Build (y, X, n_dropped) for the reverse ARDL.

    features must contain columns:
        [lhs_column, realized_var, log_return, abs_return]

    LHS: features[lhs_column] (already first-differenced)
    RHS: const
         + delta_lhs_L{1..p}     (autoregressive, starts at L1)
         + realized_var_L{0..q}
         + log_return_L{0..r}
         + abs_return_L{0..s}

    No LHS transform — the first-differencing IS the stationarity transform.

    Returns:
        y: pd.Series (trimmed)
        X: pd.DataFrame with const + lag columns (trimmed)
        n_dropped: number of leading rows dropped for warm-up
    """
```

**Implementation follows the same pattern as `ardl.build_design_matrix`
(lines 200-335):**
1. Extract LHS column as y
2. For each regressor group, create shifted columns with `_L{lag}` suffix
3. delta_lhs starts at L1 (not L0 — can't use current value to predict itself)
4. realized_var, log_return, abs_return start at L0
5. Add constant column
6. Drop leading NaN rows from lagging
7. Return (y, X, n_dropped)

**Tests (`tests/model/reverse/test_design_matrix.py`):**
1. `test_column_names_match_spec` — verify exact column names for a given spec
2. `test_warm_up_rows_dropped` — n_dropped == spec.max_lag
3. `test_no_nans_in_output` — after trim, no NaN remains
4. `test_zero_lags_produces_only_constant` — ReverseARDLSpec(0,0,0,0)
5. `test_y_and_X_aligned` — same index

### 5. `src/model/reverse/fit.py` (NEW)

```python
from src.model.ardl import (
    SEType,
    DiagnosticBundle,
    _newey_west_maxlags,
    _compute_diagnostics,
    _hqic,
)

@dataclass
class ReverseFitResult:
    """Result container for the reverse ARDL fit."""
    spec: ReverseARDLSpec
    lhs_variable: str              # "delta_ev" or "delta_entropy"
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
        """Coefficients table with coef, std_err, t, p, significance stars."""

    def lag_group_coefs(self, group: str) -> pd.Series:
        """Extract coefficients for a given regressor group."""


def fit_reverse_ardl(
    features: pd.DataFrame,
    spec: ReverseARDLSpec,
    *,
    se_type: SEType = "hac",
    lhs_column: str = "delta_ev",
    hac_maxlags: int | None = None,
    compute_diagnostics: bool = True,
) -> ReverseFitResult:
    """
    Fit the reverse ARDL via OLS.

    Steps:
    1. build_reverse_design_matrix(features, spec, lhs_column=lhs_column)
    2. sm.OLS(y, X).fit() with HAC/HC3/nonrobust SEs
    3. Compute diagnostics (DW, BG, BP) via _compute_diagnostics
    4. Wrap into ReverseFitResult
    """
```

**Tests (`tests/model/reverse/test_fit.py`):**
1. `test_fit_reverse_known_dgp` — synthetic DGP with known coefficients,
   verify recovery within 2 SE
2. `test_fit_reverse_hac_vs_nonrobust` — HAC SEs >= nonrobust SEs
3. `test_diagnostics_computed` — DW ≈ 2 for well-specified DGP
4. `test_fit_reverse_no_diagnostics` — compute_diagnostics=False path

### 6. `src/model/reverse/lag_select.py` (NEW)

```python
from src.model.lag_select import Criterion, LagSelectionResult

@dataclass(frozen=True)
class ReverseLagBounds:
    p_max: int   # delta_lhs
    q_max: int   # realized_var
    r_max: int   # log_return
    s_max: int   # abs_return

    def grid_size(self) -> int:
        return (self.p_max + 1) * (self.q_max + 1) * (self.r_max + 1) * (self.s_max + 1)


def select_reverse_lags(
    features: pd.DataFrame,
    bounds: ReverseLagBounds,
    *,
    criterion: Criterion = "bic",
    search: Literal["exhaustive", "sequential"] = "exhaustive",
    lhs_column: str = "delta_ev",
) -> ReverseLagSelectionResult:
    """
    Exhaustive grid search over (p, q, r, s) for the reverse ARDL.

    Same algorithm as src.model.lag_select.select_lags but calls
    fit_reverse_ardl with se_type="nonrobust", compute_diagnostics=False
    for speed.

    Returns ReverseLagSelectionResult with:
        - spec: best ReverseARDLSpec
        - criterion / criterion_value
        - candidates: DataFrame of all evaluated specs
        - bounds / search_mode
    """
```

**Tests (`tests/model/reverse/test_lag_select.py`):**
1. `test_selects_true_dgp_spec` — synthetic AR(2) + 1-lag RV → BIC picks (2,1,0,0)
2. `test_bic_penalizes_overfit` — BIC picks fewer lags than AIC
3. `test_grid_size_matches_bounds`
4. `test_all_candidates_recorded`

### 7. `src/reverse_experiment.py` (NEW)

The top-level orchestrator, analogous to `src/experiment.py`.

```python
@dataclass(frozen=True)
class ReverseExperimentConfig:
    market_id: str
    ticker: str
    window_days: int = 7
    lhs_variable: LHSVariable = "delta_ev"
    criterion: Criterion = "bic"
    p_max: int = 5    # delta_lhs
    q_max: int = 5    # realized_var
    r_max: int = 3    # log_return
    s_max: int = 3    # abs_return
    se_type: SEType = "hac"
    backtest: bool = False
    backtest_train_frac: float = 0.8
    write_report_files: bool = True


def build_reverse_features(
    cfg: dict,
    market: Market,
    ticker: str,
    window_days: int,
    lhs_variable: LHSVariable,
) -> pd.DataFrame:
    """
    Assemble the reverse-ARDL feature DataFrame.

    Steps:
    1. Reuse experiment.build_features(cfg, market, ticker, window_days)
       → gives us: realized_var, news_var, entropy, expected_value
       (all aligned on the same 1-min index)
    2. Compute log_return from the same 1-sec bars:
       - Re-fetch 1-sec bars (or cache from step 1) 
       - compute_minute_log_return → "log_return"
       - compute_minute_abs_return → "abs_return"
    3. Compute LHS:
       - compute_polymarket_lhs(features, lhs_variable) → "delta_ev" or "delta_entropy"
    4. Assemble DataFrame with columns:
       [delta_ev/delta_entropy, realized_var, log_return, abs_return]
    5. Drop NaN rows (first row from differencing + staleness gaps)

    Returns:
        pd.DataFrame with ~1940 rows (same as forward model), all columns populated
    """


def run_reverse_experiment(
    exp: ReverseExperimentConfig,
    base_cfg: dict | None = None,
) -> tuple[ReverseFitResult, Path | None, ReverseBacktestResult | None]:
    """
    Full reverse experiment pipeline:
    1. build_reverse_features
    2. select_reverse_lags → best ReverseARDLSpec
    3. fit_reverse_ardl with robust SEs
    4. Optionally run_reverse_backtest
    5. Optionally write report files (CSV + LaTeX + plots)
    """
```

**Data flow:**
```
1-sec bars ──┬──→ realized_var (existing)
             ├──→ log_return   (new: stock_features.py)
             └──→ abs_return   (new: stock_features.py)

Polymarket probs ──→ EV / Entropy (existing) ──→ Δ (first-diff) ──→ LHS
```

**Key implementation detail for `build_reverse_features`:**

The existing `build_features` in `experiment.py` already does steps 1-6 of data
fetching (IBKR bars, Polymarket CLOB, asof merge, feature computation). The
cleanest approach: call `build_features` to get the forward model's feature
frame (which has `realized_var`, `expected_value`, `entropy` columns), then
separately compute `log_return` and `abs_return` from the same bars.

To avoid re-fetching the 1-sec bars (which takes ~12 min per ticker via IBKR),
refactor `build_features` to also return the raw 1-sec bars. This is a small
change: currently `build_features` returns `pd.DataFrame` (the feature frame);
change it to return `tuple[pd.DataFrame, pd.DataFrame]` where the second
element is the raw bars. OR, keep the current interface and cache the bars
to disk (they're already written to `outputs/<event_id>/<timestamp>/bars.csv`
by the report writer).

**Recommended approach:** Add an optional `return_bars=False` parameter to
`build_features`. When True, return `(features, bars)` instead of just
`features`. This is backward-compatible.

### 8. Backtest for Reverse Model

Extend `src/backtest.py` or create `src/reverse_backtest.py`:

```python
def run_reverse_backtest(
    features: pd.DataFrame,
    spec: ReverseARDLSpec,
    *,
    train_frac: float = 0.8,
    lhs_column: str = "delta_ev",
) -> BacktestResult:
    """
    Chronological 80/20 split backtest for the reverse ARDL.
    
    Same logic as run_backtest but calls build_reverse_design_matrix
    instead of build_design_matrix, and skips the log1p/expm1 
    back-transform (LHS is already in natural units).
    """
```

The existing `BacktestResult` dataclass can be reused — the fields
(`r2_oos`, `r2_vs_naive`, `direction_accuracy`, etc.) are all applicable.
`test_pred_raw` / `test_actual_raw` will be the same as `test_pred` /
`test_actual` since there's no log-transform to invert.

### 9. Config Changes (`config.yaml`)

Add a new top-level section:

```yaml
# ── Reverse ARDL model ──────────────────────────────────────────────────────
# Predicts Polymarket probability movements from stock data.
# See PLAN_REVERSE_ARDL.md for the full design.
reverse_model:
  # LHS variable: "delta_ev" (default) or "delta_entropy"
  lhs_variable: "delta_ev"

  max_lags:
    delta_lhs:     5   # p: autoregressive lags of the differenced LHS
    realized_var:  5   # q: lags of stock realized variance
    log_return:    3   # r: lags of signed minute returns
    abs_return:    3   # s: lags of absolute minute returns

  lag_search: "exhaustive"
  lag_selection_criterion: "bic"
  se_type: "hac"
```

### 10. Streamlit UI Extension (`app.py`)

Add a sidebar radio button:

```python
model_direction = st.sidebar.radio(
    "Model direction",
    ["Forward: RV ~ Polymarket", "Reverse: Polymarket ~ Stock"],
)
```

When "Reverse" is selected:
- Show LHS variable picker (`delta_ev` / `delta_entropy`)
- Show reverse lag bounds (p, q, r, s)
- Call `run_reverse_experiment` instead of `run_experiment`
- Display results in same tab structure (coefficients, diagnostics, backtest)

---

## Implementation Order

| Step | File(s) | Depends on | Test file(s) |
|------|---------|------------|--------------|
| 1 | `src/features/stock_features.py` | nothing new | `tests/features/test_stock_features.py` |
| 2 | `src/features/polymarket_lhs.py` | nothing new | `tests/features/test_polymarket_lhs.py` |
| 3 | `src/model/reverse/spec.py` | nothing new | (tested inline with step 4) |
| 4 | `src/model/reverse/design_matrix.py` | spec.py | `tests/model/reverse/test_design_matrix.py` |
| 5 | `src/model/reverse/fit.py` | design_matrix.py, ardl.py imports | `tests/model/reverse/test_fit.py` |
| 6 | `src/model/reverse/lag_select.py` | fit.py | `tests/model/reverse/test_lag_select.py` |
| 7 | `src/reverse_experiment.py` | all above + experiment.py | `tests/test_reverse_experiment.py` |
| 8 | `config.yaml` + `app.py` | reverse_experiment.py | manual |

**Estimated scope:** ~800 lines of new code, ~400 lines of tests.

---

## Reuse Map

| Existing code | How it's reused |
|---|---|
| `ardl._newey_west_maxlags(n)` | Imported directly in `reverse/fit.py` |
| `ardl._compute_diagnostics(result, X)` | Imported directly in `reverse/fit.py` |
| `ardl._hqic(llf, n, k)` | Imported directly in `reverse/fit.py` and `reverse/lag_select.py` |
| `ardl.DiagnosticBundle` | Reused as-is in `ReverseFitResult` |
| `ardl.SEType` | Imported type alias |
| `lag_select.Criterion` | Imported type alias |
| `lag_select.LagSelectionResult` | Pattern replicated (not directly reused — different spec type) |
| `experiment.build_features(...)` | Called to get the forward feature frame (RV + EV + Entropy) |
| `experiment.compute_minute_rv_from_second_bars(...)` | Already called via `build_features` |
| `experiment.fetch_bin_probs_wide(...)` | Already called via `build_features` |
| `experiment.asof_merge_probs_to_bars(...)` | Already called via `build_features` |
| `backtest.BacktestResult` | Reused container (or thin subclass) |
| `markets.get(market_id)` | Called to resolve market metadata |

---

## Pre-Fit Guardrails

1. **Near-zero LHS variance.** If `std(delta_ev) < 1e-8` or
   `std(delta_entropy) < 1e-8`, the LHS is effectively constant.
   Raise `ValueError("LHS variance too low — market barely moved")`.

2. **Sufficient observations.** After NaN trimming and warm-up drop,
   require `n_obs >= 5 * spec.n_coefficients`. Warn if below this.

3. **Boundary compression.** Log a WARNING if more than 20% of
   `expected_value` observations are within 0.01 of 0 or 1 (for binary
   markets) — the ΔEV will be mechanically compressed there.

---

## Wald Test for Reverse Model

Same pattern as the forward model's Wald test in `run_gdp_multi.py`:

**Test joint significance of all stock-side regressors** (realized_var,
log_return, abs_return) excluding the autoregressive delta_lhs lags:

```python
def wald_test_stock_regressors(features, spec, lhs_column):
    y, X, _ = build_reverse_design_matrix(features, spec, lhs_column=lhs_column)
    model = sm.OLS(y, X).fit(cov_type="HAC", ...)
    stock_indices = [i for i, name in enumerate(X.columns)
                     if not name.startswith("delta_lhs") and name != "const"]
    R = np.zeros((len(stock_indices), len(X.columns)))
    for row, col in enumerate(stock_indices):
        R[row, col] = 1.0
    wald = model.f_test(R)
    return {"F_stat": float(wald.fvalue), "F_pvalue": float(wald.pvalue)}
```

This is the reverse analog: instead of testing "do Polymarket variables
jointly predict RV?", we test "do stock variables jointly predict Δp?"

---

## Expected Outcomes

**Hypothesis:** Stock realized variance and returns should predict
Polymarket probability changes better than the reverse direction, because:

- Stock markets are far more liquid and process information faster
- Polymarket GDP markets have low liquidity and wide spreads
- Stock prices move on the same macro signals that GDP tracks

**What "success" looks like:**
- Wald F-test rejects H0 at 5% for at least some tickers
- R²_oos > 0 on backtest (beats naive persistence)
- Signed return (`log_return`) coefficients are significant — directional
  stock movement predicts directional probability movement

**What "failure" looks like (also interesting):**
- No joint significance — the two markets process information independently
- This would suggest Polymarket GDP markets are informationally disconnected
  from equity markets, supporting the "pure wisdom-of-crowds" interpretation

---

## Verification Checklist

After implementation:

1. `python -m pytest tests/features/test_stock_features.py -v` — pass
2. `python -m pytest tests/features/test_polymarket_lhs.py -v` — pass
3. `python -m pytest tests/model/reverse/ -v` — pass
4. Run on Q4 2025 GDP / CAT as the first real test:
   ```
   python -c "
   from src.reverse_experiment import ReverseExperimentConfig, run_reverse_experiment
   exp = ReverseExperimentConfig(market_id='us_gdp_q4_2025', ticker='CAT')
   result, run_dir, bt = run_reverse_experiment(exp)
   print(result.summary_frame())
   "
   ```
5. Compare forward vs reverse Wald test p-values across all tickers
6. Present results in Streamlit UI

**⛔ STOP — review reverse model results vs forward model results before
drawing any causal conclusions.**
