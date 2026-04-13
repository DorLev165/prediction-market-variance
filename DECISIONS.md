# DECISIONS.md — Design Decisions Log

This file records every non-trivial design decision made during development.
New entries are prepended (newest first). Each entry states the decision,
the rationale, and alternatives considered.

---

## Phase 4 Decisions

### D-028 — Output layout: `outputs/<event_id>/<timestamp>/` with CSV + LaTeX + plots by default
- **Date:** 2026-04-10
- **Decision:** Every pipeline run writes to
  `outputs/<event_id>/<run_timestamp>/`, where `event_id` is the
  `active_event_id` from `config.yaml` and `run_timestamp` is a
  UTC-aware `YYYY-MM-DDTHHMMSSZ` string. The default
  `cfg.output.format` is `"both"` — CSV + LaTeX tables — not the
  previously-parked `"tables_only"` from OD-008. Plots (matplotlib +
  seaborn) are written to `.../plots/` and can be disabled with
  `cfg.output.save_plots=false` or `--no-plots`. Four tables are
  written on every run: `features`, `coefficients` (with significance
  stars), `diagnostics`, and `lag_candidates`. A human-readable
  `summary.txt` and a statsmodels `summary.tex` are also written.
  - **Rationale:**
    1. The `<event_id>/<timestamp>/` layout guarantees runs against
       different stocks — or repeated runs against the same stock —
       never collide. It also makes a post-hoc leaderboard trivial:
       walking `outputs/` gives one row per run with the event id
       already in the path.
    2. LaTeX output is essentially free via `pandas.DataFrame.to_latex`
       and `statsmodels.Summary.as_latex()`, and the user explicitly
       asked for it from day 1 ("okay, but why not latex, im
       confused"). Defaulting to `"both"` means the publication-ready
       deliverable is always produced alongside the CSVs used for
       inspection.
    3. Significance stars on the coefficients table match the
       convention every finance/econometrics reader expects, removing
       one step of manual annotation before the LaTeX goes into a
       paper.
  - **Alternatives considered:**
    - `tables_only` default: rejected — user wants LaTeX from day 1.
    - Single flat `outputs/latest/` directory: rejected — clobbers
      previous runs, defeats the multi-event swap workflow.
    - UUID run ids: rejected — timestamps are sortable and
      human-readable; UUIDs are not.

### D-027 — Config shape: per-event fields inline in `event_ticker_map`; active event selected by `active_event_id`
- **Date:** 2026-04-10
- **Decision:** The Polymarket condition id, Yes/No token ids,
  `eps_threshold`, `ticker`, `announcement_time`, `market_type`, and
  `description` now live inside each `event_ticker_map` entry rather
  than at the top level of `cfg.polymarket` and `cfg.stock`. A new
  top-level `active_event_id: "<event_id>"` points at the currently
  active entry. The resolver in `src/utils/config.py`
  (`load_config` → `resolve_active_event`) reads the active entry and
  merges its polymarket-relevant fields into `cfg["polymarket"]`, its
  `ticker` into `cfg["stock"]`, and exposes the full event entry under
  a new `cfg["active_event"]` key. Existing downstream modules
  (`src/data/polymarket.py`, `src/data/stock.py`, `TimeGrid.from_config`,
  the feature modules) continue to read `cfg["polymarket"]["token_id_yes"]`
  / `cfg["stock"]["ticker"]` / etc. without any code changes.
  - **Rationale:**
    1. The user's explicit requirement: "is phase four gonna allow us
       to easily change the stock and market we run on? ... if not, we
       should implement at the end an easy way to change the desired
       stock."
    2. Moving per-event fields out of `cfg.polymarket` and into the
       per-event entry eliminates the "which token goes with which
       ticker" coupling bug that would otherwise bite the first time
       someone swapped `market_condition_id` without updating
       `token_id_yes`/`token_id_no`.
    3. Keeping the resolved layout unchanged downstream means the
       swap mechanism is a strict superset of the pre-Phase-4 config
       — no existing data / feature / model code had to be touched,
       and the Phase 1–3 test suites still pass unmodified.
    4. The resolver validates every entry up front (required fields,
       duplicate ids, unknown active id, conflicting overrides) so
       typos surface at load time rather than during a data fetch.
  - **Alternatives considered:**
    - Keep a second top-level `stock.ticker` override and let the
      resolver diff the two: rejected — creates two sources of truth
      and invites drift.
    - One YAML file per event: rejected — loses the single-source-of-
      truth property; makes cross-event settings harder to version.
    - CLI flag only (no config field): rejected — CLI can still
      override via `--event`, but the default active event has to
      live in the config so `python -m src.main` with no flags has a
      well-defined meaning.

### D-026 — HQIC as a third lag-selection criterion
- **Date:** 2026-04-10
- **Decision:** `src/model/lag_select.select_lags` accepts
  `criterion="hqic"` alongside `"aic"` and `"bic"`. Because
  `statsmodels.OLSResults` does not expose an `hqic` attribute, HQIC
  is computed manually in `src/model/ardl._hqic` as
  `-2·ln L + 2·k·ln(ln(n))`, populated on every `ARDLFitResult`, and
  added as a column on the `LagSelectionResult.candidates` table so
  the user can post-hoc compare criteria without re-fitting.
  - **Rationale:**
    1. BIC is the right default at n≈168 (D-020), but HQIC's
       `2·ln(ln(n))` penalty sits between AIC's `2` and BIC's
       `ln(n)`, and is the criterion Hannan & Quinn (1979) proved to
       be strongly consistent under weaker moment conditions than
       BIC. Having it available as a comparison criterion is
       essentially free once the log-likelihood is already computed.
    2. For the AR(1)+NV synthetic DGP, all three criteria recover
       `p=1` (verified in `test_hqic_criterion_runs`), so HQIC is a
       drop-in sanity check on the BIC choice.
    3. `OLS.aic` and `OLS.bic` use the same
       `−2·ln L + penalty·k` family, so computing `hqic` manually
       keeps all three on identical footing.
  - **Alternatives considered:**
    - Use `statsmodels.tsa.ardl.ARDL` (which does expose `hqic`):
      rejected by D-024.
    - Compute HQIC only when `criterion="hqic"` is requested:
      rejected — populating it on every fit costs a single
      `math.log(math.log(n))` call and makes the candidate table
      consistently three-column-wide.

---

## Phase 3 Decisions

### D-025 — Walk-forward backtesting is a confirmed future requirement; Phase 3 API must accommodate it
- **Date:** 2026-04-10
- **Decision:** Phase 3 ships **in-sample only** ARDL estimation (one fit on
  the full window). Walk-forward / rolling-origin backtesting is **not** a
  Phase 3 deliverable but is a **confirmed future requirement** for a
  subsequent phase (likely Phase 4 or 5). To keep that future work from
  requiring a refactor, the Phase 3 API is designed to be walk-forward
  ready:
  1. `fit_ardl(y, X, ...)` is a **pure function** — no hidden state, no
     module-level caches; calling it twice on different row slices produces
     two independent `ARDLFitResult` objects.
  2. `build_design_matrix(features, p, q, r, s)` accepts any aligned feature
     frame and returns `(y, X)`; a backtester can call it on arbitrary
     `[train_start:train_end]` slices without touching the current-window
     logic.
  3. `LagSelectionResult` carries the full candidate table and the chosen
     `(p*, q*, r*, s*)` so a backtester can either (a) re-select lags on
     every training window or (b) freeze them once and only re-fit.
  4. No leakage-prone transformations (e.g. full-sample standardisation)
     are applied inside `fit_ardl`; any scaling must be fit on train and
     applied to test by the future backtester.
  - **Rationale:** Walk-forward will eventually be the primary way the
    model's out-of-sample volatility-forecast value is measured. Designing
    the API to support it from the start avoids a re-write later.
  - **Alternatives considered:** Ship walk-forward in Phase 3 — rejected
    as it triples the scope and blocks the user's in-sample sanity-check
    of the fitted coefficients.

### D-024 — ARDL estimator: manual OLS on a built design matrix (not statsmodels' ARDL class)
- **Date:** 2026-04-10
- **Decision:** `src/model/ardl.py` builds the design matrix `X` explicitly
  (one column per included lag per regressor group, plus a constant) and
  fits it with `statsmodels.OLS`. The project does **not** use
  `statsmodels.tsa.ardl.ARDL`.
- **Rationale:** (1) `statsmodels.tsa.ardl.ARDL` enforces a single shared
  max lag across all distributed-lag regressors, but this project needs
  **independent lag orders** `(p, q, r, s)` per regressor group. (2) Manual
  construction makes the column layout explicit in the fit result, which
  makes t-test pruning, diagnostics, and the future walk-forward slicer
  trivial to implement. (3) OLS on a stationary design is the same
  estimator the ARDL class uses internally; the wrapper adds no value here.
- **Alternatives considered:** `statsmodels.tsa.ardl.ARDL` — rejected for
  the shared-max-lag constraint. Hand-rolled linear algebra — rejected for
  losing statsmodels' robust-SE machinery.

### D-023 — LHS transform: `log1p(RV)` with back-transform for reporting
- **Date:** 2026-04-10
- **Decision:** The ARDL dependent variable is `log1p(RealizedVar_t)` =
  `log(1 + RV_t)`. The regressors are used on their natural scale (no
  transform). Reported fit statistics (coefficients, SEs, t-stats, p-values,
  AIC, BIC) are computed on the transformed scale; a helper
  `ARDLFitResult.predict_rv()` back-transforms with `expm1` for users who
  want point forecasts on the original RV scale.
- **Rationale:** Realised variance is (a) strictly non-negative, (b)
  right-skewed over several orders of magnitude (median ~1.7e-5, peaks
  ~1e-4 at the open), and (c) has many small-but-positive values for which
  a plain `log` would fire large negative outliers. `log1p` is the standard
  remedy: it's smooth at zero, reduces skewness by about an order of
  magnitude in our data, and is invertible via `expm1`. Coefficients are
  then interpretable as elasticities of `log(1+RV)` w.r.t. each regressor.
- **Alternatives considered:** Raw RV (heteroskedastic, heavy-tailed
  residuals); `log(RV)` (undefined for zero-RV intervals); `sqrt(RV)`
  (reduces skew less effectively).

### D-022 — Leading-NaN handling: drop before fit; raise on interior NaN
- **Date:** 2026-04-10
- **Decision:** Before constructing the design matrix, `fit_ardl` trims any
  **leading** block of NaN rows from the aligned feature frame (arising
  from dev-mode grid-start-before-first-observation gaps; see the NaN audit
  note in Phase 2). **Interior** NaN values — i.e. any NaN surrounded by
  non-NaN rows on both sides — are a hard error and raise `ValueError`.
  The trimming is logged at `INFO` with the number of rows dropped and the
  new effective window.
- **Rationale:** Leading NaN blocks are a known artefact of the dev-mode
  sliding-now anchor (stock weekend gap, Polymarket market-listing date)
  and disappear under the production `announcement` anchor. Dropping them
  is equivalent to starting the fit at the first fully-observed row.
  Interior NaNs, in contrast, indicate a real data-quality bug and must
  not be silently ffill'd by the model layer — that is the feature layer's
  job (D-015, D-017) and should already have happened.
- **Alternatives considered:** Raise on any NaN (blocks dev mode);
  ffill everything (masks real bugs); drop any NaN row (breaks the
  contiguous-time assumption that the lag construction depends on).

### D-021 — Robust standard errors: HAC Newey-West default, HC3 and nonrobust exposed via config
- **Date:** 2026-04-10
- **Decision:** `fit_ardl` computes standard errors with Newey-West HAC by
  default (`cov_type="HAC"`), with the lag truncation parameter set to
  `floor(4 * (n/100)^(2/9))` (the Newey-West 1994 rule of thumb) capped at
  `n // 4`. The `model.se_type` config key exposes three choices:
  `"hac"` (default), `"hc3"` (White heteroskedasticity-robust), and
  `"nonrobust"` (classical OLS SEs). The chosen SE type is recorded on
  `ARDLFitResult.se_type` and printed in the summary.
- **Rationale:** ARDL residuals on volatility data are typically both
  heteroskedastic and mildly autocorrelated at high frequency, so HAC is
  the conservative default. HC3 is retained because it performs better in
  small samples when autocorrelation is negligible (the Breusch-Godfrey
  diagnostic indicates when to prefer it). `nonrobust` is only useful for
  debugging against synthetic-DGP tests where the residuals are iid by
  construction.
- **Alternatives considered:** HC3 default — rejected because 168 hourly
  observations over a 7-day window usually *do* show residual
  autocorrelation. Parameter-free choice — rejected as it hides a
  consequential diagnostic from users.

### D-020 — Phase 3 lag ceilings: `(p=5, q=3, r=3, s=3)` with grid search
- **Date:** 2026-04-10
- **Decision:** Phase 3 tightens the OD-007 defaults from
  `(p=10, q=5, r=5)` to `(p=5, q=3, r=3, s=3)`, where `s` is the new
  ExpectedValue group introduced in D-019. Lag selection runs an
  **exhaustive grid search** over `p ∈ [0,5] × q ∈ [0,3] × r ∈ [0,3] ×
  s ∈ [0,3]` (a 6·4·4·4 = 384-cell grid), minimising the information
  criterion named in `cfg.model.lag_selection_criterion` (default
  `"bic"` for this sample size). A sequential (fast) search path is
  retained behind a `sequential: true` flag for future walk-forward use
  where exhaustive search on every training window would be too slow.
- **Rationale:** At 168 hourly observations, the OD-007 ceilings would
  burn ≥ 20 coefficients in the largest spec — far too many degrees of
  freedom for the sample. Tightening to 5/3/3/3 caps the largest spec at
  ~15 coefficients, leaves ~150 effective observations after the lag
  warm-up, and keeps BIC meaningful. BIC (not AIC) is the right
  criterion for a short sample because AIC is known to under-penalise
  model size relative to BIC below ~200 observations.
- **Alternatives considered:** Keep `(10, 5, 5, 5)` — rejected as
  overparameterised. Use a sequential search exclusively — rejected
  because the exhaustive grid is cheap enough (< 1 second) at this size
  to prefer the exact answer.

---

## Phase 2 Decisions

### D-019 — ExpectedValue as a fourth ARDL regressor group
- **Date:** 2026-04-10
- **Decision:** The ARDL model gains a fourth regressor group `EV_t, EV_{t-1},
  …, EV_{t-s}` alongside the existing RealizedVar, NewsVar, and Entropy
  groups. `EV_k` is computed per model interval from the same resampled
  Polymarket probability frame as NewsVar and Entropy, and dispatches on the
  **same** config key `cfg.features.news_var.variance_method`:
  - `bernoulli`: `EV_k = p_yes_k` (the binary Yes=1 / No=0 coding trivially
    collapses to the Yes probability; no floor).
  - `bin_corrected`: `EV_k = Σ p_i · x_i` with bin midpoints
    `x_i = (a_i + b_i)/2` — **exactly** the `μ` used internally by the
    bin-corrected NewsVar formula. A cross-invariant test in
    `tests/features/test_expected_value.py` pins this identity.
  The feature lives in `src/features/expected_value.py` and shares its
  dispatch key with NewsVar by design so the two features can never silently
  disagree on market type.
- **Rationale:** Expected value is a first-moment signal about where the
  market believes the outcome will land, which is orthogonal to the
  second-moment (variance) and concentration (entropy) signals already in
  the model. Adding it gives the ARDL a complete (EV, Var, H) triple of
  belief summaries per period.
- **Alternatives considered:** Use a separate config key
  `features.expected_value.method` — rejected as it allows the two features
  to drift apart; the shared key enforces consistency by construction.

### D-018 — No epsilon floor in Bernoulli NewsVar; entropy keeps a `p_floor`
- **Date:** 2026-04-10
- **Decision:** The Bernoulli NewsVar branch computes `p·(1−p)` with no
  lower-clip on `p`: exact `p=0` and `p=1` are valid certainty states and
  must yield exactly `0.0` variance. The entropy feature, by contrast,
  still applies `features.entropy.p_floor` (default `1e-10`) to avoid
  `log(0) = -inf`. Entropy and NewsVar treat extreme probabilities
  differently on purpose.
- **Rationale:** `p·(1−p)` is analytically well-defined at the boundary
  (equals 0) and clipping away from 0/1 would *add* a non-zero bias at
  certainty, which is wrong. `log(p)` *is* undefined at 0, so the floor is
  load-bearing there.
- **Alternatives considered:** Shared floor across both features — rejected
  because it introduces a spurious variance floor at certainty.

### D-017 — RealizedVar gap policy: forward-fill empty intervals with a WARNING
- **Date:** 2026-04-10
- **Decision:** `compute_realised_variance` forward-fills any model interval
  that contains zero stock returns from the previous non-NaN interval, and
  logs a `WARNING` naming the number of filled intervals. Leading intervals
  before the first observed return remain `NaN` (nothing to fill from) and
  are flagged by the downstream `validate_realized_var_series` validator as
  legal. The gap policy is controlled by a `gap_policy` keyword argument,
  but Phase 2 only implements `"ffill"`; `"nan"` and `"drop"` raise
  `NotImplementedError`.
- **Rationale:** Overnight, weekend, and pre-market intervals are empty by
  construction in dev mode (7-day window × 1-hour resolution × yfinance
  regular-hours 1-minute bars). Dropping them would break the
  fixed-length-index contract that `validate_aligned_features` enforces
  across RV/NewsVar/Entropy/EV. Forward-fill is the least-surprising
  stationary-in-the-gap treatment. Warning-on-fill keeps the policy visible.
- **Alternatives considered:** `NaN` (breaks downstream alignment),
  `drop` (breaks fixed-length-index contract), `0.0` (implies zero realised
  variance, which is a factual claim we can't make).

### D-016 — RealizedVar is the sum of squared log returns (not deviations)
- **Date:** 2026-04-10
- **Decision:** `RealizedVar_k = Σ r_j²` over every log return `r_j` whose
  timestamp falls inside `(model_edges[k], model_edges[k+1]]`. No
  subtraction of an interval mean — this is the standard high-frequency
  econometrics definition (Andersen-Bollerslev, etc.), not the textbook
  sample variance.
- **Rationale:** At sub-hour resolution the mean of log returns is
  vanishingly small relative to the volatility and demeaning introduces
  small-sample bias. The literature computes realised variance as the
  uncentred sum of squares.
- **Alternatives considered:** Demeaned sum of squares — rejected as
  non-standard and slightly biased in small intervals.

### D-015 — Polymarket resample policy: last-observation per interval + inter-bin ffill
- **Date:** 2026-04-10
- **Decision:** `TimeGrid.resample_last` takes the **last** Polymarket tick
  inside each `(left, right]` model interval, then forward-fills any empty
  model interval from the **previous model bin's resampled value** (not
  from the previous raw tick). Leading intervals before the first observed
  tick remain `NaN`. A tick whose timestamp equals `model_edges[k+1]`
  exactly belongs to interval `k` (right-closed).
- **Rationale:** "Last tick wins" is the standard prediction-market
  convention: the most recent posted probability is the market's current
  belief. Inter-bin ffill is necessary because Polymarket's tick stream is
  irregular (~60-second median spacing but with gaps of minutes or
  longer). Forward-filling from the previous *bin* rather than the previous
  *raw tick* guarantees every feature series is indexed on `grid.right_edges`
  without introducing phantom intra-bin ticks.
- **Alternatives considered:** Mean/median within interval — loses the
  "most recent belief" semantics; VWAP — not defined for probabilities.

### D-014 — Default anchor mode in dev: `sliding_now` (production uses `announcement`)
- **Date:** 2026-04-10
- **Decision:** `TimeGrid.from_config` supports two anchor modes:
  - `"sliding_now"` (dev default): `end = floor(now, dt_model_s)`,
    `start = end − window_duration_s`. Used when running against yfinance
    + Polymarket at any time of day regardless of the NFLX announcement.
  - `"announcement"` (production): `end = event.announcement_time`,
    `start = end − window_duration_s`. Used when analysing the actual
    event window.
  The raw constructor does not take an anchor-mode string; callers pass
  `anchor=...` explicitly to `from_config`. Tests use `sliding_now` with an
  explicit `now=pd.Timestamp(...)` override for determinism.
- **Rationale:** Dev mode needs to be runnable on any calendar day without
  waiting for an earnings announcement. Production mode needs to exactly
  straddle the announcement for the ARDL fit. Both share the same
  underlying `TimeGrid` class so downstream code is identical.
- **Alternatives considered:** Only `announcement` + fabricated wall-clock
  now — rejected as it couples dev runs to the event calendar.

---

## Phase 1 Decisions

### D-013 — Dev-mode resolution: 1-min stock / 1-h model / 7-day window
- **Date:** 2026-04-10
- **Decision:** For Phase 1 (and only Phase 1) the project runs at coarsened
  resolutions to enable real-data integration testing against free APIs:
  - `stock.bar_resolution_s = 60` (1-minute bars)
  - `timeline.dt_stock_s = 60`
  - `timeline.dt_model_s = 3600` (1-hour model intervals; 60 stock bars per interval)
  - `timeline.window_duration_s = 604800` (7-day observation window → 168 hourly obs)
  These values are temporary and **must be reverted before live deployment** to
  the original production values: `dt_stock_s=1`, `dt_model_s=60`,
  `window_duration_s=86400`. The `config.yaml` carries a prominent ⚠ DEV MODE
  banner and per-key inline comments naming the production values.
- **Rationale:** Two real-world blockers prevent the production resolution from
  being usable for Phase 1: (1) Polymarket's `/prices-history` endpoint exposes
  ~60-second granularity, not 1 second; (2) IBKR TWS is not running on the dev
  machine, which would force tests to be mocks-only. The dev-mode resolution
  lets the entire pipeline run end-to-end against real Polymarket + yfinance
  data immediately, while the 7-day / 168-observation window keeps an
  ARDL(p≤10, q≤5, r≤5) fit feasible.
- **Alternatives considered:** Stay on production resolution and use mocks
  only — rejected because it defers all real-data validation until Phase 4.

### D-012 — Stock provider for dev mode: yfinance (IBKR deferred)
- **Date:** 2026-04-10
- **Decision:** Phase 1 uses `yfinance` (free, no API key, last-7-days of
  1-minute bars) as the active stock provider. The IBKR path remains in the
  code as a `NotImplementedError` branch inside a provider dispatcher in
  `src/data/stock.py`, so Phase 4 can implement it without changing the
  module's public interface.
- **Rationale:** IBKR TWS / IB Gateway is not running on the dev machine.
  yfinance is free, requires no key, and provides exactly the granularity
  needed under D-013. Keeping the dispatcher in place documents the
  production path and prevents callers from coupling to yfinance specifics.
- **Alternatives considered:** Polygon / Alpaca free tiers — rejected as they
  add API-key onboarding for an interim solution.

### D-011 — Phase 1 testing strategy: mocked unit tests + opt-in network tests
- **Date:** 2026-04-10
- **Decision:** Phase 1 ships two layers of tests for each data module:
  1. **Hermetic unit tests** that patch `httpx.Client` (Polymarket) or
     `_yf_download` (stock) — these run by default and never touch the network.
  2. **Live smoke tests** marked `@pytest.mark.network` that hit real
     Polymarket and yfinance endpoints. They are skipped by default via
     `addopts = -m "not network"` in `pytest.ini` and run on demand with
     `pytest -m network`.
- **Rationale:** Keeps the default test run fast and offline-safe while still
  giving the developer (and CI, optionally) a way to validate against real
  APIs before the Phase 1 stop checkpoint.
- **Alternatives considered:** Mocks only (loses real-data validation);
  network only (slow, flaky, blocks offline development).

### D-010 — Variance method for binary markets: Bernoulli `p(1-p)` (supersedes D-007)
- **Date:** 2026-04-10
- **Decision:** For binary Yes/No prediction markets the NewsVar at time `t`
  is computed as `NewsVar_t = p_yes_t · (1 − p_yes_t)`. The bin-corrected
  formula `Σ p_i [(x_i − μ)² + (b_i − a_i)²/12]` is reserved for scalar
  multi-bin markets and is selected via `features.news_var.variance_method:
  "bernoulli" | "bin_corrected"` in `config.yaml`.
- **Rationale:** A binary market has no well-defined bin widths `(b_i − a_i)`
  on the EPS axis — the "Yes" and "No" outcomes are events on the σ-algebra,
  not intervals on a number line. Forcing artificial bin edges (D-007's
  semi-infinite bins) introduced an analyst-forecast dependency (OD-009) that
  is not actually needed to measure how the *belief over the binary event*
  evolves. Bernoulli variance is the unique correct measure of dispersion for
  a Bernoulli random variable and is the standard treatment in the
  prediction-market literature.
- **Alternatives considered:** Keep D-007's semi-infinite-bin construction —
  rejected as it conflates belief-uncertainty with EPS-scale uncertainty and
  required an unnecessary forecast input.
- **Effect:** **Supersedes D-007.** OD-009 (analyst forecast source) is parked
  and only needs to be answered if a future event in `event_ticker_map` is a
  scalar/multi-bin market.

### D-009 — Polymarket module returns wide format `[timestamp, p_yes, p_no]`
- **Date:** 2026-04-10
- **Decision:** `src/data/polymarket.fetch_probability_history` returns a
  DataFrame with exactly three columns — `timestamp` (UTC tz-aware), `p_yes`,
  `p_no`. Bin construction (mapping outcomes onto the EPS axis) is **not** the
  responsibility of the data layer; it lives in `src/features/news_var.py`
  and is only invoked for `variance_method="bin_corrected"` markets.
- **Rationale:** Keeps the data layer schema-stable across binary and scalar
  markets — only the feature layer needs to know about bin geometry. This is
  the pattern recommended for two-tier architectures: ingestion produces a
  canonical wide table; features compute on top of it.
- **Alternatives considered:** Long format `[timestamp, outcome, p]` — more
  flexible for >2 outcomes but adds a groupby on every downstream join.
  Returning bin edges from the data layer — rejected as it leaks
  feature-layer concerns into ingestion.

---

## Post-Phase 0 Decisions

### D-007 — Binary market treatment for NewsVar bins ⚠ SUPERSEDED BY D-010
- **Date:** 2026-04-09
- **Status:** **SUPERSEDED by D-010 on 2026-04-10.** The semi-infinite-bin
  construction described below is no longer used for binary markets; Bernoulli
  variance `p(1-p)` is used instead. This entry is retained for traceability
  only. The market named in the original entry is no longer the project's
  active event — see `config.yaml` for the current market.
- **Decision (superseded):** For a binary Yes/No earnings market with EPS
  threshold `T`, map the two outcomes to two semi-infinite bins:
  `[floor, T)` (No) and `[T, cap)` (Yes), with `floor`/`cap` derived from
  analyst EPS forecasts via a smart-cap formula. Rejected because binary
  outcomes are events on a σ-algebra, not intervals on a number line — see
  D-010 for the current treatment.

### D-008 — No Polymarket API key required for read-only access
- **Date:** 2026-04-09
- **Decision:** The Polymarket CLOB API (`clob.polymarket.com`) and Gamma API
  (`gamma-api.polymarket.com`) are fully public for read operations. No API key,
  wallet, or authentication is needed to fetch market prices, order books, or
  probability histories. `.env.example` retains a placeholder for the key in case
  authenticated endpoints are needed later, but it defaults to empty.
- **Rationale:** Simplifies Phase 1 implementation and removes onboarding friction.
  Authentication (L1/L2 wallet-based) is only required for order placement, which is
  outside the scope of this project.
- **Alternatives considered:** wallet-based L2 auth — deferred; not needed.

---

## Phase 0 Decisions

### D-006 — Config injection pattern: explicit dict parameter for testable modules
- **Date:** 2026-04-09
- **Decision:** Every public function that requires config accepts a `config: dict`
  parameter explicitly. Tests pass a minimal config fixture. The top-level pipeline
  entry point (Phase 4) may use a module-level singleton for convenience.
- **Rationale:** Follows the fail-fast, testable-by-design principle in CLAUDE.md.
  Avoids global mutable state that makes unit tests order-dependent.
- **Alternatives considered:** Module-level `CONFIG` singleton loaded at import time
  (simpler but harder to test and reason about in parallel runs).

### D-005 — API secrets in `.env`; never in `config.yaml`
- **Date:** 2026-04-09
- **Decision:** Polymarket API key, IBKR credentials, and any other secrets are
  loaded via `python-dotenv` from a `.env` file. `.env` is listed in `.gitignore`.
  `config.yaml` contains no secrets, only connection parameters (host, port).
- **Rationale:** Prevents accidental credential exposure in version history.
  Standard practice for Python research pipelines.
- **Alternatives considered:** OS environment variables only (fine but `.env` is
  more convenient for local development without sacrificing security).

### D-004 — Config-driven architecture; no hard-coded parameters
- **Date:** 2026-04-09
- **Decision:** All configurable values (dt_model_s, dt_stock_s, lag ceilings,
  ticker, API URLs, time-0 anchor) live exclusively in `config.yaml`. Source
  modules receive config via explicit injection (see D-006).
- **Rationale:** A single config file captures the full run specification,
  making results reproducible and auditable.
- **Alternatives considered:** CLI flags only (harder to reproduce), module-level
  constants (require code edits to change parameters).

### D-003 — Strictly non-overlapping intervals via shared TimeGrid
- **Date:** 2026-04-09
- **Decision:** A single `TimeGrid` object (defined in `src/utils/time_grid.py`)
  partitions the 24-hour observation window into non-overlapping 1-minute model
  intervals. All feature modules (`realised_var`, `news_var`, `entropy`) reference
  the same `TimeGrid` instance. No module constructs its own intervals independently.
- **Rationale:** Overlapping windows introduce serial correlation in the dependent
  variable that is not attributable to the ARDL regressors, biasing standard errors
  and model selection criteria.
- **Alternatives considered:** Overlapping windows (Andersen-Bollerslev 5-minute
  RV style) — inappropriate here because the Polymarket signal is indexed to the
  same grid.

### D-002 — Shannon entropy log base: natural logarithm (nats)
- **Date:** 2026-04-09
- **Decision:** `H_t = -Σ p_i * ln(p_i)`. Natural log confirmed as default.
  Exposed as `log_base: "natural"` in `config.yaml` so it can be changed without
  code edits.
- **Rationale:** Consistent with the information-theoretic literature on prediction
  markets and with statsmodels conventions.
- **Alternatives considered:** log-2 (bits) — common in information theory but not
  standard in the finance/econometrics literature this project targets.

### D-001 — Virtual environment tooling: `venv` over conda
- **Date:** 2026-04-09
- **Decision:** Use stdlib `venv` + pip. Dependencies pinned with lower bounds
  and major-version caps in `requirements.txt`.
- **Rationale:** Conda is not installed on the development machine. The project
  has no C-extension conflicts that would require conda's binary solver.
- **Alternatives considered:** conda (not installed), poetry (adds complexity not
  warranted for a research pipeline at this stage).

---

## Resolved Open Decisions

| ID | Question | Resolution | Date |
|----|---------|-----------|------|
| OD-001 | Polymarket data source | CLOB API (`clob.polymarket.com`) | 2026-04-09 |
| OD-002 | Stock 1-second bar provider | IBKR via `ib_insync`; user has brokerage account | 2026-04-09 |
| OD-003 | Event-to-ticker mapping | Fixed list in `config.yaml` (`event_ticker_map`) | 2026-04-09 |
| OD-004 | "Time 0" anchor | 24 hours before the scheduled announcement | 2026-04-09 |
| OD-005 | Open-ended bin handling | Smart cap: `(a_i + max(P95_forecast, a_i)) / 2`; fallback multiplier if no forecast | 2026-04-09 |
| OD-006 | Resolution architecture | Two-tier: `dt_stock_s=1` for IBKR ingestion; `dt_model_s=60` for ARDL and all features | 2026-04-09 |
| OD-007 | ARDL max lag ceilings (p, q, r, s) | Tightened to `(p=5, q=3, r=3, s=3)` for the n≈168 dev-mode sample; see D-020 | 2026-04-10 |
| OD-008 | Output format | `"both"` (CSV + LaTeX) is the default; see D-028 | 2026-04-10 |

---

## Open Decisions — To Resolve at Phase Start

| ID | Question | Notes | Resolve before |
|----|---------|-------|---------------|
| OD-009 | Analyst forecast source for smart cap | **PARKED** by D-010 — only needed if a future event in `event_ticker_map` is a scalar/multi-bin market. Not required for any binary market. | (parked) |
