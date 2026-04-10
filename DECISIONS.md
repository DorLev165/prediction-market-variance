# DECISIONS.md — Design Decisions Log

This file records every non-trivial design decision made during development.
New entries are prepended (newest first). Each entry states the decision,
the rationale, and alternatives considered.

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
  variance `p(1-p)` is used instead. This entry is retained for traceability.
- **Decision (superseded):** The UNTY market is a binary Yes/No bet on EPS > $1.37. For NewsVar
  the two outcomes are mapped to two semi-infinite bins:
  - **No bin:** `[eps_floor, eps_threshold)` — EPS at or below $1.37
  - **Yes bin:** `[eps_threshold, eps_cap)` — EPS above $1.37
  Both bounds (floor and cap) are derived from analyst EPS forecasts (OD-009);
  the smart-cap formula applies: `cap = (threshold + max(P95_forecast, threshold)) / 2`.
  Fallback multipliers (×0.5 floor, ×1.5 cap) are used when no forecast is available.
- **Rationale (superseded):** Preserves the economic scale of the EPS outcome; Bernoulli variance
  (p·(1−p)) discards this scale and is inappropriate for a dollar-denominated variable.
- **Alternatives considered:** Bernoulli variance (p·(1−p)) — initially rejected as scale-free,
  later adopted in D-010 after recognising that for a *binary* random variable Bernoulli
  variance *is* the correct measure of dispersion (the EPS scale lives on the realised side,
  not the prediction side).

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

---

## Open Decisions — To Resolve at Phase Start

| ID | Question | Notes | Resolve before |
|----|---------|-------|---------------|
| OD-007 | ARDL max lag ceilings (p, q, r) | Defaults: p=10, q=5, r=5. Should they differ? | Phase 3 |
| OD-008 | Output format | `tables_only` / `latex` / `both` | Phase 4 |
| OD-009 | Analyst forecast source for smart cap | **PARKED** by D-010 — only needed if a future event in `event_ticker_map` is a scalar/multi-bin market. Not required for any binary market. | (parked) |
