# CLAUDE.md — Polymarket News-Variance ARDL Project

## Project Goals

Build a Python application that:

1. **Ingests Polymarket prediction-market data** for earnings announcements and specific stock-market events.
2. **Computes news variance** from Polymarket outcome probabilities using the uniform-within-bin correction:
   - Bin midpoints: `x_i = (a_i + b_i) / 2`
   - Mean: `μ = Σ p_i * x_i`
   - Total Variance: `NewsVar_t = Σ p_i [ (x_i - μ)^2 + (b_i - a_i)^2 / 12 ]`
   - This accounts for both between-bin and within-bin variance (discretisation bias correction).
3. **Computes entropy** from Polymarket outcome probabilities:
   - `H_t = - Σ p_i^(t) * log( p_i^(t) )`  (natural log; handle p=0 gracefully)
3a. **Computes expected value of outcome** from Polymarket outcome probabilities:
   - `EV_t = Σ p_i^(t) * x_i`  where `x_i = (a_i + b_i) / 2` are the bin midpoints.
   - For **binary** Yes/No markets this collapses to `EV_t = p_yes^(t)` (Yes=1, No=0).
   - For **scalar / multi-bin** markets it uses the same midpoints `x_i` as NewsVar —
     i.e. `EV_t` is exactly the `μ` quantity computed inside the NewsVar formula.
4. **Computes realised variance** of the relevant stock's returns using a **two-tier resolution** architecture:
   - **Stock data fetched at `dt_stock = 1 s`** from IBKR (1-second OHLCV bars).
   - **Model indexed at `dt_model = 60 s`** (1-minute intervals). Each interval contains exactly 60 non-overlapping 1-second return observations.
   - `RealizedVar_k = Σ r_j²` for all 60 log-returns `r_j` within the non-overlapping interval `((k-1)×60s, k×60s]`.
   - No data point is shared between adjacent intervals — enforced by the shared `TimeGrid` object.
5. **Estimates an ARDL model**:
   - **LHS (dependent):** `RealizedVar_t` of the stock linked to the Polymarket event (e.g., Apple event → AAPL returns).
   - **RHS (regressors):**
     - `RealizedVar_0, RealizedVar_1, …, RealizedVar_{t-1}` (lagged realised variances; "time 0" chosen as a sensible lookback anchor — document and justify the choice).
     - `NewsVar_t, NewsVar_{t-1}, …, NewsVar_{t-q}` (current and lagged Polymarket-derived news variance).
     - `H_t, H_{t-1}, …, H_{t-r}` (current and lagged Polymarket-derived entropy).
     - `EV_t, EV_{t-1}, …, EV_{t-s}` (current and lagged Polymarket-derived expected value of outcome).
   - Lag orders (p for RealizedVar, q for NewsVar, r for Entropy, s for ExpectedValue) selected via information criteria (AIC / BIC) and/or t-test significance.

---

## Architecture Principles

| Principle | Detail |
|-----------|--------|
| **Separation of concerns** | Data ingestion, feature engineering, modelling, and reporting live in distinct modules. |
| **Reproducibility** | Every run is seeded; data snapshots are versioned or timestamped. |
| **Non-overlapping intervals** | Enforced at the data-layer level — a shared `TimeGrid` object partitions the timeline and every downstream computation references it. `dt_stock_s=1`, `dt_model_s=60`. |
| **Config-driven** | Event-to-ticker mapping, lag structure, dt values, and API connection params live in a single `config.yaml` (never hard-coded). API secrets live in `.env`. |
| **Fail-fast validation** | Each pipeline stage validates inputs (e.g., probabilities sum to 1, no NaN returns) before computing. |

---

## ⚠️ HARD GUARDRAIL — Realized-Variance Sample Size

> **DO NOT RUN THE PIPELINE WITH FEWER THAN 10 SUB-INTERVAL RETURN OBSERVATIONS PER MODEL INTERVAL.**

**Why this rule exists.** Realized variance is defined as
`RV_k = Σ_{j in k} r_j²` summed over `N = dt_model_s / dt_stock_s` sub-interval
returns. It is unbiased for any `N ≥ 1`, **but its own sampling variance is
`≈ 2σ⁴ / N`**. At `N = 1` the LHS series is just `r_k²` — an unbiased but
catastrophically noisy point estimate. The ARDL then fits noise-on-noise and
reports plausible-looking in-sample R² that vaporizes out-of-sample.

**The historical incident.** The Q4 2025 GDP experiment was silently run with
`dt_stock_s = 3600` (1-hour yfinance bars) and `dt_model_s = 3600`, giving
`N = 1` per interval. In-sample adj R² looked respectable (0.06–0.38); the
first real backtest returned `R²_oos = −284` on FDX. See `DECISIONS.md` entry
for the post-mortem.

**Enforcement — MANDATORY on every run.** The pipeline **must**:

1. Compute `N_per_interval = dt_model_s / dt_stock_s` from the resolved
   config at load time.
2. If `N_per_interval < 10`, **raise a `ConfigurationError` at pipeline
   entry** — not a warning, not a log line, a hard exception. The user must
   either fix the config or pass an explicit `--i-know-this-is-degenerate`
   override flag.
3. If the flag is passed, `report.py` must stamp **⚠️ DEGENERATE RV (N=…)**
   across the top of every generated table, plot title, and summary file so
   no downstream reader can miss it.
4. Tests must cover both the raise path and the override path.

**If you (Claude) are about to run an experiment and `N_per_interval < 10`,
STOP and surface this to the user in huge bold text before doing anything
else.** Do not "just try it" — you already burned a day of our time doing
exactly that.

---

## Repository Structure (target)

```
my-project/
├── CLAUDE.md              # This file
├── config.yaml            # Runtime configuration
├── requirements.txt       # Pinned dependencies
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── polymarket.py  # Polymarket API client & data normalisation
│   │   └── stock.py       # Stock price / returns ingestion (1-sec bars)
│   ├── features/
│   │   ├── news_var.py        # NewsVar_t computation (bin-corrected variance)
│   │   ├── entropy.py         # H_t computation
│   │   ├── expected_value.py  # EV_t computation (Σ p_i x_i; p_yes for binary)
│   │   └── realised_var.py    # RealizedVar_k with non-overlapping windows
│   ├── model/
│   │   ├── ardl.py        # ARDL specification, estimation, diagnostics
│   │   └── lag_select.py  # AIC/BIC lag-order selection
│   └── utils/
│       ├── time_grid.py   # Shared non-overlapping interval logic
│       └── validation.py  # Input/output sanity checks
├── tests/                 # Unit + integration tests (mirrors src/)
├── notebooks/             # Exploratory analysis only
└── outputs/               # Model results, tables, plots (git-ignored)
```

---

## Coding Conventions

- **Language:** Python 3.10+
- **Style:** PEP 8; max line length 100.
- **Type hints** on all public function signatures.
- **Docstrings:** Google style; every public function documents parameters, returns, and raises.
- **Logging:** Use `logging` (not `print`); one logger per module.
- **Dependencies:** Minimise; prefer `numpy`, `pandas`, `statsmodels`, `scipy`, `requests`/`httpx`. Pin versions in `requirements.txt`.
- **No notebooks in the critical path** — all production logic lives in `src/`.

---

## Security Requirements

- **API keys / secrets** must live in environment variables or a `.env` file. Never commit them.
- `.env` and any credential files are listed in `.gitignore` from the start.
- Polymarket and brokerage API responses are validated before use (schema checks).
- No `eval()` or dynamic code execution on external data.

---

## Documentation Requirements

- This `CLAUDE.md` is the single source of truth for development workflow.
- Each module has a top-level docstring explaining its role.
- The `config.yaml` is commented inline.
- Key design decisions (e.g., choice of "time 0", lag order criteria, bin-edge handling) are documented in code comments **and** summarised in a `DECISIONS.md` file created as decisions are made.

---

## Phased Development Workflow

### Phase 0 — Project scaffolding
- [x] Create `CLAUDE.md`
- [ ] Create repo structure (`src/`, `tests/`, `config.yaml`, `.gitignore`, `requirements.txt`)
- [ ] Initialise virtual environment
- **⛔ STOP — review scaffolding before proceeding.**

### Phase 1 — Data ingestion
- [ ] Implement `src/data/polymarket.py` — fetch & normalise Polymarket event data (probabilities, bin edges).
- [ ] Implement `src/data/stock.py` — fetch 1-second stock return data for the relevant ticker.
- [ ] Write unit tests for both modules.
- **⛔ STOP — verify data quality and schema before proceeding.**

### Phase 2 — Feature engineering
- [x] Implement `src/utils/time_grid.py` — define the shared non-overlapping interval grid.
- [x] Implement `src/features/realised_var.py` — realised variance per interval (dt = 1 s in prod; 60 s in dev).
- [x] Implement `src/features/news_var.py` — bin-corrected news variance (or Bernoulli for binary markets).
- [x] Implement `src/features/entropy.py` — Shannon entropy from Polymarket probabilities.
- [x] Implement `src/features/expected_value.py` — EV_t = Σ p_i x_i (or p_yes for binary markets).
- [x] Implement `src/utils/validation.py` — input/output checks.
- [x] Write unit tests; verify non-overlapping property with edge-case tests.
- **⛔ STOP — review feature outputs, sanity-check against toy examples.**

### Phase 3 — ARDL model
- [x] Implement `src/model/lag_select.py` — AIC/BIC lag selection over (p,q,r,s) grid (D-020).
- [x] Implement `src/model/ardl.py` — OLS-on-design-matrix estimation (D-024), HAC/HC3 SEs (D-021), log1p LHS transform (D-023), leading-NaN trim (D-022).
- [x] Write tests with synthetic data where the true DGP is known (38 ardl + 21 lag_select tests).
- **⛔ STOP — review model specification and diagnostics (in-sample only; walk-forward deferred to a future phase per D-025).**

### Phase 4 — End-to-end pipeline & results
- [x] Event-swap config shape: per-event fields moved into
  `event_ticker_map`, top-level `active_event_id` selects the active
  entry; resolver in `src/utils/config.py` (D-027).
- [x] HQIC added as a third lag-selection criterion alongside AIC/BIC
  (D-026, computed manually from the log-likelihood since `OLSResults`
  has no `hqic` attribute).
- [x] Implement `src/pipeline.py` — `run_pipeline(cfg, anchor=...,
  now=..., features_override=...)` ties Phases 1–3 together into a
  single `PipelineResult`.
- [x] Implement `src/report.py` — writes `outputs/<event_id>/<timestamp>/`
  with CSV + LaTeX tables (features, coefficients with significance
  stars, diagnostics, lag_candidates), `summary.txt` + statsmodels
  `summary.tex`, and matplotlib+seaborn plots (features, fit vs
  actual, residuals). Default format is `"both"` (D-028).
- [x] Implement `src/main.py` — CLI entry point with `--config`,
  `--event`, `--format`, `--root-dir`, `--anchor`, `--no-plots`,
  `--dry-run`, `--log-level`.
- [x] Write tests: `tests/utils/test_config.py` (16 resolver tests),
  `tests/test_pipeline.py` (9 end-to-end tests using the
  `features_override` hook), `tests/test_main.py` (8 CLI tests).
- [x] Run on real data; store outputs in `outputs/nflx_q1_2026/…`.
- [x] Produce summary tables and plots.
- **⛔ STOP — final review before any publication or sharing.**

---

## Open-Questions Protocol

> **Before making any non-trivial design decision, surface the question explicitly and wait for confirmation.**

Current open questions (to resolve before or during Phase 1):

1. **Polymarket data source:** REST API, CLOB API, or a third-party archive? What authentication is needed?
2. **Stock data source:** Which provider for 1-second bars (Polygon, Alpaca, IBKR, etc.)? Cost / rate-limit constraints?
3. **Event-to-ticker mapping:** Is there a fixed list of events, or should the system discover them dynamically?
4. **"Time 0" anchor:** How far back should the realised-variance lookback start? (e.g., market open on event day? 24 hours prior?)
5. **Bin-edge conventions:** Are Polymarket bins always contiguous with no gaps? How are edge cases (e.g., "above X" open-ended bins) handled?
6. **Log base for entropy:** Natural log (nats) or log-base-2 (bits)? (Default: natural log.)
7. **ARDL lag ceilings:** What is the maximum lag order to search over for each regressor group (p for RealizedVar, q for NewsVar, r for Entropy)? Should they be allowed to differ?
8. **Output format:** Tables only, or also LaTeX-ready output for a paper?

---

## Skills & Agents

The following local skills and agents are available and **should be used whenever relevant**:

| Skill / Agent | When to use |
|---------------|-------------|
| **simplify** | After completing any module — review for reuse, quality, and efficiency. |
| **claude-api** | If any component needs to call the Claude/Anthropic API. |
| **pdf** | To read or produce PDF reports of results. |
| **xlsx** | To read/write Excel files (data import/export). |
| **schedule** | To set up recurring data-fetch or model-refit jobs. |
| **skill-creator** | To create new project-specific skills if a recurring workflow emerges. |
| **Plan agent** | Use before each phase to design the implementation strategy. |
| **Explore agent** | Use to search the codebase when debugging or onboarding. |
| **general-purpose agent** | Use for complex multi-step research tasks (e.g., Polymarket API docs). |

**Instruction:** Before each phase, consider which skills/agents apply and invoke them proactively.

---

## Reminders

- **Do not write application code until CLAUDE.md is reviewed and approved.**
- **Stop at every ⛔ checkpoint** and present results for review.
- **Surface open questions** rather than making silent assumptions.
- **Commit early, commit often** — one logical unit per commit.
