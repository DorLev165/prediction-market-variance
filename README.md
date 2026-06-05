# Prediction Market Signals and Stock Variance Around Macro Announcements

Investigates whether prediction market probabilities predict stock variance around scheduled macroeconomic announcements. Uses minute-level Polymarket data combined with 1-second IBKR price bars for SPY, Caterpillar, JPMorgan, and FedEx, alongside a hand-built panel of 63 macro events.

## Key Findings

- Constructed three uncertainty measures from prediction market distributions (news variance with uniform-within-bin correction, Shannon entropy, expected value) and tested predictive power on realized variance via ARDL models with Newey-West HAC standard errors
- Found joint significance in only 1 of 11 experiments (SPY x Annual 2025 GDP, Bonferroni-adjusted Wald p = 0.012)
- Out-of-sample R-squared of 0.137 and 91% RMSE improvement over a naive persistence forecast for the significant result

## Architecture

```
src/
  data/
    polymarket.py          # Polymarket API client & data normalization
    stock.py               # Stock price fetcher (yfinance)
    stock_ibkr.py          # IBKR 1-second bar provider
  features/
    entropy.py             # Shannon entropy from outcome probabilities
    expected_value.py      # Expected value from bin midpoints
    news_variance.py       # Variance with discretization bias correction
    realized_variance.py   # RV from sub-interval returns (two-tier resolution)
  model/
    ardl.py                # ARDL estimation, HAC/HC3 SEs, diagnostics
  cross_sectional/         # Cross-sectional macro panel analysis
    macro_panel.py         # Panel construction across 63 macro events
    regressions.py         # Panel regressions
    macro_catalog.py       # Event catalog management
  pipeline.py              # End-to-end experiment orchestration
  experiment.py            # Single-event experiment runner
  report.py                # Results reporting and visualization
  backtest.py              # Out-of-sample backtesting
```

## Methodology

1. **Data ingestion**: Polymarket outcome probabilities at minute resolution + IBKR 1-second OHLCV bars
2. **Feature engineering**: News variance (uniform-within-bin correction), Shannon entropy, expected value from prediction market distributions
3. **Realized variance**: Computed at 60-second model intervals from 60 non-overlapping 1-second log-returns per interval
4. **ARDL estimation**: OLS with Newey-West HAC standard errors, lag orders selected via AIC/BIC
5. **Validation**: Rolling out-of-sample backtests, Bonferroni correction for multiple testing

## Quick Start

```bash
pip install -r requirements.txt
cp .env.example .env  # Add Polymarket API + IBKR credentials
```

Run a single experiment:

```bash
python run_gdp_experiment.py
```

Launch the Streamlit dashboard:

```bash
streamlit run app.py
```

## Tech Stack

Python, statsmodels (ARDL/HAC), pandas, NumPy, Polymarket API, IBKR API, Streamlit
