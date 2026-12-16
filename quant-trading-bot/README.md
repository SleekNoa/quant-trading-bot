# QuantBot — Research-First Quantitative Strategy Platform

QuantBot separates strategy research from broker execution. The research
runner evaluates built-in candidate strategies across multiple US equity and
ETF symbols with rolling walk-forward folds and stores a JSON experiment
report. Research results are never submitted to a broker. Broker execution
defaults to disabled and requires an explicit approved-strategy entry.

## Research a Universe

From this directory, install dependencies and run a small universe experiment:

```bash
pip install -r requirements.txt
python -m research.run --limit 20 --train-bars 252 --test-bars 63
```

The command fetches verified market data, evaluates the built-in strategies
over each eligible symbol, and writes a report under `research/runs/`. The
report records the selected symbols, data fingerprints, fold periods, summary
metrics, and skipped symbols. Synthetic data is excluded from research by
default. To choose symbols or strategies explicitly:

```bash
python -m research.run --symbols SPY,QQQ,AAPL,MSFT --strategies macd,rsi,sma
```

Available strategy names are `sma`, `rsi`, `macd`, `bollinger`,
`stochastic`, and `directional_change`. Results are labeled `research_only`;
there is no automatic promotion or broker connection in the research runner.

## Broker Execution

Broker execution is disabled by default. The runtime requires
`QUANTBOT_EXECUTION_ENABLED=true` and an explicit strategy entry in
`QUANTBOT_APPROVED_STRATEGIES` before the existing paper-trading path can
submit orders. The broker always uses Alpaca paper mode. The runtime also
rejects simulated, unverified, or stale data and checks daily loss and a
persisted account high-water mark. Research performance does not automatically
approve a strategy for deployment.

## Existing Application

### Install dependencies
```bash
pip install -r requirements.txt
```

### Configure optional paper-broker credentials

Set these in your shell environment or in a local ignored `.env` file. Never
commit credential values.

```
ALPHAVANTAGE_API_KEY=your_key   # alphavantage.co — free, no card
ALPACA_API_KEY=your_key         # app.alpaca.markets → Paper Trading
ALPACA_SECRET_KEY=your_secret
```

### 3. Run (Single Ticker Mode)
```bash
python main.py
```

### 4. Run (Multi-Ticker Scan Mode)
The bot scans 284 tickers and executes on the best signal:
```bash
# Multi-ticker is enabled by default in config/settings.py
python main.py
```

Without a market-data provider response, data loading fails closed. For
offline experiments, explicitly set `USE_SIMULATED_DATA = True`; simulated
data cannot pass the broker execution gate.

---

## V1 Features

### Core Pipeline (7 Phases)
1. **Market Data** — yfinance / Alpha Vantage with SSL certificate fix
2. **Indicator Prep** — MACD, RSI, BB, Stochastic, ADX, OBV
3. **Regime Detection** — Trending vs ranging via ADX
4. **Strategy Engine** — 6-plugin ensemble with voting
5. **Engine Backtest** — Historical validation + walk-forward + Monte Carlo
6. **Risk Evaluation** — VaR/CVaR sizing, circuit breakers, stress testing
7. **Paper Trade** — Alpaca execution (only on high-conviction signals)

### Strategy Engine
- **MACD** — Momentum crossover with regime weighting
- **RSI** — Mean reversion oscillator
- **Bollinger** — Volatility breakout
- **Stochastic** — Overbought/oversold timing
- **SMA** — Trend following
- **Directional Change (DC)** — Event-driven signals
- **MOO3** — Genetic programming evolved strategy (optional)

### Risk Management
- **Probability Gate** — Logistic model requires P(up) ≥ 60%
- **VaR Position Sizing** — Risk-adjusted position calculation
- **Monte Carlo Stress Test** — 10,000-path robustness check
- **Circuit Breakers** — Drawdown and daily loss limits
- **Exit Monitor** — Trailing stop, time-based, take-profit

### Validation
- **Walk-Forward** — Rolling out-of-sample validation (17 folds)
- **Monte Carlo** — Permutation-based sequence risk analysis
- **Contribution Analysis** — Shows each strategy's impact on decisions

---

## Project Structure

```
quant-trading-bot/
├── main.py                                 ← Entry point
├── fix_ssl_corporate.py                    ← SSL certificate fix (machine-specific)
├── TICKERS.csv                             ← 284-ticker universe
│
├── quant-trading-bot/
│   ├── config/settings.py                  ← All configuration parameters
│   ├── data/market_data.py                 ← Yahoo/Alpha Vantage fetch
│   ├── data/multi_ticker.py                ← Multi-ticker scanner
│   │
│   ├── strategies/
│   │   ├── strategy_engine.py              ← Multi-strategy voting engine
│   │   ├── plugins.py                      ← Strategy registration
│   │   ├── macd_strategy.py                ← MACD signals
│   │   ├── rsi_strategy.py                 ← RSI signals
│   │   ├── bollinger_strategy.py           ← BB signals
│   │   ├── stochastic_strategy.py          ← Stochastic signals
│   │   ├── moving_average_strategy.py      ← SMA signals
│   │   ├── directional_change_strategy.py  ← DC signals
│   │   ├── adx_filter.py                   ← Trend strength filter
│   │   ├── obv_filter.py                   ← Volume confirmation
│   │   └── probability_estimator.py        ← P(up) model
│   │
│   ├── backtesting/
│   │   ├── backtester.py                   ← Historical simulation
│   │   ├── walk_forward.py                 ← WF validation
│   │   └── monte_carlo.py                  ← MC robustness test
│   │
│   ├── genetic/
│   │   ├── gp_engine.py                    ← MOO3 GP engine
│   │   ├── run_genetic.py                  ← MOO3 CLI trainer
│   │   ├── fitness.py                      ← Trade simulation
│   │   ├── gp_tree.py                      ← Tree structures
│   │   ├── nsga2.py                      ← NSGA-II selection
│   │   └── sharpe_selector.py              ← Modified Sharpe
│   │
│   ├── risk/risk_manager.py                ← VaR/CVaR, sizing
│   ├── execution/broker.py                 ← Alpaca paper trading
│   ├── execution/exit_monitor.py           ← Position exits
│   ├── portfolio/signal_ranker.py          ← Multi-ticker ranking
│   └── utils/logger.py                     ← Logging utilities
│
├── models/                                 ← Trained models (gitignored)
│   └── moo3_best.pkl
│
├── logs/                                   ← Log files (gitignored)
├── .env                                    ← API keys (never commit)
├── requirements.txt
└── Dockerfile
```

---

## Testing

### Run Validation Tests
```bash
python test_imports.py          # Verify all modules import
python test_strategy_engine.py  # Test strategy evaluation
python test_backtest.py         # Test backtesting engine
```

### Train MOO3 Model
```bash
python quant-trading-bot/genetic/run_genetic.py --pop 50 --gens 50
```

---

## Configuration (`config/settings.py`)

| Setting | Default | Description |
|---|---|---|
| `USE_MULTI_TICKER` | True | Scan 284 tickers for best signal |
| `USE_MOO3_PLUGIN` | True | Use trained GP strategy |
| `MIN_SIGNAL_PROBABILITY` | 60 | P(up) threshold for trades |
| `INITIAL_CAPITAL` | 100,000 | Starting paper-trade capital |
| `STOP_LOSS_PCT` | 5% | Per-trade stop loss |
| `TAKE_PROFIT_PCT` | 8% | Per-trade take profit |
| `MOO3_PLUGIN_WEIGHT` | 2.5 | MOO3 contribution weight |

---

## V1 Release Notes

### Fixed Issues
- ✅ MOO3 logging contradiction resolved
- ✅ Walk-forward reporting now distinguishes traded vs zero-trade folds
- ✅ Backtest warnings for concerning drawdown metrics
- ✅ Contribution analysis shows strategy impact percentages

### Known Considerations
- SSL certificate fix (`fix_ssl_corporate.py`) is machine-specific
- Model files (`.pkl`) in `models/` are gitignored
- `.env` file with API keys is gitignored

---

## Workflow

- **Phase 1 — Research:** Reproducible multi-symbol walk-forward experiments.
- **Phase 2 — Paper trade:** Only explicitly approved strategies, after validation.
- **Phase 3 — Live execution:** Future stage; requires separate operational and risk review.

## Phase 1 safety controls

- Provider failures raise an error; synthetic data is used only when explicitly
  enabled and is marked in the returned frame and dashboard.
- Paper execution defaults to disabled. To enable the existing paper path,
  configure `QUANTBOT_EXECUTION_ENABLED=true` and set
  `QUANTBOT_APPROVED_STRATEGIES=ensemble` in the process environment. The
  Streamlit Admin page is read-only and never displays credentials.
- The broker adapter always connects to Alpaca's paper endpoint. No live mode
  is available through runtime configuration.
- `.dockerignore` excludes `.env`, Git metadata, caches, and local research/risk
  artifacts from Docker build contexts.
- A credential-bearing `.env` file existed in prior Git history. Rotate any
  credentials that may still be active and review provider activity. See
  [SECURITY.md](SECURITY.md); this repository change does not rewrite history.

Run the focused regression checks with:

```bash
python test_phase1_safety.py
```
