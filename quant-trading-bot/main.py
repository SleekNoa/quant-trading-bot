"""
QuantBot — Self-Evolving Multi-Strategy Paper Trading Bot
==========================================================
Run:
    python main.py

Pipeline (7 phases):
    1. Market data          (yfinance, or explicitly selected simulation)
    2. Indicator prep       (MACD, RSI, BB, Stoch, ADX, OBV columns)
    3. Regime detection     (trending vs ranging — drives engine weights)
    4. Strategy engine      (6 plugins vote: MACD, RSI, BB, Stoch, SMA, DC)
    5. Engine backtest      (per-strategy accuracy + ensemble metrics)
                            ├─ Walk-Forward Validation  [USE_WALK_FORWARD]
                            └─ Monte Carlo Robustness   [USE_BACKTEST_MC]
    6. Risk evaluation      (VaR sizing, circuit-breakers, MC stress test)
    7. Paper trade          (Alpaca — only fires on high-conviction signals)
    [opt] Multi-ticker scan (ranks signals across TICKERS before Phase 1
                             when USE_MULTI_TICKER = True)

Strategy framework:
    Long, Kampouridis & Papastylianou (2026). Multi-objective GP-based
    algorithmic trading using directional changes. AI Review 59:39.
    -> DC events, regime-aware weights, ensemble voting.

Risk framework:
    Wang, Zhao & Wang (2026). Integrated financial risk management
    framework. Case Studies in Thermal Engineering. ScienceDirect.
    -> VaR/CVaR sizing, circuit-breakers, Monte Carlo stress testing.

Probability gate:
    LogisticProbabilityModel — replaces broken Brownian-motion estimator.
    Trained on 6 engineered features; outputs calibrated P(up) 0-1.
    -> strategies/probability_estimator.py -> models/logistic_probability.py

Walk-forward validation:
    Deep et al. (2025). Walk-Forward Validation Framework. arXiv:2512.12924.
    -> backtesting/walk_forward.py

Monte Carlo robustness:
    Ahmed (2023). Sizing Strategies. arXiv:2309.09094.
    -> backtesting/monte_carlo.py
"""

import sys
import os
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(__file__))

# ── Auto-register all strategy plugins ────────────────────────────────────────
import strategies.plugins  # noqa — triggers @register_strategy decorators

from data.market_data import get_historical_data
from strategies.strategy_engine import (
    evaluate_strategies, detect_market_regime,
    generate_causal_signals, log_engine_report, log_contribution_analysis, list_strategies,
)
from features.indicators import prepare_indicators as _prepare_indicators
from application.market_analysis import analyze_feature_frame
from application.execution_policy import (
    issue_paper_order_authorization,
    paper_execution_block_reason,
)
from strategies.probability_estimator import (
    estimate_crossover_probability,
    reset_probability_model,
)
from backtesting.backtester import backtest_engine, log_per_strategy_report
from execution.broker import (
    buy, sell, get_account, get_position, get_today_activity, get_order_status,
)
from execution.exit_monitor import run_exit_monitor
from risk.risk_manager import (
    calculate_position_size, compute_historical_var, compute_cvar,
    check_drawdown_circuit_breaker, passes_signal_gate,
    check_daily_loss_limit, monte_carlo_stress_test, get_stop_loss_price,
)
from risk.equity_state import update_equity_state
from utils.logger import logger
from config.settings import (
    SYMBOL, INITIAL_CAPITAL, ALPACA_API_KEY,
    MACD_FAST, MACD_SLOW, MACD_SIGNAL,
    ADX_PERIOD, ADX_THRESHOLD, OBV_MA_PERIOD,
    USE_ADX_FILTER, USE_OBV_FILTER,
    VAR_CONFIDENCE, MAX_RISK_PER_TRADE_PCT,
    MAX_PORTFOLIO_DRAWDOWN_PCT, DAILY_LOSS_LIMIT_PCT,
    MIN_SIGNAL_PROBABILITY, USE_STOP_LOSS, STOP_LOSS_PCT,
    USE_TAKE_PROFIT, TAKE_PROFIT_PCT,
    RUN_STRESS_TEST, ASK_SAME_DAY_CONFIRM,
    # Walk-forward
    USE_WALK_FORWARD, WF_TRAIN_BARS, WF_TEST_BARS, WF_STEP_BARS,
    # Monte Carlo
    USE_BACKTEST_MC, MC_SIMULATIONS, MC_DD_SIMULATIONS, MC_SEED,
    # Multi-ticker
    USE_MULTI_TICKER, TICKERS, MULTI_TICKER_DELAY_SEC,
    MULTI_TICKER_MIN_BARS, MULTI_TICKER_TOP_N, TICKER_ALLOC_METHOD,
    # Strategy
    STRATEGY,
    # Exit Monitor
    USE_TRAILING_STOP, TRAILING_STOP_PCT,
    USE_TIME_EXIT, EXIT_MAX_HOLD_DAYS,
)
from config.runtime import load_runtime_config

_runtime_config = load_runtime_config()

from config.settings import USE_MOO3_PLUGIN, MOO3_PLUGIN_WEIGHT
from genetic.gp_engine import load_and_register_moo3

SEP  = "=" * 70
SEP2 = "-" * 70


# ── Formatting helpers ─────────────────────────────────────────────────────────
def _pct(v):  return f"+{v:.2f}%" if v >= 0 else f"{v:.2f}%"
def _usd(v):  return f"${v:>12,.2f}"


# ── Indicator prep ─────────────────────────────────────────────────────────────

def prepare_indicators(df):
    """
    Backwards-compatible wrapper around shared causal feature construction.
    """
    return _prepare_indicators(df)


# ── Backtest header ────────────────────────────────────────────────────────────

def print_backtest_header(result, symbol=SYMBOL):
    sharpe_note = (
        "  [good]"     if result["sharpe"] > 1.0 else
        "  [marginal]" if result["sharpe"] > 0.5 else
        "  [poor]"
    )
    # Drawdown notes: more explicit thresholds
    if result["max_drawdown"] > -10:
        dd_note = "  [comfortable]"
    elif result["max_drawdown"] > -20:
        dd_note = "  [moderate]"
    elif result["max_drawdown"] > -30:
        dd_note = "  [high]"
    else:
        dd_note = "  [very high - review risk]"

    logger.info(SEP)
    logger.info(f"  ENGINE BACKTEST  --  {symbol}")
    logger.info(SEP)
    logger.info(f"  {'Initial Capital':<26} {_usd(INITIAL_CAPITAL)}")
    logger.info(f"  {'Final Value':<26} {_usd(result['final_value'])}  <- {_pct(result['return_pct'])}")
    logger.info(SEP2)
    logger.info(f"  {'Buy & Hold':<26} {'':>13}  {_pct(result['buy_hold'])}")
    logger.info(f"  {'Alpha (vs B&H)':<26} {'':>13}  {_pct(result['return_pct'] - result['buy_hold'])}")
    logger.info(SEP2)
    logger.info(f"  {'Sharpe Ratio':<26} {result['sharpe']:>13.2f}{sharpe_note}")
    logger.info(f"  {'Max Drawdown':<26} {result['max_drawdown']:>12.2f}%{dd_note}")
    logger.info(f"  {'Avg Trade Return':<26} {result['avg_trade_pct']:>12.2f}%")
    logger.info(SEP2)
    logger.info(f"  {'Win Rate':<26} {result['win_rate']:>12.1f}%")
    logger.info(f"  {'Total Trades':<26} {result['n_trades']:>13}")
    logger.info(SEP)

    # Explicit warning for concerning metrics
    if result["max_drawdown"] < -50:
        logger.warning(
            f"  [WARN] Historical max drawdown of {result['max_drawdown']:.1f}% "
            f"suggests significant risk. Consider tighter stops or position scaling."
        )
    if result["return_pct"] - result["buy_hold"] < -50:
        logger.info(
            f"  Note: Negative alpha ({result['return_pct'] - result['buy_hold']:+.1f}%) "
            f"vs buy-and-hold is expected for active strategies that don't capture all upside. "
            f"The strategy may still be valuable if it provides downside protection."
        )


# ── Risk dashboard ─────────────────────────────────────────────────────────────

def print_risk_dashboard(cash, equity, var, cvar):
    logger.info(SEP2)
    logger.info("  RISK DASHBOARD")
    logger.info(SEP2)
    logger.info(f"  {'Portfolio Equity':<28} {_usd(equity)}")
    logger.info(f"  {'Available Cash':<28} {_usd(cash)}")
    logger.info(f"  {'1-day VaR (95%)':<28} {var*100:>12.2f}%  (${equity*var:,.0f} at risk)")
    logger.info(f"  {'CVaR (tail)':<28} {cvar*100:>12.2f}%  (${equity*cvar:,.0f} expected)")
    logger.info(f"  {'Max risk/trade':<28} {MAX_RISK_PER_TRADE_PCT*100:>12.1f}%")
    logger.info(f"  {'Drawdown circuit-break':<28} {MAX_PORTFOLIO_DRAWDOWN_PCT*100:>11.0f}%")
    if USE_STOP_LOSS:
        logger.info(f"  {'Stop-loss':<28} {'ON '+str(int(STOP_LOSS_PCT*100))+'%':>13}")
    else:
        logger.info(f"  {'Stop-loss':<28} {'OFF':>13}")
    logger.info(f"  {'MC stress test':<28} {'ON' if RUN_STRESS_TEST else 'OFF':>13}")
    logger.info(f"  {'Min signal prob':<28} {MIN_SIGNAL_PROBABILITY:>12}%")
    logger.info(SEP2)


# ── Walk-forward runner ────────────────────────────────────────────────────────

def run_walk_forward(df):
    """Run walk-forward validation and print the report.
    
    IMPORTANT: This validates the actual strategy engine being used in production,
    not individual strategies in isolation. The walk-forward strategy function
    uses the same evaluate_strategies logic as the live engine.
    """
    try:
        from backtesting.walk_forward import walk_forward_test, print_walk_forward_report
        from strategies import STRATEGY_FACTORY, DEFAULT_STRATEGY
        from strategies.strategy_engine import evaluate_strategies

        # ── Create a strategy function that mimics the live engine ─────────────────────
        # This ensures walk-forward validates what actually runs in production
        def engine_strategy_func(df_slice):
            return generate_causal_signals(df_slice, ADX_THRESHOLD)

        # ── Fallback: Use individual strategy if specified in settings ───────────────
        if STRATEGY and STRATEGY.strip():
            strategy_func = STRATEGY_FACTORY.get(STRATEGY)
            if strategy_func is not None:
                logger.info(f"           Walk-forward: using individual strategy '{STRATEGY}'")
            else:
                logger.warning(f"           Walk-forward: unknown strategy '{STRATEGY}', using engine ensemble")
                strategy_func = engine_strategy_func
        else:
            logger.info("           Walk-forward: using strategy engine ensemble (validates actual live logic)")
            strategy_func = engine_strategy_func

        logger.info(
            f"           Walk-forward params: "
            f"train={WF_TRAIN_BARS} bars, test={WF_TEST_BARS} bars, "
            f"step={WF_STEP_BARS or WF_TEST_BARS} bars"
        )

        results, summary = walk_forward_test(
            df,
            strategy_func,
            train_bars=WF_TRAIN_BARS,
            test_bars=WF_TEST_BARS,
            step_bars=WF_STEP_BARS,
        )
        print_walk_forward_report(results, summary)

    except ImportError as exc:
        logger.warning(f"           Walk-forward skipped (import error): {exc}")
    except Exception as exc:
        logger.warning(f"           Walk-forward error: {exc}")


# ── Monte Carlo runner ─────────────────────────────────────────────────────────


def run_backtest_monte_carlo(result):
    """Extract trade returns from backtest result and run MC robustness test."""
    try:
        from backtesting.monte_carlo import (
            monte_carlo_test, monte_carlo_max_drawdown,
            extract_trade_returns, print_monte_carlo_report,
        )

        logger.info("[MC DEBUG] result has 'trades'? %s  len=%d",
                    "trades" in result,
                    len(result.get("trades", [])))
        logger.info("[MC DEBUG] result has 'trade_returns'? %s  len=%d",
                    "trade_returns" in result,
                    len(result.get("trade_returns", [])))

        # Prefer pre-computed returns if they exist
        returns = result.get("trade_returns", None)

        if returns is None or len(returns) == 0:
            # Fallback to extracting from trades list
            trades = result.get("trades", [])
            returns = extract_trade_returns(trades)

        if len(returns) < 3:
            logger.info(
                f"           Monte Carlo skipped: "
                f"need >= 3 closed trades, got {len(returns)}"
            )
            return

        logger.info(
            f"           Running {MC_SIMULATIONS:,} MC paths "
            f"over {len(returns)} closed trades..."
        )

        import numpy as np
        from collections import Counter

        # ── Temporary diagnostics ──────────────────────────────────────────────
        # logger.info("[MC DIAG] Number of trades: %d", len(returns))
        # logger.info("[MC DIAG] Mean trade return: %.4f%%", np.mean(returns))
        # logger.info("[MC DIAG] Std dev of trade returns: %.4f%%", np.std(returns))
        # logger.info("[MC DIAG] Min / Max return: %.2f%% / %.2f%%", np.min(returns), np.max(returns))

        # unique_returns = np.unique(np.round(returns, 4))  # round to 4 decimals to catch near-duplicates
        # logger.info("[MC DIAG] Number of unique return values (rounded 4 dec): %d", len(unique_returns))
        # logger.info("[MC DIAG] First 8 unique values: %s", unique_returns[:8].tolist())

        # from collections import Counter
        # common = Counter(np.round(returns, 4)).most_common(6)
        # logger.info("[MC DIAG] 6 most common rounded returns: %s", common)

        mc = monte_carlo_test(
            returns,
            simulations=MC_SIMULATIONS,
            initial_capital=float(INITIAL_CAPITAL),
            seed=MC_SEED,
        )
        dd = monte_carlo_max_drawdown(
            returns,
            simulations=MC_DD_SIMULATIONS,
            initial_capital=float(INITIAL_CAPITAL),
            seed=MC_SEED,
        )
        print_monte_carlo_report(mc, dd)

    except ImportError as exc:
        logger.warning(f"           Monte Carlo skipped (import error): {exc}")
    except Exception as exc:
        logger.warning(f"           Monte Carlo error: {exc}")


# ── Multi-ticker scanner ───────────────────────────────────────────────────────

def run_multi_ticker_scan() -> str:
    """
    Scan all TICKERS, rank signals, and return the best symbol to trade.

    Returns the ticker with the highest BUY score, or SYMBOL if no BUY
    signals were found.
    """
    try:
        from data.multi_ticker import fetch_all_tickers
        from portfolio.signal_ranker import (
            rank_signals, allocate_capital, print_ranking_report,
        )
        from strategies import STRATEGY_FACTORY
        from backtesting.backtester import backtest_engine as backtest

        logger.info(SEP)
        logger.info(f"  MULTI-TICKER SCAN  ({len(TICKERS)} tickers)")
        logger.info(SEP)

        ticker_data = fetch_all_tickers(
            TICKERS,
            delay_sec=MULTI_TICKER_DELAY_SEC,
            min_bars=MULTI_TICKER_MIN_BARS,
        )

        if not ticker_data:
            logger.warning("           No tickers loaded — falling back to SYMBOL")
            return SYMBOL

        strategy_func = STRATEGY_FACTORY.get(STRATEGY)
        if strategy_func is None:
            strategy_func = STRATEGY_FACTORY.get("macd", list(STRATEGY_FACTORY.values())[0])

        ticker_results: dict = {}

        for ticker, df in ticker_data.items():
            try:
                # Prepare indicators for this ticker
                _df = prepare_indicators(df)

                # Get engine decision
                regime   = detect_market_regime(_df, ADX_THRESHOLD)
                decision, report = evaluate_strategies(_df, regime=regime)

                # Quick backtest for Sharpe
                bt = backtest(_df, symbol=ticker, log_trades=False, log_info=False)

                # Probability estimate (reset model per ticker)
                reset_probability_model()
                probs = estimate_crossover_probability(_df, log_selection=False)

                ticker_results[ticker] = {
                    "decision":   decision,
                    "sharpe":     bt.get("sharpe",     0.0),
                    "return_pct": bt.get("return_pct", 0.0),
                    "prob_up":    probs["buy_3d_pct"] / 100.0,
                    "price":      float(_df.iloc[-1]["close"]),
                    "n_trades":   bt.get("n_trades",   0),
                }

            except Exception as exc:
                logger.warning(f"           {ticker}: analysis failed — {exc}")
                continue

        # Reset for the main pipeline
        reset_probability_model()

        ranked = rank_signals(ticker_results, top_n=MULTI_TICKER_TOP_N)
        if ranked:
            allocate_capital(ranked, float(INITIAL_CAPITAL), method=TICKER_ALLOC_METHOD)
            # Show which symbol will be used for execution
            best_ticker = ranked[0]["ticker"]
            print_ranking_report(ranked, float(INITIAL_CAPITAL), symbol_in_use=best_ticker)
            logger.info(f"           Best signal: {best_ticker}  (score={ranked[0]['score']:.3f})")
            return best_ticker

        logger.info("           No actionable BUY signals found — using configured SYMBOL")
        return SYMBOL

    except ImportError as exc:
        logger.warning(f"           Multi-ticker scan skipped (import error): {exc}")
        return SYMBOL
    except Exception as exc:
        logger.warning(f"           Multi-ticker scan error: {exc} — using SYMBOL")
        return SYMBOL


# ══════════════════════════════════════════════════════════════════════════════
# Main pipeline
# ══════════════════════════════════════════════════════════════════════════════

def run():
    # ── [opt] Multi-ticker pre-scan ────────────────────────────────────────────
    # Runs before Phase 1 when USE_MULTI_TICKER is True.
    # Scans TICKERS, ranks signals, returns the best symbol for the pipeline.
    active_symbol = SYMBOL
    if USE_MULTI_TICKER:
        logger.info("[M-T]  Multi-ticker scan running before Phase 1...")
        active_symbol = run_multi_ticker_scan()
        logger.info(f"[M-T]  Pipeline will execute on: {active_symbol}")

    logger.info(SEP)
    logger.info(f"  QuantBot  |  {active_symbol}  |  6-plugin engine")
    logger.info(f"  Registered strategies: {', '.join(list_strategies())}")
    logger.info(f"  Prob gate: LogisticModel  |  "
                f"WF: {'ON' if USE_WALK_FORWARD else 'OFF'}  |  "
                f"MC: {'ON' if USE_BACKTEST_MC else 'OFF'}  |  "
                f"Multi-ticker: {'ON' if USE_MULTI_TICKER else 'OFF'}")
    logger.info(SEP)

    # ── 1. Market Data ─────────────────────────────────────────────────────────
    logger.info("[ 1 / 7 ]  Downloading market data...")
    df = get_historical_data(symbol=active_symbol) if USE_MULTI_TICKER else get_historical_data()

    # Drop any trailing bars where close is NaN — these corrupt all downstream metrics
    df = df[df["close"].notna()]
    if df.empty:
        logger.error("           DataFrame empty after NaN drop — aborting")
        logger.info(SEP + "\n")
        return

    logger.info(f"           {len(df)} bars loaded ({df.index[0].date()} -> {df.index[-1].date()})")

    # ── 2. Compute all indicator columns ──────────────────────────────────────
    logger.info("[ 2 / 7 ]  Computing indicators...")
    df = prepare_indicators(df)
    logger.info("           MACD / RSI / Bollinger / Stochastic / ADX / OBV ready")

    # ── One-time MOO3 registration ────────────────────────────────────
    if USE_MOO3_PLUGIN:
        if load_and_register_moo3(df, weight=MOO3_PLUGIN_WEIGHT):
            logger.info("  [MOO3] Model loaded and registered successfully")
        else:
            logger.info("  [MOO3] No saved model — run: python genetic/run_genetic.py")

    # ── 3. Regime detection ───────────────────────────────────────────────────
    logger.info("[ 3 / 7 ]  Detecting market regime...")
    analysis = analyze_feature_frame(
        df,
        active_symbol,
        regime_threshold=ADX_THRESHOLD,
        reset_probability_model=False,
    )
    regime = analysis.regime

    # ── 4. Strategy engine + probability gate (live signal) ───────────────────
    logger.info("[ 4 / 7 ]  Running strategy engine (live signal)...")
    decision, report = analysis.decision, analysis.report
    log_engine_report(report)
    log_contribution_analysis(report)

    latest = df.iloc[-1]
    price = float(latest["close"])

    # Guard: last bar sometimes has NaN close (unsettled tick from yfinance).
    # Walk back through recent bars to find the last valid price.
    if not np.isfinite(price):
        valid_closes = df["close"].dropna()
        if valid_closes.empty:
            logger.error("           No valid close prices in data — aborting")
            logger.info(SEP + "\n")
            return
        price = float(valid_closes.iloc[-1])
        logger.warning(f"           Last bar close is NaN — using most recent valid close: ${price:.2f}")
    latest_date = df.index[-1].strftime("%Y-%m-%d")
    logger.info(f"           Date  : {latest_date}   Price : ${price:.2f}")

    # Probability gate — LogisticProbabilityModel (replaces Brownian estimator)
    probs = analysis.probabilities
    logger.info(f"           Forecast: {probs['explanation']}")

    # ── 5. Engine backtest ────────────────────────────────────────────────────
    logger.info("[ 5 / 7 ]  Running engine backtest...")
    result = backtest_engine(df, symbol=active_symbol)
    print_backtest_header(result, symbol=active_symbol)
    if "per_strategy" in result:
        log_per_strategy_report(result["per_strategy"])

    # ── 5a. Walk-Forward Validation ───────────────────────────────────────────
    if USE_WALK_FORWARD:
        logger.info("[ 5a ]  Walk-forward validation (out-of-sample)...")
        run_walk_forward(df)
    else:
        logger.info("[ 5a ]  Walk-forward: disabled (USE_WALK_FORWARD=False)")

    # ── 5b. Monte Carlo Robustness Test ───────────────────────────────────────
    if USE_BACKTEST_MC:
        logger.info("[ 5b ]  Monte Carlo backtest robustness...")
        run_backtest_monte_carlo(result)
    else:
        logger.info("[ 5b ]  Monte Carlo backtest: disabled (USE_BACKTEST_MC=False)")

    # ── 6+7. Risk evaluation + paper trade ────────────────────────────────────
    logger.info("[ 6 / 7 ]  Risk evaluation + paper trade...")

    # Strategy discovery and validation are deliberately separated from
    # broker execution. Execution requires both an explicit enable flag and
    # a strategy name on the approval list.
    strategy_id = "ensemble"
    block_reason = paper_execution_block_reason(_runtime_config, strategy_id, df)
    if block_reason:
        logger.warning("           Execution blocked: %s", block_reason)
        logger.info(SEP + "\n")
        return

    alpaca_ready = bool(ALPACA_API_KEY and ALPACA_API_KEY not in ("", "YOUR_KEY"))
    if not alpaca_ready:
        logger.info("           Alpaca paper credentials are not configured — skipping orders")
        logger.info(SEP + "\n")
        return

    account = get_account()
    if account is None:
        logger.error("           Cannot reach Alpaca — aborting")
        logger.info(SEP + "\n")
        return

    cash   = account["cash"]
    equity = account["equity"]
    daily_pnl = equity - account["last_equity"]
    var    = analysis.historical_var
    cvar   = analysis.cvar
    print_risk_dashboard(cash, equity, var, cvar)

    # Persist the account high-water mark so a restart cannot reset drawdown.
    risk_halt = False
    try:
        equity_state = update_equity_state(account["account_id"], equity)
    except Exception as exc:
        logger.error(f"[risk] Unable to load/save equity high-water mark: {exc}; execution halted")
        risk_halt = True
    if not risk_halt and check_drawdown_circuit_breaker(equity, equity_state["peak_equity"]):
        risk_halt = True
    if check_daily_loss_limit(daily_pnl, equity):
        risk_halt = True
    if risk_halt:
        logger.warning("[risk] New entries are halted; protective exits remain available")

        # ── Exit monitor — runs BEFORE engine decision ─────────────────────────────
        # Checks take-profit, trailing stop, and time-based exit independently of
        # the strategy engine. Mirrors the sell logic in genetic/fitness.py.
        # Reference: Long et al. (2026), Section 4.
    logger.info("[ 6a ]  Exit monitor (take-profit / trailing stop / time-based)...")
    try:
        exit_authorization = issue_paper_order_authorization(
            _runtime_config,
            strategy_id,
            active_symbol,
            df,
            action="exit",
            risk_controls_passed=True,
        )
    except PermissionError as exc:
        logger.error("[execution] Protective exit authorization failed: %s", exc)
        exit_authorization = None
    if exit_authorization is None:
        logger.info("[execution] No broker orders permitted without paper authorization")
        logger.info(SEP + "\n")
        return
    exited = run_exit_monitor(
        active_symbol,
        price,
        df,
        authorization=exit_authorization,
    )
    if exited:
        logger.info("           Position closed by exit monitor — skipping engine decision")
        logger.info(SEP + "\n")
        return

    # No actionable signal
    if decision == "HOLD":
        position = get_position(active_symbol)
        if position:
            logger.info(
                f"           Holding {position['qty']}x {active_symbol}  "
                f"(P&L: ${position['unrealized_pl']:+,.2f})"
            )
        else:
            logger.info("           Engine says HOLD — flat, no action")
        logger.info(SEP + "\n")
        return

    # Signal quality gate (probability filter from LogisticModel)
    if decision == "BUY":
        cross_dir = 1
    elif decision == "SELL":
        cross_dir = -1
    else:
        logger.info("           Decision not actionable — skipping probability gate")
        logger.info(SEP + "\n")
        return

    if decision == "BUY" and risk_halt:
        logger.warning("[risk] BUY rejected because a portfolio risk limit is active")
        logger.info(SEP + "\n")
        return

    # Probability gates apply to new entries. An existing long position must
    # still be allowed to close on a SELL signal.
    if decision == "BUY" and not passes_signal_gate(
        probs["buy_3d_pct"], probs["sell_3d_pct"], cross_dir
    ):
        logger.info("           Trade blocked by signal quality gate (logistic probability)")
        logger.info(SEP + "\n")
        return

    # ── SELL path ────────────────────────────────────────────────────────
    if decision == "SELL":
        logger.info("[ 7 / 7 ]  Executing SELL...")

        # Guard: only sell if we actually hold a position
        position = get_position(active_symbol)
        if not position or position["qty"] <= 0:
            logger.warning(
                f"[risk] SELL rejected — no position open in {active_symbol}"
            )
            logger.info(SEP + "\n")
            return

        # Guard: drawdown check on the position itself
        if position["unrealized_pl"] < -(equity * MAX_PORTFOLIO_DRAWDOWN_PCT):
            logger.warning(
                f"[risk] SELL rejected — risk limits  "
                f"(unrealized P&L ${position['unrealized_pl']:+,.2f} "
                f"exceeds drawdown limit)"
            )
            # Still sell — this is a protective exit, not a block.
            # Log the warning but allow the sell to proceed.

        logger.info(
            f"           Selling {position['qty']}x {active_symbol}  "
            f"(entry=${position['avg_entry_price']:.2f}  "
            f"P&L=${position['unrealized_pl']:+,.2f})"
        )
        order = sell(active_symbol, authorization=exit_authorization)
        if order is not None:
            state = get_order_status(order["order_id"])
            logger.info(
                "           SELL order status: %s (%s filled at %s)",
                state["status"], state["filled_qty"], state["filled_avg_price"],
            )
        logger.info(SEP + "\n")
        return

        # BUY path
        # ── Same-day duplicate guard ──────────────────────────────────────────────
    activity = get_today_activity(active_symbol)

    has_position = activity["has_open_position"]
    bought_today = activity["bought_qty"] > 0
    pending_buy = activity["pending_buy_count"] > 0
    pending_sell = activity["pending_sell_count"] > 0

    if bought_today or pending_buy:
        logger.warning(
            f"[main] WARNING: Duplicate guard triggered for {active_symbol}: "
            f"open_position={has_position} | bought_qty={activity['bought_qty']} "
            f"| pending_buy={activity['pending_buy_count']} "
            f"| pending_sell={activity['pending_sell_count']}"
        )
        if not ASK_SAME_DAY_CONFIRM:
            logger.info("[main] ASK_SAME_DAY_CONFIRM=False — skipping duplicate BUY automatically.")
            logger.info(SEP + "\n")
            return

        while True:
            try:
                answer = input(
                    f"\nWARNING: Active position/order exists for {active_symbol}. "
                    f"Execute ANOTHER BUY? [Y/N]: "
                ).strip().upper()
            except EOFError:
                logger.warning("[main] Non-interactive mode — skipping duplicate BUY automatically")
                logger.info(SEP + "\n")
                return
            if answer in ("Y", "YES"):
                logger.info("[main] User confirmed — proceeding with BUY.")
                break
            elif answer in ("N", "NO"):
                logger.info("[main] User declined duplicate BUY — skipping.")
                logger.info(SEP + "\n")
                return
            else:
                print("Please answer Y or N.")
    else:
        logger.info(f"[broker] No duplicate activity detected for {active_symbol} — proceeding.")

    logger.info("[ 7 / 7 ]  Executing BUY...")
    qty = calculate_position_size(cash, price, df)
    if qty <= 0:
        logger.warning("           qty=0 — insufficient capital or risk budget exceeded")
        logger.info(SEP + "\n")
        return

    stress = monte_carlo_stress_test(df, price, qty)
    if not stress["passed"]:
        logger.info("           Trade blocked by Monte Carlo stress test (live gate)")
        logger.info(SEP + "\n")
        return

    stop_price = get_stop_loss_price(price) if USE_STOP_LOSS else None
    target_price = price * (1.0 + TAKE_PROFIT_PCT) if USE_TAKE_PROFIT else None
    try:
        entry_authorization = issue_paper_order_authorization(
            _runtime_config,
            strategy_id,
            active_symbol,
            df,
            action="entry",
            risk_controls_passed=not risk_halt and stress["passed"],
        )
    except PermissionError as exc:
        logger.warning("[execution] Entry authorization denied: %s", exc)
        logger.info(SEP + "\n")
        return
    order = buy(
        active_symbol,
        qty,
        stop_loss_price=stop_price,
        take_profit_price=target_price,
        authorization=entry_authorization,
    )
    if order is not None:
        state = get_order_status(order["order_id"])
        logger.info(
            "           BUY order status: %s (%s filled at %s)",
            state["status"], state["filled_qty"], state["filled_avg_price"],
        )
        if USE_STOP_LOSS or USE_TAKE_PROFIT:
            if not state.get("protective_orders_verified", False):
                logger.error(
                    "           Protective order legs are not confirmed; reconcile manually before any retry"
                )
    logger.info(SEP + "\n")


if __name__ == "__main__":
    run()

