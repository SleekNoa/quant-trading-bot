"""
Walk-Forward Validation
========================
Rolling out-of-sample validation that enforces strict information-set
discipline across every fold.

The core principle is simple but critical:
    * Train window -> strategy is applied (parameters never change between folds)
    * Test window  -> strategy is re-applied on completely unseen data
    * No information from the test window is ever used to tune the train window

This prevents the lookahead bias that inflates most published backtests.

Reference
---------
    Deep et al. (2025). Walk-Forward Validation Framework for Financial
    Trading Systems. arXiv:2512.12924.

    "Rolling window validation across 34 independent test periods prevents
     lookahead bias that pervades most backtesting research.  Modest,
     non-significant returns after strict walk-forward testing represent
     honest performance reporting, contrasting sharply with typical
     published claims that likely reflect data mining and lookahead bias."

Default parameters (from the paper)
------------------------------------
    train_bars = 252   (one trading year)
    test_bars  = 63    (one quarter)
    step_bars  = 63    (step forward one quarter per fold)

Usage
-----
    from backtesting.walk_forward import walk_forward_test, print_walk_forward_report
    results, summary = walk_forward_test(df, strategy_func)
    print_walk_forward_report(results, summary)
"""

from __future__ import annotations

import inspect
import numpy as np
import pandas as pd
from typing import Callable, Optional

SEP  = "=" * 70
SEP2 = "-" * 70


def _writable_int_array(values) -> np.ndarray:
    """Make an owned, writable integer signal array from pandas-backed data."""
    result = np.array(values, dtype=int, copy=True)
    if not result.flags.writeable:
        raise RuntimeError("Walk-forward execution signals must be writable")
    return result


# ── Core rolling walk-forward engine ──────────────────────────────────────────

def walk_forward_test(
    df:           pd.DataFrame,
    strategy_func: Callable[[pd.DataFrame], pd.DataFrame],
    train_bars:   int           = 252,
    test_bars:    int           = 63,
    step_bars:    Optional[int] = None,
) -> tuple[list[dict], dict]:
    """
    Rolling walk-forward validation.

    Parameters
    ----------
    df            : Full OHLCV + indicator DataFrame in chronological order.
                    Must have at least train_bars + test_bars rows.
    strategy_func : callable(df_slice) → df_slice_with_signals
                    The strategy you want to validate (same function used
                    in main.py).  It must add a 'crossover' column.
    train_bars    : Training window in bars  (default 252 = 1 trading year)
    test_bars     : Out-of-sample test window (default 63 = 1 quarter)
    step_bars     : How far to roll forward per fold (default = test_bars)

    Returns
    -------
    results : list[dict]  — per-fold metrics
    summary : dict        — aggregate statistics across all valid folds

    Notes
    -----
    The strategy function receives the chronological train + test history
    through the end of the test fold. It must produce one causal signal per
    input row. Only signals and prices in the test interval are evaluated.
    """
    # Validate fold sizes before resolving the simulator so invalid inputs fail
    # immediately rather than entering a non-advancing fold loop.
    if not isinstance(train_bars, (int, np.integer)) or isinstance(train_bars, bool) or train_bars <= 0:
        raise ValueError("train_bars must be a positive integer")
    if not isinstance(test_bars, (int, np.integer)) or isinstance(test_bars, bool) or test_bars <= 0:
        raise ValueError("test_bars must be a positive integer")
    if step_bars is None:
        step_bars = test_bars
    if not isinstance(step_bars, (int, np.integer)) or isinstance(step_bars, bool) or step_bars <= 0:
        raise ValueError("step_bars must be a positive integer")
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame")
    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError("df index must be a DatetimeIndex")
    if not df.index.is_monotonic_increasing or not df.index.is_unique:
        raise ValueError("df index must be strictly chronological and unique")

    # Try the newer backtest_engine first; fall back to the original backtest().
    _backtest = _resolve_backtest()

    required = train_bars + test_bars
    if len(df) < required:
        empty_summary = {
            "folds":       0,
            "valid_folds": 0,
            "error": (
                f"DataFrame too short for walk-forward: "
                f"need ≥ {required} bars, got {len(df)}.  "
                f"Reduce train_bars / test_bars or use a longer history."
            ),
        }
        return [], empty_summary

    results: list[dict] = []
    start   = 0
    fold_n  = 0

    # ── Rolling folds ─────────────────────────────────────────────────────────
    while start + train_bars + test_bars <= len(df):
        fold_n += 1

        train_end = start + train_bars
        test_end = train_end + test_bars
        history_through_test = df.iloc[start:test_end].copy()

        fold_meta = {
            "fold":        fold_n,
            "train_start": df.index[start],
            "train_end":   df.index[start + train_bars - 1],
            "test_start":  df.index[start + train_bars],
            "test_end":    df.index[start + train_bars + test_bars - 1],
            "train_bars":  train_bars,
            "test_bars":   test_bars,
        }

        # Compute signals on the full causal history so test indicators can
        # warm up on training bars. Built-in strategy generators calculate
        # each row from current and prior data only.
        try:
            generated = strategy_func(history_through_test)
            if not isinstance(generated, pd.DataFrame):
                raise TypeError("strategy_func must return a DataFrame")
            if "crossover" not in generated.columns:
                raise ValueError("strategy_func result must include 'crossover'")
            if not generated.index.equals(history_through_test.index):
                raise ValueError("strategy_func must preserve input index and row order")
            test_signals = generated.iloc[train_bars:train_bars + test_bars].copy()
            # Each test fold starts with no carried position. A signal known at
            # the final training close may enter at the first test bar's open;
            # subsequent signals execute at the next test bar's open.
            execution_signals = _writable_int_array(
                generated["crossover"].shift(1).iloc[
                    train_bars:train_bars + test_bars
                ].fillna(0)
            )
            test_signals["execution_signal"] = execution_signals
        except Exception as exc:
            fold_meta["error"] = f"strategy_func failed: {exc}"
            results.append(fold_meta)
            start += step_bars
            continue

        # ── Backtest strictly on the test window ──────────────────────────────
        try:
            sizing_history = df.iloc[start:train_end].copy()
            parameters = inspect.signature(_backtest).parameters.values()
            accepts_sizing_history = any(
                parameter.name == "sizing_history"
                or parameter.kind == inspect.Parameter.VAR_KEYWORD
                for parameter in parameters
            )
            if accepts_sizing_history:
                fold_result = _backtest(test_signals, sizing_history=sizing_history)
            else:
                fold_result = _backtest(test_signals)
        except Exception as exc:
            fold_meta["error"] = f"backtest failed: {exc}"
            results.append(fold_meta)
            start += step_bars
            continue

        # Merge fold meta into result dict
        fold_result.update(fold_meta)
        results.append(fold_result)

        start += step_bars

    summary = summarize_walk_forward(results)
    return results, summary


# ── Summary statistics ─────────────────────────────────────────────────────────

def summarize_walk_forward(results: list[dict]) -> dict:
    """Aggregate per-fold results into a single summary dict."""
    valid = [r for r in results if "error" not in r]
    # Exclude 0-trade folds from return/Sharpe/win-rate aggregation
    # They represent periods with no signal, not strategy failures
    traded = [r for r in valid if r.get("n_trades", 0) > 0]
    zero_trade = [r for r in valid if r.get("n_trades", 0) == 0]

    if not valid:
        return {
            "folds":       len(results),
            "valid_folds": 0,
            "error":       "All walk-forward folds failed — check strategy_func and data quality",
        }

    # Use traded folds for performance metrics, all valid folds for fold counts
    agg = traded if traded else valid

    returns    = [r.get("return_pct",   0.0) for r in agg]
    sharpes    = [r.get("sharpe",       0.0) for r in agg]
    drawdowns  = [r.get("max_drawdown", 0.0) for r in agg]
    win_rates  = [r.get("win_rate",     0.0) for r in agg]
    trade_cnts = [r.get("n_trades",       0) for r in valid]  # all folds for total count

    profitable    = sum(1 for r in returns if r > 0)
    profitable_traded = sum(1 for r in traded if r.get("return_pct", 0) > 0)
    fold_win_rate = profitable_traded / len(traded) * 100 if traded else 0.0

    return {
        "folds":              len(results),
        "valid_folds":        len(valid),
        "traded_folds":       len(traded),
        "zero_trade_folds":   len(zero_trade),
        "profitable_folds":   profitable_traded,
        "fold_win_rate_pct":  round(fold_win_rate, 1),

        "mean_return_pct":    round(float(np.mean(returns)),   2) if returns else 0.0,
        "median_return_pct":  round(float(np.median(returns)), 2) if returns else 0.0,
        "std_return_pct":     round(float(np.std(returns)),    2) if returns else 0.0,
        "best_fold_pct":      round(float(np.max(returns)),    2) if returns else 0.0,
        "worst_fold_pct":     round(float(np.min(returns)),    2) if returns else 0.0,

        "mean_sharpe":        round(float(np.mean(sharpes)),   2) if sharpes else 0.0,
        "median_sharpe":      round(float(np.median(sharpes)), 2) if sharpes else 0.0,

        "mean_drawdown_pct":  round(float(np.mean(drawdowns)), 2) if drawdowns else 0.0,
        "worst_drawdown_pct": round(float(np.min(drawdowns)),  2) if drawdowns else 0.0,

        "mean_win_rate_pct":     round(float(np.mean(win_rates)), 1) if win_rates else 0.0,
        "total_trades":          int(sum(trade_cnts)),
        "mean_trades_per_fold":  round(float(np.mean(trade_cnts)), 1) if trade_cnts else 0.0,
    }


# ── Formatted console report ───────────────────────────────────────────────────

def print_walk_forward_report(results: list[dict], summary: dict) -> None:
    """
    Print a formatted walk-forward report via the project logger.
    Called from main.py after walk_forward_test() completes.
    
    IMPORTANT: Performance metrics (Mean/Median Return, Sharpe, etc.) are
    calculated ONLY over traded folds (folds with n_trades > 0), while the
    fold counts show the full picture including zero-trade periods.
    """
    from utils.logger import logger

    logger.info(SEP)
    logger.info("  WALK-FORWARD VALIDATION  (out-of-sample only)")
    logger.info("  Ref: Deep et al. (2025) arXiv:2512.12924")
    logger.info(SEP)

    # ── Internal helpers ───────────────────────────────────────────────────────────

    def _fmt_val(val, fmt, suffix="", zero_trades=False):
        """Format a metric value, showing N/A when there were no trades."""
        if zero_trades or val is None:
            return "   N/A"
        return f"{val:{fmt}}{suffix}"

    # ── Error guard ───────────────────────────────────────────────────────────
    if "error" in summary and summary.get("valid_folds", 0) == 0:
        logger.warning(f"  Walk-forward skipped: {summary['error']}")
        logger.info(SEP)
        return

    # ── Per-fold table ────────────────────────────────────────────────────────
    header = (
        f"  {'Fold':<5}  {'OOS Start':<12}  {'Return':>8}  "
        f"{'Sharpe':>7}  {'MaxDD':>7}  {'WinRate':>8}  {'Trades':>7}"
    )
    logger.info(header)
    logger.info(SEP2)

    for r in results:
        if "error" in r:
            logger.warning(
                f"  Fold {r.get('fold', '?'):>2}  -- error: {r['error']}"
            )
            continue

        no_trades = r.get("n_trades", 0) == 0
        test_dt = _fmt_date(r.get("test_start"))
        ret_s = _fmt_val(r.get("return_pct"), "+.1f", "%", no_trades)
        sharpe_s = _fmt_val(r.get("sharpe"), ".2f", "", no_trades)
        dd_s = _fmt_val(r.get("max_drawdown"), ".1f", "%", no_trades)
        wr_s = _fmt_val(r.get("win_rate"), ".1f", "%", no_trades)
        tr_s = str(r.get("n_trades", 0))

        logger.info(
            f"  {r['fold']:<5}  {test_dt:<12}  {ret_s:>8}  "
            f"{sharpe_s:>7}  {dd_s:>7}  {wr_s:>8}  {tr_s:>7}"
        )

    logger.info(SEP2)

    # ── Walk-Forward Summary ───────────────────────────────────────────────────
    s = summary

    logger.info("  Walk-Forward Summary")
    logger.info(SEP2)
    logger.info(
        f"  {'Total folds':<32} {s['folds']}"
    )
    logger.info(
        f"  {'Valid folds':<32} {s['valid_folds']}"
    )
    logger.info(
        f"  {'Traded folds':<32} {s.get('traded_folds', s['valid_folds'])}"
    )
    logger.info(
        f"  {'Zero-trade folds':<32} {s.get('zero_trade_folds', 0)}"
    )
    logger.info(
        f"  {'Profitable folds (of traded)':<32} "
        f"{s['profitable_folds']}  ({s['fold_win_rate_pct']:.1f}%)"
    )
    logger.info(SEP2)
    
    # Performance metrics calculated only on traded folds
    logger.info(f"  {'Mean OOS Return (traded folds)':<32} {s['mean_return_pct']:>+.2f}%")
    logger.info(f"  {'Median OOS Return (traded folds)':<32} {s['median_return_pct']:>+.2f}%")
    logger.info(f"  {'Return Std Dev (traded folds)':<32} {s['std_return_pct']:.2f}%")
    logger.info(
        f"  {'Best / Worst fold (traded)':<32} "
        f"{s['best_fold_pct']:>+.1f}%  /  {s['worst_fold_pct']:>+.1f}%"
    )
    logger.info(SEP2)
    logger.info(f"  {'Mean OOS Sharpe (traded folds)':<32} {s['mean_sharpe']:.2f}")
    logger.info(f"  {'Worst Drawdown (any fold)':<32} {s['worst_drawdown_pct']:.2f}%")
    logger.info(f"  {'Mean Win Rate (traded folds)':<32} {s['mean_win_rate_pct']:.1f}%")
    logger.info(f"  {'Total OOS Trades':<32} {s['total_trades']}")
    logger.info(SEP2)

    # ── Overall grade ─────────────────────────────────────────────────────────
    grade = _wf_grade(s)
    logger.info("  Walk-Forward Grade:  " + grade)
    logger.info(
        "  (note: modest OOS returns are honest - "
        "overfitted systems show high in-sample, near-zero OOS)"
    )
    logger.info(SEP)


# ── Internal helpers ───────────────────────────────────────────────────────────

def _resolve_backtest():
    """Import the best available backtest function."""
    try:
        from backtesting.backtester import backtest_engine as _bt
        return _bt
    except ImportError:
        pass
    try:
        from backtesting.backtester import backtest as _bt
        return _bt
    except ImportError:
        raise ImportError(
            "backtesting.backtester must expose either backtest() or backtest_engine()"
        )


def _fmt_date(dt) -> str:
    if dt is None:
        return "N/A"
    try:
        return dt.strftime("%Y-%m-%d")
    except AttributeError:
        return str(dt)


def _wf_grade(s: dict) -> str:
    fold_wr = s.get("fold_win_rate_pct", 0)
    mean_sh = s.get("mean_sharpe", 0)
    traded_folds = s.get("traded_folds", s.get("valid_folds", 0))
    total_folds = s.get("folds", 1)
    
    # Penalize if too many folds have zero trades (indicates overly conservative strategy)
    trade_coverage = traded_folds / total_folds if total_folds > 0 else 0

    if fold_wr >= 60 and mean_sh > 0.5 and trade_coverage >= 0.5:
        return "PASS  [robust - strategy holds up out-of-sample]"
    elif fold_wr >= 40 and trade_coverage >= 0.3:
        return "MARGINAL  [inconsistent - tune parameters or add filters]"
    else:
        return "FAIL  [not robust - likely overfitted to historical data]"
