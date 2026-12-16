#!/usr/bin/env python3
"""
test_backtest.py - Verify backtesting functionality
"""
import pandas as pd
import numpy as np
import sys
import os

# Add the quant-trading-bot subdirectory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "quant-trading-bot"))

def create_test_df(n_rows=500):
    """Create deterministic, chronological OHLCV data for research tests."""
    dates = pd.bdate_range(end="2024-01-01", periods=n_rows)
    x = np.arange(n_rows, dtype=float)
    close = 100.0 + 0.04 * x + 7.0 * np.sin(x / 9.0)
    open_price = close + 0.3 * np.cos(x / 4.0)
    data = {
        "open": open_price,
        "high": np.maximum(open_price, close) + 1.0,
        "low": np.minimum(open_price, close) - 1.0,
        "close": close,
        "volume": 1_000_000.0 + (x % 17) * 10_000.0,
    }
    return pd.DataFrame(data, index=dates)

def test_backtest():
    """Test backtest engine."""
    from backtesting.backtester import backtest_engine
    
    df = create_test_df(500)
    import config.settings as settings
    original_moo3 = settings.USE_MOO3_PLUGIN
    settings.USE_MOO3_PLUGIN = False

    try:
        result = backtest_engine(df, symbol="TEST", log_trades=False, log_info=False)
        print(f"[OK] Backtest engine ran")
        print(f"     Final Value: ${result['final_value']:,.2f}")
        print(f"     Return: {result['return_pct']:.2f}%")
        print(f"     Sharpe: {result['sharpe']:.2f}")
        print(f"     Trades: {result['n_trades']}")
        
        # Verify result structure
        assert "return_pct" in result
        assert "sharpe" in result
        assert "max_drawdown" in result
        assert "n_trades" in result
        print(f"[OK] Backtest result structure valid")
        
        return True
    except Exception as e:
        print(f"[FAIL] Backtest: {e}")
        import traceback
        traceback.print_exc()
        return False
    finally:
        settings.USE_MOO3_PLUGIN = original_moo3

def test_walk_forward():
    """Test walk-forward validation."""
    from backtesting.walk_forward import walk_forward_test, summarize_walk_forward
    
    df = create_test_df(500)
    
    # Causal event signal: a close crossing above its trailing mean.
    def test_strategy(df_slice):
        df_result = df_slice.copy()
        above = df_result['close'] > df_result['close'].rolling(8, min_periods=8).mean()
        df_result['crossover'] = (above & ~above.shift(1, fill_value=False)).astype(int)
        return df_result
    
    try:
        results, summary = walk_forward_test(df, test_strategy, train_bars=100, test_bars=30)
        assert summary['folds'] > 0
        assert all('error' not in fold for fold in results)
        print(f"[OK] Walk-forward test ran")
        print(f"     Folds: {summary['folds']}")
        print(f"     Traded folds: {summary.get('traded_folds', 'N/A')}")
        print(f"     Mean return: {summary['mean_return_pct']}%")
        return True
    except Exception as e:
        print(f"[FAIL] Walk-forward: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success1 = test_backtest()
    success2 = test_walk_forward()
    sys.exit(0 if success1 and success2 else 1)