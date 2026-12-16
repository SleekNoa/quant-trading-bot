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
    """Create a test DataFrame with OHLCV data and indicators."""
    dates = pd.date_range(end="2024-01-01", periods=n_rows, freq="D")
    data = {
        "open": np.random.uniform(100, 150, n_rows),
        "high": np.random.uniform(150, 200, n_rows),
        "low": np.random.uniform(80, 120, n_rows),
        "close": np.random.uniform(100, 150, n_rows),
        "volume": np.random.uniform(1000000, 5000000, n_rows),
    }
    df = pd.DataFrame(data, index=dates)
    df["high"] = df[["open", "close", "high"]].max(axis=1)
    df["low"] = df[["open", "close", "low"]].min(axis=1)
    return df

def test_backtest():
    """Test backtest engine."""
    from backtesting.backtester import backtest_engine
    
    df = create_test_df(500)
    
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

def test_walk_forward():
    """Test walk-forward validation."""
    from backtesting.walk_forward import walk_forward_test, summarize_walk_forward
    
    df = create_test_df(500)
    
    # Simple strategy function for testing
    def test_strategy(df_slice):
        df_result = df_slice.copy()
        df_result['crossover'] = 1 if df_slice['close'].iloc[-1] > df_slice['close'].iloc[0] else 0
        return df_result
    
    try:
        results, summary = walk_forward_test(df, test_strategy, train_bars=100, test_bars=30)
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