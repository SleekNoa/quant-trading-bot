#!/usr/bin/env python3
"""
test_strategy_engine.py - Verify strategy engine functionality
"""
import pandas as pd
import numpy as np
import sys
import os

# Add the quant-trading-bot subdirectory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "quant-trading-bot"))

def create_test_df(n_rows=100):
    """Create a test DataFrame with OHLCV data."""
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

def test_strategy_engine():
    """Test strategy engine evaluation."""
    from strategies.strategy_engine import evaluate_strategies, list_strategies
    from strategies.plugins import register_strategy
    
    # Create test data
    df = create_test_df(200)
    
    # Test with simulated data
    try:
        decision, report = evaluate_strategies(df, regime="trending")
        print(f"[OK] Strategy engine evaluation")
        print(f"     Decision: {decision}")
        print(f"     Score: {report['weighted_score']}")
        print(f"     Strategies: {list_strategies()}")
        
        # Verify report structure
        assert "decision" in report
        assert "weighted_score" in report
        assert "strategies" in report
        assert "thresholds" in report
        print(f"[OK] Report structure valid")
        
        return True
    except Exception as e:
        print(f"[FAIL] Strategy engine: {e}")
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_strategy_engine()
    sys.exit(0 if success else 1)