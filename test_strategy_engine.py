#!/usr/bin/env python3
"""
test_strategy_engine.py - Verify strategy engine functionality
"""
import pandas as pd
import numpy as np
import sys
import os
import traceback

# Add the quant-trading-bot subdirectory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "quant-trading-bot"))

def create_test_df(n_rows=100):
    """Create deterministic chronological OHLCV data."""
    dates = pd.bdate_range(end="2024-01-01", periods=n_rows)
    x = np.arange(n_rows, dtype=float)
    close = 100.0 + 0.08 * x + 4.0 * np.sin(x / 7.0)
    open_price = close + 0.2 * np.cos(x / 3.0)
    return pd.DataFrame({
        "open": open_price,
        "high": np.maximum(open_price, close) + 1.0,
        "low": np.minimum(open_price, close) - 1.0,
        "close": close,
        "volume": 1_000_000.0 + (x % 13) * 12_000.0,
    }, index=dates)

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