#!/usr/bin/env python3
"""
test_imports.py - Verify all module imports work correctly
"""
import sys
import os
import traceback

# Add the quant-trading-bot subdirectory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "quant-trading-bot"))

def test_imports():
    """Test that all core modules can be imported."""
    modules = [
        "config.settings",
        "config.runtime",
        "features.indicators",
        "application.market_analysis",
        "application.execution_policy",
        "data.market_data",
        "data.multi_ticker",
        "strategies.strategy_engine",
        "strategies.macd_strategy",
        "strategies.rsi_strategy",
        "strategies.bollinger_strategy",
        "strategies.stochastic_strategy",
        "strategies.moving_average_strategy",
        "strategies.plugins",
        "strategies.probability_estimator",
        "backtesting.backtester",
        "backtesting.walk_forward",
        "backtesting.monte_carlo",
        "risk.risk_manager",
        "execution.broker",
        "execution.exit_monitor",
        "portfolio.signal_ranker",
        "utils.logger",
        "utils.load_tickers",
    ]
    
    errors = []
    for module in modules:
        try:
            __import__(module)
            print(f"[OK] {module}")
        except Exception as e:
            errors.append((module, str(e)))
            print(f"[FAIL] {module}: {e}")
    
    if errors:
        print(f"\n{len(errors)} import(s) failed")
        return False
    print(f"\nAll {len(modules)} imports successful!")
    return True

if __name__ == "__main__":
    success = test_imports()
    sys.exit(0 if success else 1)
