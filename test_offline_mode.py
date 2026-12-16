#!/usr/bin/env python3
"""
test_offline_mode.py - Test bot with simulated data (offline mode)
"""
import sys
import os

# Add the quant-trading-bot subdirectory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "quant-trading-bot"))

def test_offline_pipeline():
    """Test the bot pipeline with simulated data."""
    # Temporarily enable simulated data
    import config.settings as settings
    original_values = {
        "USE_SIMULATED_DATA": settings.USE_SIMULATED_DATA,
        "USE_MULTI_TICKER": settings.USE_MULTI_TICKER,
        "ALPACA_API_KEY": settings.ALPACA_API_KEY,
        "USE_MOO3_PLUGIN": settings.USE_MOO3_PLUGIN,
    }
    settings.USE_SIMULATED_DATA = True
    settings.USE_MULTI_TICKER = False
    settings.ALPACA_API_KEY = ""
    # This pipeline smoke test does not load generated pickle model artifacts.
    settings.USE_MOO3_PLUGIN = False
    
    try:
        from data.market_data import get_historical_data
        from strategies.strategy_engine import evaluate_strategies, detect_market_regime
        from backtesting.backtester import backtest_engine
        
        print("=" * 70)
        print("  OFFLINE MODE TEST (Simulated Data)")
        print("=" * 70)
        
        # Test data fetch
        print("\n[1] Testing data fetch...")
        df = get_historical_data()
        print(f"    Loaded {len(df)} bars of simulated data")
        print(f"    Date range: {df.index[0].date()} -> {df.index[-1].date()}")
        
        # Test strategy engine
        print("\n[2] Testing strategy engine...")
        regime = detect_market_regime(df, settings.ADX_THRESHOLD)
        decision, report = evaluate_strategies(df, regime=regime)
        print(f"    Decision: {decision}")
        print(f"    Score: {report['weighted_score']:+.2f}")
        print(f"    Regime: {regime}")
        
        # Test backtest
        print("\n[3] Testing backtest engine...")
        result = backtest_engine(df, symbol="SIM", log_trades=False, log_info=False)
        print(f"    Final Value: ${result['final_value']:,.2f}")
        print(f"    Return: {result['return_pct']:.2f}%")
        print(f"    Sharpe: {result['sharpe']:.2f}")
        print(f"    Max Drawdown: {result['max_drawdown']:.2f}%")
        print(f"    Trades: {result['n_trades']}")
        
        print("\n" + "=" * 70)
        print("  OFFLINE MODE TEST COMPLETE - ALL PASSED")
        print("=" * 70)
        return True
        
    except Exception as e:
        print(f"\n[FAIL] Offline test failed: {e}")
        import traceback
        traceback.print_exc()
        return False
    finally:
        # Restore every process-global setting changed by this smoke test.
        for name, value in original_values.items():
            setattr(settings, name, value)

if __name__ == "__main__":
    success = test_offline_pipeline()
    sys.exit(0 if success else 1)