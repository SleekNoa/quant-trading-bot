"""Shared indicator and feature construction for the application and UI."""

from __future__ import annotations

import pandas as pd


def prepare_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with the registered strategies' causal features added."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Market data must be a pandas DataFrame")
    if df.empty:
        raise ValueError("Market data is empty")
    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError("Market data must use a DatetimeIndex")
    if not df.index.is_monotonic_increasing or not df.index.is_unique:
        raise ValueError("Market data index must be chronological and unique")
    required = {"open", "high", "low", "close", "volume"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Market data is missing OHLCV columns: {missing}")

    # Importing plugins registers the built-in strategy set once; each
    # generator computes features from the current and preceding rows.
    import strategies.plugins  # noqa: F401
    from strategies.adx_filter import add_adx
    from strategies.bollinger_strategy import generate_signals as bollinger
    from strategies.directional_change_strategy import generate_signals as directional_change
    from strategies.macd_strategy import generate_signals as macd
    from strategies.moving_average_strategy import generate_signals as moving_average
    from strategies.obv_filter import add_obv
    from strategies.rsi_strategy import generate_signals as rsi
    from strategies.stochastic_strategy import generate_signals as stochastic

    result = df.copy()
    for generator in (macd, rsi, bollinger, stochastic, moving_average, directional_change):
        result = generator(result)
    result = add_adx(result)
    result = add_obv(result)
    result.attrs.update(df.attrs)
    return result
