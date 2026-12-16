"""Shared market-analysis service used by CLI and Streamlit presentation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

from features.indicators import prepare_indicators


@dataclass(frozen=True)
class MarketAnalysis:
    symbol: str
    frame: pd.DataFrame
    decision: str
    regime: str
    report: dict[str, Any]
    probabilities: dict[str, Any]
    historical_var: float
    cvar: float

    @property
    def latest_price(self) -> float:
        return float(self.frame.iloc[-1]["close"])


def analyze_feature_frame(
    frame: pd.DataFrame,
    symbol: str,
    *,
    regime_threshold: float = 28,
    reset_probability_model: bool = False,
    log_probability_selection: bool = False,
) -> MarketAnalysis:
    """Evaluate the shared strategy ensemble, forecast, and risk summaries."""
    if frame is None or frame.empty:
        raise ValueError("Cannot analyze empty market data")

    from strategies.strategy_engine import detect_market_regime, evaluate_strategies
    from strategies.probability_estimator import (
        estimate_crossover_probability,
        reset_probability_model as reset_model,
    )
    from risk.risk_manager import compute_cvar, compute_historical_var

    if reset_probability_model:
        reset_model()
    regime = detect_market_regime(frame, regime_threshold)
    decision, report = evaluate_strategies(frame, regime=regime)
    probabilities = estimate_crossover_probability(
        frame,
        log_selection=log_probability_selection,
    )
    return MarketAnalysis(
        symbol=str(symbol).strip().upper(),
        frame=frame,
        decision=decision,
        regime=regime,
        report=report,
        probabilities=probabilities,
        historical_var=float(compute_historical_var(frame)),
        cvar=float(compute_cvar(frame)),
    )


def analyze_market_frame(
    frame: pd.DataFrame,
    symbol: str,
    *,
    regime_threshold: float = 28,
    reset_probability_model: bool = True,
) -> MarketAnalysis:
    """Build features then analyze supplied provider data; no broker access."""
    prepared = prepare_indicators(frame)
    return analyze_feature_frame(
        prepared,
        symbol,
        regime_threshold=regime_threshold,
        reset_probability_model=reset_probability_model,
    )
