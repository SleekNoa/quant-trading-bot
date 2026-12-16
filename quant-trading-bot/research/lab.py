"""Reproducible walk-forward research across strategies and symbols.

This module has no broker dependency. Results are research evidence only and
are never sent to execution automatically.
"""

from __future__ import annotations

import json
import hashlib
import inspect
import statistics
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Mapping
from uuid import uuid4

import pandas as pd

from backtesting.walk_forward import walk_forward_test
from strategies import STRATEGY_FACTORY
from config import settings


def _serializable_fold(fold: dict) -> dict:
    """Keep compact, JSON-safe metrics while excluding individual trade data."""
    fields = (
        "fold", "train_start", "train_end", "test_start", "test_end",
        "train_bars", "test_bars", "return_pct", "buy_hold", "alpha",
        "sharpe", "max_drawdown", "win_rate", "n_trades", "error",
    )
    result = {}
    for key in fields:
        value = fold.get(key)
        if isinstance(value, (pd.Timestamp, datetime)):
            value = value.isoformat()
        elif hasattr(value, "item"):
            value = value.item()
        if value is not None:
            result[key] = value
    return result


def _median(rows: list[dict], key: str) -> float | None:
    values = [float(row[key]) for row in rows if row.get(key) is not None]
    return round(statistics.median(values), 4) if values else None


def run_universe_research(
    data_by_symbol: Mapping[str, pd.DataFrame],
    strategy_names: list[str] | None = None,
    *,
    train_bars: int = 252,
    test_bars: int = 63,
    step_bars: int | None = None,
    allow_simulated: bool = False,
    output_dir: str | Path = "research/runs",
) -> dict:
    """Evaluate candidate strategies across a supplied US equity/ETF universe.

    Each strategy is run on each symbol independently with rolling
    walk-forward folds. The aggregate ranks cross-symbol stability; it does
    not approve a candidate for paper or live execution.

    Frames must contain OHLCV columns and a chronological DatetimeIndex.
    Synthetic frames are excluded unless ``allow_simulated`` is explicit.
    """
    if train_bars <= 0 or test_bars <= 0:
        raise ValueError("train_bars and test_bars must be positive")
    if step_bars is not None and step_bars <= 0:
        raise ValueError("step_bars must be positive when provided")

    names = (
        [str(name).strip().lower() for name in strategy_names]
        if strategy_names is not None else sorted(STRATEGY_FACTORY)
    )
    unknown = sorted(set(names) - set(STRATEGY_FACTORY))
    if unknown:
        raise ValueError(f"Unknown strategy name(s): {', '.join(unknown)}")
    if not names:
        raise ValueError("At least one strategy is required")

    experiment_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8]
    strategy_fingerprints = {
        name: hashlib.sha256(inspect.getsource(STRATEGY_FACTORY[name]).encode("utf-8")).hexdigest()
        for name in names
    }
    run_configuration = {
        key: getattr(settings, key)
        for key in (
            "INITIAL_CAPITAL", "MAX_POSITION_PCT", "MAX_RISK_PER_TRADE_PCT",
            "BACKTEST_SLIPPAGE_BPS", "BACKTEST_COMMISSION_BPS",
            "SHORT_WINDOW", "LONG_WINDOW", "RSI_PERIOD", "RSI_OVERSOLD",
            "RSI_OVERBOUGHT", "MACD_FAST", "MACD_SLOW", "MACD_SIGNAL",
            "BB_PERIOD", "BB_STD", "STOCH_K", "STOCH_D",
        )
    }
    symbol_rows: list[dict] = []
    skipped: list[dict] = []

    for raw_symbol, raw_frame in sorted(data_by_symbol.items()):
        symbol = str(raw_symbol).strip().upper()
        if raw_frame is None or raw_frame.empty:
            skipped.append({"symbol": symbol, "reason": "empty data"})
            continue
        if bool(raw_frame.attrs.get("simulated", False)) and not allow_simulated:
            skipped.append({"symbol": symbol, "reason": "simulated data excluded"})
            continue

        frame = raw_frame.copy().sort_index()
        required = {"open", "high", "low", "close", "volume"}
        missing = sorted(required - set(frame.columns))
        if missing:
            skipped.append({"symbol": symbol, "reason": f"missing columns: {missing}"})
            continue
        if not isinstance(frame.index, pd.DatetimeIndex):
            skipped.append({"symbol": symbol, "reason": "DatetimeIndex required"})
            continue
        frame = frame.replace([float("inf"), float("-inf")], pd.NA)
        frame = frame.dropna(subset=["open", "high", "low", "close"])
        if len(frame) < train_bars + test_bars:
            skipped.append({"symbol": symbol, "reason": "insufficient bars"})
            continue

        source = str(raw_frame.attrs.get("source", "provided historical data"))
        fingerprint = hashlib.sha256(
            pd.util.hash_pandas_object(frame[sorted(required)], index=True).values.tobytes()
        ).hexdigest()
        for strategy_name in names:
            generator: Callable[[pd.DataFrame], pd.DataFrame] = STRATEGY_FACTORY[strategy_name]
            try:
                folds, summary = walk_forward_test(
                    frame,
                    generator,
                    train_bars=train_bars,
                    test_bars=test_bars,
                    step_bars=step_bars,
                )
                valid_folds = [fold for fold in folds if not fold.get("error")]
                symbol_rows.append({
                    "symbol": symbol,
                    "strategy": strategy_name,
                    "strategy_sha256": strategy_fingerprints[strategy_name],
                    "source": source,
                    "data_sha256": fingerprint,
                    "data_start": frame.index[0].isoformat(),
                    "data_end": frame.index[-1].isoformat(),
                    "bars": int(len(frame)),
                    "fold_count": len(folds),
                    "valid_fold_count": len(valid_folds),
                    "summary": summary,
                    "folds": [_serializable_fold(fold) for fold in folds],
                })
            except Exception as exc:
                symbol_rows.append({
                    "symbol": symbol,
                    "strategy": strategy_name,
                    "strategy_sha256": strategy_fingerprints[strategy_name],
                    "source": source,
                    "data_sha256": fingerprint,
                    "data_start": frame.index[0].isoformat(),
                    "data_end": frame.index[-1].isoformat(),
                    "bars": int(len(frame)),
                    "fold_count": 0,
                    "valid_fold_count": 0,
                    "error": f"{type(exc).__name__}: {exc}",
                })

    aggregate = []
    for strategy_name in names:
        rows = [
            row for row in symbol_rows
            if row["strategy"] == strategy_name and row.get("valid_fold_count", 0) > 0
        ]
        fold_rows = [fold for row in rows for fold in row.get("folds", []) if not fold.get("error")]
        summaries = [row["summary"] for row in rows if row.get("summary")]
        profitable_symbols = sum(1 for row in summaries if row.get("mean_return_pct", 0) > 0)
        aggregate.append({
            "strategy": strategy_name,
            "symbols_tested": len(rows),
            "median_symbol_sharpe": _median(summaries, "median_sharpe"),
            "median_symbol_return_pct": _median(summaries, "mean_return_pct"),
            "median_symbol_worst_drawdown_pct": _median(summaries, "worst_drawdown_pct"),
            "median_symbol_fold_dispersion_pct": _median(summaries, "std_return_pct"),
            "profitable_symbol_fraction": round(profitable_symbols / len(summaries), 4) if summaries else None,
            "median_fold_return_pct": _median(fold_rows, "return_pct"),
            "median_fold_max_drawdown_pct": _median(fold_rows, "max_drawdown"),
            "valid_folds": len(fold_rows),
            "deployment_status": "research_only",
        })
    aggregate.sort(
        key=lambda row: (
            row["profitable_symbol_fraction"] is not None,
            row["profitable_symbol_fraction"] or float("-inf"),
            row["median_symbol_sharpe"] is not None,
            row["median_symbol_sharpe"] or float("-inf"),
        ),
        reverse=True,
    )

    result = {
        "experiment_id": experiment_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "universe": "US equities and ETFs supplied by caller",
        "status": "research_only",
        "parameters": {
            "strategies": names,
            "symbols_requested": sorted(str(symbol).strip().upper() for symbol in data_by_symbol),
            "train_bars": train_bars,
            "test_bars": test_bars,
            "step_bars": step_bars or test_bars,
            "allow_simulated": allow_simulated,
            "strategy_sha256": strategy_fingerprints,
            "trading_configuration": run_configuration,
        },
        "aggregate": aggregate,
        "symbol_results": symbol_rows,
        "skipped_symbols": skipped,
    }

    target_dir = Path(output_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    target_path = target_dir / f"{experiment_id}.json"
    target_path.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    result["artifact_path"] = str(target_path)
    return result
