"""Command-line entry point for a multi-symbol walk-forward research run."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from config.settings import TICKERS, MULTI_TICKER_DELAY_SEC, MULTI_TICKER_MIN_BARS
from data.multi_ticker import fetch_all_tickers
from research.lab import run_universe_research


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=20, help="maximum symbols to fetch (default: 20)")
    parser.add_argument("--symbols", help="comma-separated symbol list; defaults to configured ticker universe")
    parser.add_argument("--strategies", help="comma-separated strategy names; default: all built-in strategies")
    parser.add_argument("--train-bars", type=int, default=252)
    parser.add_argument("--test-bars", type=int, default=63)
    parser.add_argument("--step-bars", type=int)
    parser.add_argument("--output-dir", default="research/runs")
    args = parser.parse_args()

    symbols = (
        [value.strip().upper() for value in args.symbols.split(",") if value.strip()]
        if args.symbols else list(TICKERS[:args.limit])
    )
    if not symbols:
        parser.error("No symbols selected")

    strategy_names = (
        [value.strip().lower() for value in args.strategies.split(",") if value.strip()]
        if args.strategies else None
    )
    print(f"Fetching {len(symbols)} symbols for research; broker execution is not part of this command.")
    frames = fetch_all_tickers(
        symbols,
        delay_sec=MULTI_TICKER_DELAY_SEC,
        min_bars=max(MULTI_TICKER_MIN_BARS, args.train_bars + args.test_bars),
    )
    result = run_universe_research(
        frames,
        strategy_names=strategy_names,
        train_bars=args.train_bars,
        test_bars=args.test_bars,
        step_bars=args.step_bars,
        output_dir=args.output_dir,
    )
    print(f"Experiment {result['experiment_id']} ({result['status']})")
    print(f"Symbols evaluated: {len(frames)}; skipped: {len(result['skipped_symbols'])}")
    for row in result["aggregate"]:
        sharpe = row["median_symbol_sharpe"]
        print(f"{row['strategy']:<20} median Sharpe: {sharpe if sharpe is not None else 'n/a'}; symbols: {row['symbols_tested']}")
    print(f"Saved report: {result['artifact_path']}")
    return 0 if result["symbol_results"] else 1


if __name__ == "__main__":
    sys.exit(main())
