"""Focused regression coverage for Phase 1 safety and timing corrections."""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent / "quant-trading-bot"))


def small_frame(rows: int = 8) -> pd.DataFrame:
    index = pd.bdate_range("2024-01-02", periods=rows)
    close = np.arange(rows, dtype=float) + 100.0
    return pd.DataFrame({
        "open": close + 0.5,
        "high": close + 1.0,
        "low": close - 1.0,
        "close": close,
        "volume": np.full(rows, 1_000_000.0),
    }, index=index)


class WalkForwardSafetyTests(unittest.TestCase):
    def test_invalid_sizes_rejected_before_fold_loop(self):
        from backtesting.walk_forward import walk_forward_test

        frame = small_frame()
        strategy = lambda data: data.assign(crossover=0)
        for kwargs in (
            {"train_bars": 0, "test_bars": 2},
            {"train_bars": 2, "test_bars": 0},
            {"train_bars": 2, "test_bars": 2, "step_bars": 0},
            {"train_bars": 2, "test_bars": 2, "step_bars": -1},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                walk_forward_test(frame, strategy, **kwargs)

    def test_training_close_signal_executes_at_first_test_open(self):
        from backtesting import walk_forward

        frame = small_frame(5)
        observed = {}

        def strategy(data):
            result = data.copy()
            result["crossover"] = [0, 0, 1, 0, 0]
            return result

        def fake_backtest(test_frame, sizing_history=None):
            observed["frame"] = test_frame.copy()
            observed["history"] = sizing_history.copy()
            return {
                "return_pct": 0.0,
                "buy_hold": 0.0,
                "alpha": 0.0,
                "sharpe": 0.0,
                "max_drawdown": 0.0,
                "win_rate": 0.0,
                "n_trades": 0,
            }

        with mock.patch.object(walk_forward, "_resolve_backtest", return_value=fake_backtest):
            folds, _ = walk_forward.walk_forward_test(
                frame, strategy, train_bars=3, test_bars=2, step_bars=2
            )

        self.assertEqual(len(folds), 1)
        self.assertEqual(observed["frame"]["execution_signal"].tolist(), [1, 0])
        self.assertEqual(len(observed["history"]), 3)

    def test_signal_array_is_an_owned_writable_copy(self):
        from backtesting.walk_forward import _writable_int_array

        source = np.array([1, -1, 0], dtype=int)
        source.flags.writeable = False
        result = _writable_int_array(source)
        self.assertTrue(result.flags.writeable)
        self.assertFalse(np.shares_memory(source, result))
        result[0] = 0
        self.assertEqual(source.tolist(), [1, -1, 0])

    def test_unsorted_and_duplicate_time_indexes_rejected(self):
        from backtesting.walk_forward import walk_forward_test

        frame = small_frame(6).iloc[::-1]
        with self.assertRaises(ValueError):
            walk_forward_test(frame, lambda data: data.assign(crossover=0), 2, 2)


class BacktestExecutionTimingTests(unittest.TestCase):
    def test_close_signal_fills_at_following_bar_open(self):
        import config.settings as settings
        from backtesting import backtester

        frame = small_frame(2)
        frame.loc[frame.index[0], "open"] = 100.0
        frame.loc[frame.index[0], "close"] = 101.0
        frame.loc[frame.index[1], "open"] = 110.0
        frame.loc[frame.index[1], "close"] = 112.0
        frame["crossover"] = [1, 0]
        frame["execution_signal"] = [0, 1]

        overrides = {
            "USE_TAKE_PROFIT": False,
            "USE_TRAILING_STOP": False,
            "USE_TIME_EXIT": False,
            "USE_STOP_LOSS": False,
            "BACKTEST_SLIPPAGE_BPS": 0.0,
            "BACKTEST_COMMISSION_BPS": 0.0,
        }
        with mock.patch.multiple(settings, **overrides), mock.patch.object(
            backtester, "calculate_position_size", return_value=1
        ):
            result = backtester._run_single_backtest(frame, log_trades=False)

        self.assertEqual(result["n_trades"], 1)
        buy_trade = next(trade for trade in result["trades"] if trade["type"] == "BUY")
        self.assertEqual(buy_trade["price"], 110.0)
        self.assertEqual(buy_trade["date"], frame.index[1])

    def test_close_based_exit_does_not_reenter_at_same_bar_open(self):
        import config.settings as settings
        from backtesting import backtester

        frame = small_frame(3)
        frame.loc[:, "open"] = [100.0, 100.0, 95.0]
        frame.loc[:, "close"] = [100.0, 100.0, 90.0]
        frame.loc[:, "high"] = [101.0, 101.0, 96.0]
        frame.loc[:, "low"] = [99.0, 99.0, 89.0]
        frame["crossover"] = [0, 1, 1]
        frame["execution_signal"] = [0, 1, 1]

        overrides = {
            "USE_TAKE_PROFIT": False,
            "USE_TRAILING_STOP": False,
            "USE_TIME_EXIT": False,
            "USE_STOP_LOSS": True,
            "STOP_LOSS_PCT": 0.05,
            "BACKTEST_SLIPPAGE_BPS": 0.0,
            "BACKTEST_COMMISSION_BPS": 0.0,
        }
        with mock.patch.multiple(settings, **overrides), mock.patch.object(
            backtester, "calculate_position_size", return_value=1
        ):
            result = backtester._run_single_backtest(frame, log_trades=False)

        buys = [trade for trade in result["trades"] if trade["type"] == "BUY"]
        self.assertEqual(len(buys), 1)
        self.assertEqual(result["trades"][-1]["exit_reason"].split()[0], "stop_loss")


class RuntimeAndDataSafetyTests(unittest.TestCase):
    def test_shared_analysis_service_builds_registered_strategy_features(self):
        from application.market_analysis import analyze_market_frame

        frame = small_frame(120)
        x = np.arange(len(frame), dtype=float)
        close = 100.0 + 0.08 * x + 4.0 * np.sin(x / 7.0)
        frame["close"] = close
        frame["open"] = close + 0.2 * np.cos(x / 3.0)
        frame["high"] = np.maximum(frame["open"], close) + 1.0
        frame["low"] = np.minimum(frame["open"], close) - 1.0
        analysis = analyze_market_frame(frame, "TEST")
        self.assertEqual(analysis.symbol, "TEST")
        self.assertIn(analysis.decision, {"BUY", "SELL", "HOLD"})
        self.assertGreaterEqual(len(analysis.report["strategies"]), 6)
        self.assertIn("buy_3d_pct", analysis.probabilities)

    def test_execution_defaults_disabled_and_paper_only(self):
        from config.runtime import load_runtime_config

        with mock.patch.dict(os.environ, {}, clear=True):
            config = load_runtime_config()
        self.assertFalse(config.execution_enabled)
        self.assertEqual(config.approved_strategies, ())
        self.assertTrue(config.paper_trading)

    def test_invalid_execution_flag_rejected(self):
        from config.runtime import load_runtime_config

        with mock.patch.dict(os.environ, {"QUANTBOT_EXECUTION_ENABLED": "sometimes"}, clear=True):
            with self.assertRaises(ValueError):
                load_runtime_config()

    def test_provider_failure_does_not_fall_back_to_synthetic_data(self):
        from data import market_data

        with mock.patch.object(market_data, "USE_SIMULATED_DATA", False), mock.patch.object(
            market_data.yf, "download", side_effect=RuntimeError("provider unavailable")
        ):
            with self.assertRaises(market_data.MarketDataError):
                market_data.get_historical_data("TEST")

    def test_explicit_simulation_is_marked_as_synthetic(self):
        from data import market_data

        with mock.patch.object(market_data, "USE_SIMULATED_DATA", True):
            frame = market_data.get_historical_data("TEST")
        self.assertTrue(frame.attrs["simulated"])
        self.assertEqual(frame.attrs["source"], "synthetic")

    def test_paper_preflight_requires_approval_verified_data_and_freshness(self):
        from datetime import datetime, timezone
        from application.execution_policy import (
            issue_paper_order_authorization,
            paper_execution_block_reason,
        )
        from config.runtime import RuntimeConfig

        frame = small_frame(2)
        frame.attrs.update({"simulated": False, "source": "test-provider"})
        now = datetime(2024, 1, 10, tzinfo=timezone.utc)
        approved = RuntimeConfig(True, ("ensemble",), True)
        self.assertIsNone(paper_execution_block_reason(approved, "ensemble", frame, now=now))
        with self.assertRaises(PermissionError):
            issue_paper_order_authorization(
                approved,
                "ensemble",
                "TEST",
                frame,
                action="entry",
                risk_controls_passed=False,
                now=now,
            )
        self.assertIn("not approved", paper_execution_block_reason(
            approved, "other", frame, now=now
        ))
        frame.attrs["simulated"] = True
        self.assertIn("simulated", paper_execution_block_reason(
            approved, "ensemble", frame, now=now
        ))
        frame.attrs["simulated"] = False
        stale_now = datetime(2024, 2, 1, tzinfo=timezone.utc)
        self.assertIn("stale", paper_execution_block_reason(
            approved, "ensemble", frame, now=stale_now
        ))


class RiskGateTests(unittest.TestCase):
    def test_invalid_equity_and_missing_high_water_mark_fail_closed(self):
        from risk.risk_manager import (
            check_daily_loss_limit,
            check_drawdown_circuit_breaker,
        )

        self.assertTrue(check_drawdown_circuit_breaker(float("nan"), 100_000))
        self.assertTrue(check_drawdown_circuit_breaker(100_000, None))
        self.assertTrue(check_drawdown_circuit_breaker(0, 100_000))
        self.assertTrue(check_daily_loss_limit(float("nan"), 100_000))
        self.assertTrue(check_daily_loss_limit(-6_000, 100_000))
        self.assertFalse(check_daily_loss_limit(0, 100_000))

    def test_equity_high_water_mark_persists_and_detects_drawdown(self):
        import tempfile
        from risk.equity_state import update_equity_state

        with tempfile.TemporaryDirectory() as temporary:
            state_path = Path(temporary) / "risk.json"
            first = update_equity_state("paper-account", 120_000, state_path)
            second = update_equity_state("paper-account", 110_000, state_path)
            self.assertEqual(first["peak_equity"], 120_000)
            self.assertEqual(second["peak_equity"], 120_000)
            self.assertAlmostEqual(second["drawdown_pct"], -8.3333, places=3)


class BrokerFailureTests(unittest.TestCase):
    class StatusError(Exception):
        def __init__(self, status_code):
            self.status_code = status_code

    @staticmethod
    def authorization(action="entry"):
        from datetime import datetime, timezone
        from application.execution_policy import issue_paper_order_authorization
        from config.runtime import RuntimeConfig

        now = datetime.now(timezone.utc)
        frame = small_frame(2)
        frame.index = pd.date_range(end=pd.Timestamp(now), periods=2, freq="D")
        frame.attrs.update({"simulated": False, "source": "test-provider"})
        return issue_paper_order_authorization(
            RuntimeConfig(True, ("ensemble",), True),
            "ensemble",
            "TEST",
            frame,
            action=action,
            risk_controls_passed=(action == "entry"),
            now=now,
        )

    def test_broker_rejects_direct_buy_without_single_use_authorization(self):
        from execution import broker

        with self.assertRaises(broker.BrokerOrderError) as caught:
            broker.buy("TEST", 1)
        self.assertEqual(caught.exception.state, "not_authorized")

    def test_sell_cannot_exceed_confirmed_long_position(self):
        from execution import broker

        client = SimpleNamespace(submit_order=mock.Mock())
        with mock.patch.object(broker, "_get_client", return_value=client), mock.patch.object(
            broker, "get_position", return_value={"qty": 2}
        ):
            with self.assertRaises(broker.BrokerOrderError) as caught:
                broker.sell("TEST", qty=3, authorization=self.authorization("exit"))
        self.assertEqual(caught.exception.state, "not_submitted")
        client.submit_order.assert_not_called()

    def test_position_404_is_flat_but_other_errors_are_unknown(self):
        from execution import broker

        client = SimpleNamespace(
            get_open_position=mock.Mock(side_effect=self.StatusError(404))
        )
        with mock.patch.object(broker, "ALPACA_PY_AVAILABLE", True), mock.patch.object(
            broker, "_get_client", return_value=client
        ):
            self.assertIsNone(broker.get_position("TEST"))
            client.get_open_position.side_effect = self.StatusError(503)
            with self.assertRaises(broker.BrokerStateError):
                broker.get_position("TEST")

    def test_activity_failure_is_not_zero_activity(self):
        from execution import broker

        with mock.patch.object(broker, "_get_client", return_value=object()), mock.patch.object(
            broker, "get_position", side_effect=broker.BrokerStateError("unknown")
        ):
            with self.assertRaises(broker.BrokerStateError):
                broker.get_today_activity("TEST")

    def test_order_states_distinguish_partial_fill_and_terminal_states(self):
        from execution.broker import _order_state

        for status, expected in (
            ("new", "accepted"),
            ("partially_filled", "partially_filled"),
            ("filled", "filled"),
            ("rejected", "rejected"),
            ("canceled", "canceled"),
            ("expired", "expired"),
            ("pending_cancel", "unknown"),
        ):
            with self.subTest(status=status):
                self.assertEqual(_order_state(SimpleNamespace(status=status)), expected)

    def test_broker_http_rejection_is_reported_as_rejected(self):
        from execution import broker

        class Rejected(Exception):
            status_code = 422

        class FakeClient:
            def submit_order(self, request):
                raise Rejected()

        with mock.patch.object(broker, "ALPACA_PY_AVAILABLE", True), mock.patch.object(
            broker, "_get_client", return_value=FakeClient()
        ), mock.patch.object(broker, "get_position", return_value=None), mock.patch.object(
            broker, "USE_STOP_LOSS", False
        ), mock.patch.object(broker, "USE_TAKE_PROFIT", False):
            with self.assertRaises(broker.BrokerOrderError) as caught:
                broker.buy("TEST", 1, authorization=self.authorization())
        self.assertEqual(caught.exception.state, "rejected")

    def test_order_reconciliation_requests_nested_protective_legs(self):
        try:
            from alpaca.trading.requests import GetOrderByIdRequest
        except ImportError:
            self.skipTest("alpaca-py is not installed")
        from execution import broker

        observed = {}
        leg = SimpleNamespace(
            id="leg-id", status="held", type="stop", side="sell", qty="2"
        )

        class FakeClient:
            def get_order_by_id(self, order_id, filter=None):
                observed["nested"] = filter.nested
                return SimpleNamespace(
                    id=order_id,
                    symbol="TEST",
                    side="buy",
                    qty="2",
                    status="partially_filled",
                    filled_qty="1",
                    filled_avg_price="101.25",
                    order_class="oto",
                    legs=[leg],
                )

        with mock.patch.object(broker, "ALPACA_PY_AVAILABLE", True), mock.patch.object(
            broker, "_get_client", return_value=FakeClient()
        ):
            result = broker.get_order_status("paper-order")
        self.assertTrue(observed["nested"])
        self.assertEqual(result["status"], "partially_filled")
        self.assertEqual(result["filled_qty"], 1.0)
        self.assertTrue(result["protective_orders_verified"])

    def test_protected_buy_uses_alpaca_bracket_order_fields(self):
        try:
            from alpaca.trading.enums import OrderClass
        except ImportError:
            self.skipTest("alpaca-py is not installed")
        from execution import broker
        if broker.ALPACA_PY_AVAILABLE is not True:
            self.skipTest("alpaca-py is not the active broker SDK")

        submitted = {}

        class FakeClient:
            def submit_order(self, request):
                submitted["request"] = request
                return SimpleNamespace(
                    id="paper-order",
                    status="new",
                    filled_qty="0",
                    filled_avg_price=None,
                )

        with mock.patch.object(broker, "ALPACA_PY_AVAILABLE", True), mock.patch.object(
            broker, "_get_client", return_value=FakeClient()
        ), mock.patch.object(broker, "get_position", return_value=None), mock.patch.object(
            broker, "USE_STOP_LOSS", True
        ), mock.patch.object(broker, "USE_TAKE_PROFIT", True):
            result = broker.buy(
                "TEST",
                2,
                stop_loss_price=95.0,
                take_profit_price=110.0,
                authorization=self.authorization(),
            )

        request = submitted["request"]
        self.assertEqual(request.order_class, OrderClass.BRACKET)
        self.assertEqual(float(request.stop_loss.stop_price), 95.0)
        self.assertEqual(float(request.take_profit.limit_price), 110.0)
        self.assertEqual(result["status"], "accepted")
        self.assertEqual(result["submission_state"], "submitted")


if __name__ == "__main__":
    unittest.main(verbosity=2)
