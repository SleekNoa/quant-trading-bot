"""
execution/broker.py — Alpaca Paper Trading Execution
=====================================================
Fixes vs original:
    1. Uses alpaca-py (current SDK) instead of deprecated alpaca-trade-api
    2. Checks existing position before buying (prevents double-entry)
    3. Sells ACTUAL position qty (not hardcoded 1)
    4. Submits bracket orders with stop-loss when USE_STOP_LOSS=True
    5. Returns structured result dicts for downstream logging
    6. get_today_activity reads filled orders — not position qty
    7. sell() uses OrderSide.SELL (was incorrectly OrderSide.BUY)
    8. sell() no longer references undefined stop_loss_price / price
    9. Uses custom CA bundle with corporate proxy certificates for SSL verification
"""

import os
import ssl
import certifi
from utils.logger import logger

# ── Configure SSL to use custom CA bundle with corporate certificates ────────────
# This must be set before any HTTPS connections are made
# The custom_cacert.pem includes all Raytheon/RTX corporate certificates
_custom_ca_path = os.path.join(os.path.dirname(certifi.__file__), 'custom_cacert.pem')
if os.path.exists(_custom_ca_path):
    os.environ.setdefault('SSL_CERT_FILE', _custom_ca_path)
    os.environ.setdefault('REQUESTS_CA_BUNDLE', _custom_ca_path)
    os.environ.setdefault('CURL_CA_BUNDLE', _custom_ca_path)
    logger.info(f"[broker] Using custom CA bundle: {_custom_ca_path}")
else:
    # Fallback to certifi default
    os.environ.setdefault('SSL_CERT_FILE', certifi.where())
    os.environ.setdefault('REQUESTS_CA_BUNDLE', certifi.where())
    os.environ.setdefault('CURL_CA_BUNDLE', certifi.where())
    logger.warning(f"[broker] Custom CA bundle not found, using certifi default")
from config.settings import (
    ALPACA_API_KEY, ALPACA_SECRET_KEY,
    USE_STOP_LOSS, STOP_LOSS_PCT,
    USE_TAKE_PROFIT, TAKE_PROFIT_PCT,
)

# ── SDK import with graceful fallback ─────────────────────────────────
try:
    from alpaca.trading.client import TradingClient
    from alpaca.trading.requests import (
        MarketOrderRequest, LimitOrderRequest,
        StopLossRequest, TakeProfitRequest,
        GetOrdersRequest, GetOrderByIdRequest,
    )
    from alpaca.trading.enums import OrderSide, TimeInForce, QueryOrderStatus
    from alpaca.trading.enums import OrderClass
    ALPACA_PY_AVAILABLE = True
except ImportError:
    try:
        import alpaca_trade_api as tradeapi
        ALPACA_PY_AVAILABLE = False
        logger.warning("[broker] alpaca-py not found — falling back to alpaca-trade-api.")
    except ImportError:
        ALPACA_PY_AVAILABLE = None
        logger.error("[broker] No Alpaca SDK found. Install: pip install alpaca-py")

PAPER_BASE_URL = "https://paper-api.alpaca.markets"


class BrokerStateError(RuntimeError):
    """Broker account, position, or activity state could not be confirmed."""


class BrokerOrderError(RuntimeError):
    """An order was rejected locally or its submission state is uncertain."""

    def __init__(self, state: str, message: str):
        super().__init__(message)
        self.state = state


def _http_status(exc: Exception):
    response = getattr(exc, "response", None)
    status = getattr(exc, "status_code", None) or getattr(response, "status_code", None)
    try:
        return int(status) if status is not None else None
    except (TypeError, ValueError):
        return None


def _order_state(order) -> str:
    status = str(getattr(order, "status", "unknown")).lower().split(".")[-1]
    return {
        "new": "accepted",
        "accepted": "accepted",
        "accepted_for_bidding": "accepted",
        "pending_new": "accepted",
        "partially_filled": "partially_filled",
        "filled": "filled",
        "rejected": "rejected",
        "canceled": "canceled",
        "cancelled": "canceled",
        "expired": "expired",
    }.get(status, "unknown")


def _order_result(order, symbol: str, side: str, qty: int) -> dict:
    order_id = getattr(order, "id", None)
    if order_id is None:
        raise BrokerOrderError("unknown", "Broker response did not include an order id")
    legs = getattr(order, "legs", None) or []
    protective_legs = [
        {
            "order_id": str(getattr(leg, "id", "")),
            "status": str(getattr(leg, "status", "unknown")).lower().split(".")[-1],
            "type": str(getattr(leg, "type", "unknown")).lower().split(".")[-1],
            "side": str(getattr(leg, "side", "unknown")).lower().split(".")[-1],
            "qty": float(getattr(leg, "qty", 0) or 0),
        }
        for leg in legs
    ]
    order_class = str(getattr(order, "order_class", "simple")).lower().split(".")[-1]
    expected_legs = 2 if order_class == "bracket" else 1 if order_class == "oto" else 0
    return {
        "order_id": str(order_id),
        "symbol": symbol,
        "side": side,
        "qty": int(qty),
        "submission_state": "submitted",
        "status": _order_state(order),
        "broker_status": str(getattr(order, "status", "unknown")).lower().split(".")[-1],
        "filled_qty": float(getattr(order, "filled_qty", 0) or 0),
        "filled_avg_price": (
            float(order.filled_avg_price)
            if getattr(order, "filled_avg_price", None) is not None
            else None
        ),
        "legs": protective_legs,
        "order_class": order_class,
        "protective_orders_verified": len(protective_legs) >= expected_legs,
    }


def _get_ssl_context():
    """Create SSL context with custom CA bundle (includes corporate certificates)."""
    custom_ca = os.path.join(os.path.dirname(certifi.__file__), 'custom_cacert.pem')
    cafile = custom_ca if os.path.exists(custom_ca) else certifi.where()
    ctx = ssl.create_default_context(cafile=cafile)
    return ctx


def _get_client():
    if ALPACA_PY_AVAILABLE is True:
        # alpaca-py uses requests internally, which respects SSL_CERT_FILE env var
        # The custom CA bundle is set at module import time above
        return TradingClient(
            ALPACA_API_KEY, ALPACA_SECRET_KEY,
            paper=True,
        )
    elif ALPACA_PY_AVAILABLE is False:
        return tradeapi.REST(
            ALPACA_API_KEY, ALPACA_SECRET_KEY,
            PAPER_BASE_URL,
            api_version="v2",
            tls_context=_get_ssl_context()
        )
    return None


def get_account() -> dict | None:
    client = _get_client()
    if client is None:
        return None
    try:
        acct = client.get_account()
        return {
            "account_id":      str(acct.id),
            "cash":            float(acct.cash),
            "portfolio_value": float(acct.portfolio_value),
            "buying_power":    float(acct.buying_power),
            "equity":          float(acct.equity),
            "last_equity":     float(acct.last_equity),
        }
    except Exception as e:
        logger.error(f"[broker] get_account failed: {e}")
        return None


def get_position(symbol: str) -> dict | None:
    """Return a position, None only for an explicit broker 404, else fail closed."""
    client = _get_client()
    if client is None:
        raise BrokerStateError("Broker client is unavailable; position is unknown")
    try:
        if ALPACA_PY_AVAILABLE:
            pos = client.get_open_position(symbol)
        else:
            pos = client.get_position(symbol)
        return {
            "qty": int(float(pos.qty)),
            "avg_entry_price": float(pos.avg_entry_price),
            "market_value": float(pos.market_value),
            "unrealized_pl": float(pos.unrealized_pl),
        }
    except Exception as exc:
        if _http_status(exc) == 404:
            return None
        logger.error("[broker] Position lookup failed; state is unknown (%s)", type(exc).__name__)
        raise BrokerStateError("Position lookup failed; broker state is unknown") from exc


def buy(
    symbol: str,
    qty: int,
    stop_loss_price: float = None,
    take_profit_price: float = None,
    authorization=None,
) -> dict | None:
    """Submit a paper market BUY with an explicit Alpaca advanced order when protected."""
    from application.execution_policy import validate_paper_order_authorization
    if not validate_paper_order_authorization(authorization, "entry", symbol):
        raise BrokerOrderError("not_authorized", "Paper entry lacks execution-policy authorization")
    if qty <= 0:
        logger.warning("[broker] Skipping BUY because quantity is invalid")
        return None

    if USE_STOP_LOSS and stop_loss_price is None:
        raise BrokerOrderError("not_submitted", "Stop-loss is enabled but no stop price was supplied")
    if USE_TAKE_PROFIT and take_profit_price is None:
        raise BrokerOrderError("not_submitted", "Take-profit is enabled but no target price was supplied")
    if USE_STOP_LOSS and float(stop_loss_price) <= 0:
        raise BrokerOrderError("not_submitted", "Stop-loss price must be positive")
    if USE_TAKE_PROFIT and float(take_profit_price) <= 0:
        raise BrokerOrderError("not_submitted", "Take-profit price must be positive")
    if USE_STOP_LOSS and USE_TAKE_PROFIT and float(take_profit_price) <= float(stop_loss_price):
        raise BrokerOrderError("not_submitted", "Bracket target must exceed the stop price")

    existing = get_position(symbol)
    if existing is not None and existing["qty"] != 0:
        logger.warning("[broker] Skipping BUY because a nonzero position already exists")
        return None

    client = _get_client()
    if client is None:
        raise BrokerOrderError("unknown", "Broker client is unavailable; order state is unknown")

    try:
        has_stop = USE_STOP_LOSS and stop_loss_price is not None
        has_target = USE_TAKE_PROFIT and take_profit_price is not None
        if ALPACA_PY_AVAILABLE:
            order_kwargs = {
                "symbol": symbol,
                "qty": qty,
                "side": OrderSide.BUY,
                "time_in_force": TimeInForce.DAY,
            }
            if has_stop and has_target:
                order_kwargs["order_class"] = OrderClass.BRACKET
            elif has_stop or has_target:
                order_kwargs["order_class"] = OrderClass.OTO
            if has_stop:
                order_kwargs["stop_loss"] = StopLossRequest(
                    stop_price=round(float(stop_loss_price), 2)
                )
            if has_target:
                order_kwargs["take_profit"] = TakeProfitRequest(
                    limit_price=round(float(take_profit_price), 2)
                )
            order = client.submit_order(MarketOrderRequest(**order_kwargs))
        else:
            order_kwargs = {
                "symbol": symbol,
                "qty": qty,
                "side": "buy",
                "type": "market",
                "time_in_force": "day",
            }
            if has_stop and has_target:
                order_kwargs["order_class"] = "bracket"
            elif has_stop or has_target:
                order_kwargs["order_class"] = "oto"
            if has_stop:
                order_kwargs["stop_loss"] = {"stop_price": round(float(stop_loss_price), 2)}
            if has_target:
                order_kwargs["take_profit"] = {"limit_price": round(float(take_profit_price), 2)}
            order = client.submit_order(**order_kwargs)
        result = _order_result(order, symbol, "buy", qty)
        logger.info(
            "[broker] BUY submitted; state=%s, broker_status=%s, order_id=%s",
            result["status"], result["broker_status"], result["order_id"],
        )
        return result
    except BrokerOrderError:
        raise
    except Exception as exc:
        status = _http_status(exc)
        state = "rejected" if status is not None and 400 <= int(status) < 500 else "unknown"
        logger.error("[broker] BUY order state=%s (%s)", state, type(exc).__name__)
        raise BrokerOrderError(
            state,
            "BUY order was rejected by the broker" if state == "rejected"
            else "BUY submission outcome is unknown; reconcile before retrying",
        ) from exc


def sell(symbol: str, qty: int = None, authorization=None) -> dict | None:
    """Submit a paper market SELL; unknown position state blocks implicit sizing."""
    from application.execution_policy import validate_paper_order_authorization
    if not validate_paper_order_authorization(authorization, "exit", symbol):
        raise BrokerOrderError("not_authorized", "Paper exit lacks execution-policy authorization")
    client = _get_client()
    if client is None:
        raise BrokerOrderError("unknown", "Broker client is unavailable; order state is unknown")

    position = get_position(symbol)
    if position is None or position["qty"] <= 0:
        logger.warning("[broker] Skipping SELL because no long position exists")
        return None
    if qty is None:
        qty = position["qty"]
    if qty <= 0:
        logger.warning("[broker] Skipping SELL because quantity is invalid")
        return None
    if qty > position["qty"]:
        raise BrokerOrderError("not_submitted", "SELL quantity exceeds the confirmed long position")

    try:
        if ALPACA_PY_AVAILABLE:
            order = client.submit_order(MarketOrderRequest(
                symbol=symbol,
                qty=qty,
                side=OrderSide.SELL,
                time_in_force=TimeInForce.DAY,
            ))
        else:
            order = client.submit_order(
                symbol=symbol,
                qty=qty,
                side="sell",
                type="market",
                time_in_force="day",
            )
        result = _order_result(order, symbol, "sell", qty)
        logger.info(
            "[broker] SELL submitted; state=%s, broker_status=%s, order_id=%s",
            result["status"], result["broker_status"], result["order_id"],
        )
        return result
    except BrokerOrderError:
        raise
    except Exception as exc:
        status = _http_status(exc)
        state = "rejected" if status is not None and 400 <= int(status) < 500 else "unknown"
        logger.error("[broker] SELL order state=%s (%s)", state, type(exc).__name__)
        raise BrokerOrderError(
            state,
            "SELL order was rejected by the broker" if state == "rejected"
            else "SELL submission outcome is unknown; reconcile before retrying",
        ) from exc


def get_order_status(order_id: str) -> dict:
    """Fetch current order state; a failed lookup is never treated as unfilled."""
    client = _get_client()
    if client is None:
        raise BrokerStateError("Broker client is unavailable; order state is unknown")
    try:
        order = (
            client.get_order_by_id(order_id, filter=GetOrderByIdRequest(nested=True))
            if ALPACA_PY_AVAILABLE
            else client.get_order(order_id)
        )
        result = _order_result(
            order,
            str(getattr(order, "symbol", "")),
            str(getattr(order, "side", "")).lower().split(".")[-1],
            int(float(getattr(order, "qty", 0) or 0)),
        )
        result["submission_state"] = "reconciled"
        return result
    except Exception as exc:
        logger.error("[broker] Order reconciliation failed; state is unknown (%s)", type(exc).__name__)
        raise BrokerStateError("Order reconciliation failed; broker state is unknown") from exc


def get_today_activity(symbol: str) -> dict:
    """Return today's fills and open orders, or raise if any broker state is unknown."""
    result = {
        "bought_qty": 0,
        "sold_qty": 0,
        "net_qty": 0,
        "pending_buy_count": 0,
        "pending_sell_count": 0,
        "has_open_position": False,
    }
    client = _get_client()
    if client is None:
        raise BrokerStateError("Broker client is unavailable; activity is unknown")

    try:
        position = get_position(symbol)
        result["has_open_position"] = position is not None and position["qty"] > 0
        if ALPACA_PY_AVAILABLE:
            from datetime import datetime, time
            from zoneinfo import ZoneInfo
            now = datetime.now(ZoneInfo("America/New_York"))
            start = datetime.combine(now.date(), time.min, tzinfo=now.tzinfo)
            end = datetime.combine(now.date(), time.max, tzinfo=now.tzinfo)
            open_orders = client.get_orders(GetOrdersRequest(
                status="open", after=start, until=end, limit=500,
            ))
            closed_orders = client.get_orders(GetOrdersRequest(
                status="closed", after=start, until=end, limit=500,
            ))
        else:
            import datetime
            now = datetime.datetime.now(datetime.timezone.utc)
            start = now.replace(hour=0, minute=0, second=0, microsecond=0)
            end = now.replace(hour=23, minute=59, second=59, microsecond=0)
            open_orders = client.list_orders(
                status="open", after=start.isoformat(), until=end.isoformat(), limit=500,
            )
            closed_orders = client.list_orders(
                status="closed", after=start.isoformat(), until=end.isoformat(), limit=500,
            )

        for order in open_orders:
            if str(order.symbol) != symbol:
                continue
            side = str(order.side).lower()
            if "buy" in side:
                result["pending_buy_count"] += 1
            if "sell" in side:
                result["pending_sell_count"] += 1

        for order in closed_orders:
            if str(order.symbol) != symbol:
                continue
            side = str(order.side).lower()
            filled_qty = int(float(order.filled_qty or 0))
            if "buy" in side:
                result["bought_qty"] += filled_qty
            if "sell" in side:
                result["sold_qty"] += filled_qty

        result["net_qty"] = result["bought_qty"] - result["sold_qty"]
        return result
    except BrokerStateError:
        raise
    except Exception as exc:
        logger.error("[broker] Activity query failed; state is unknown (%s)", type(exc).__name__)
        raise BrokerStateError("Activity query failed; broker state is unknown") from exc


def close_position(symbol: str, authorization=None) -> dict | None:
    """Convenience: close entire position immediately."""
    return sell(symbol, qty=None, authorization=authorization)
