"""Preflight policy for the paper-only broker deployment boundary."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pandas as pd

from config.runtime import RuntimeConfig

_AUTHORIZATION_ISSUER = object()


class PaperOrderAuthorization:
    """Opaque in-process capability issued after paper preflight checks."""

    __slots__ = ("action", "symbol", "strategy_id", "_issuer", "_used")

    def __init__(self, action: str, symbol: str, strategy_id: str, issuer):
        if issuer is not _AUTHORIZATION_ISSUER:
            raise TypeError("PaperOrderAuthorization must be issued by the execution policy")
        self.action = action
        self.symbol = symbol.strip().upper()
        self.strategy_id = strategy_id.strip().lower()
        self._issuer = issuer
        self._used = False


def issue_paper_order_authorization(
    runtime: RuntimeConfig,
    strategy_id: str,
    symbol: str,
    frame: pd.DataFrame,
    *,
    action: str,
    risk_controls_passed: bool = False,
    now: datetime | None = None,
) -> PaperOrderAuthorization:
    """Issue a one-run paper order capability after policy and risk checks."""
    if action not in {"entry", "exit"}:
        raise PermissionError("Unsupported paper order action")
    reason = paper_execution_block_reason(runtime, strategy_id, frame, now=now)
    if reason:
        raise PermissionError(reason)
    if action == "entry" and not risk_controls_passed:
        raise PermissionError("New-entry risk controls have not passed")
    return PaperOrderAuthorization(action, symbol, strategy_id, _AUTHORIZATION_ISSUER)


def validate_paper_order_authorization(
    authorization: PaperOrderAuthorization | None,
    action: str,
    symbol: str,
) -> bool:
    """Validate the broker-bound capability against order action and symbol."""
    valid = bool(
        isinstance(authorization, PaperOrderAuthorization)
        and authorization._issuer is _AUTHORIZATION_ISSUER
        and not authorization._used
        and authorization.action == action
        and authorization.symbol == symbol.strip().upper()
    )
    if valid:
        authorization._used = True
    return valid


def paper_execution_block_reason(
    runtime: RuntimeConfig,
    strategy_id: str,
    frame: pd.DataFrame,
    *,
    now: datetime | None = None,
    max_data_age: timedelta = timedelta(days=7),
) -> str | None:
    """Return a specific block reason, or None when paper preflight passes."""
    if not runtime.paper_trading:
        return "Only paper trading is supported"
    if not runtime.execution_enabled:
        return "Paper execution is disabled"
    if strategy_id.strip().lower() not in runtime.approved_strategies:
        return f"Strategy '{strategy_id}' is not approved"
    if frame is None or frame.empty:
        return "Market data is unavailable"
    if frame.attrs.get("simulated") is not False:
        return "Market data is simulated or its provenance is unverified"
    source = str(frame.attrs.get("source", "")).strip().lower()
    if not source or source in {"synthetic", "simulated", "simulation"}:
        return "Market data source is unverified"
    if not isinstance(frame.index, pd.DatetimeIndex):
        return "Market data timestamps are invalid"

    latest_bar = pd.Timestamp(frame.index[-1])
    if pd.isna(latest_bar):
        return "Latest market-data timestamp is invalid"
    if latest_bar.tzinfo is None:
        latest_bar = latest_bar.tz_localize(timezone.utc)
    current = now or datetime.now(timezone.utc)
    if current.tzinfo is None:
        current = current.replace(tzinfo=timezone.utc)
    age = current - latest_bar.to_pydatetime()
    if age < timedelta(minutes=-5):
        return "Latest market-data timestamp is in the future"
    if age > max_data_age:
        return "Latest market data is stale"
    return None
