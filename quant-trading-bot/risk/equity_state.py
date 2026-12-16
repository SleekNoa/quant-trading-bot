"""Persist account equity high-water marks for drawdown checks."""

from __future__ import annotations

import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path


def update_equity_state(account_id: str, equity: float, state_path: str | Path | None = None) -> dict:
    """Update a durable account high-water mark and return drawdown state.

    A malformed state file raises instead of silently resetting the high-water
    mark. Callers should fail closed when this state cannot be read or saved.
    """
    if not account_id:
        raise ValueError("account_id is required for persistent risk state")
    try:
        equity = float(equity)
    except (TypeError, ValueError) as exc:
        raise ValueError("equity must be a finite positive value") from exc
    if not math.isfinite(equity) or equity <= 0:
        raise ValueError("equity must be a finite positive value")

    path = Path(
        state_path
        or os.environ.get("QUANTBOT_RISK_STATE")
        or Path(__file__).resolve().parents[1] / "data" / "risk_state.json"
    )
    if path.exists():
        state = json.loads(path.read_text(encoding="utf-8"))
        accounts = state.get("accounts", {})
    else:
        state = {"accounts": {}}
        accounts = state["accounts"]

    now = datetime.now(timezone.utc).isoformat()
    prior = accounts.get(str(account_id), {})
    peak = max(float(prior.get("peak_equity", equity)), float(equity))
    accounts[str(account_id)] = {
        "peak_equity": peak,
        "updated_at": now,
    }
    state["accounts"] = accounts

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(state, indent=2), encoding="utf-8")
    temporary.replace(path)

    drawdown = (float(equity) - peak) / peak
    return {"peak_equity": peak, "drawdown_pct": drawdown * 100.0, "updated_at": now}
