"""Validated runtime controls for the paper execution boundary.

Secrets remain in environment variables and are never returned by this module.
Live trading is deliberately not represented as a configurable runtime mode.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass


_TRUE_VALUES = {"1", "true", "yes", "on"}
_FALSE_VALUES = {"0", "false", "no", "off"}
_STRATEGY_ID = re.compile(r"^[a-zA-Z0-9_.-]+$")


def _read_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None or not value.strip():
        return default
    normalized = value.strip().lower()
    if normalized in _TRUE_VALUES:
        return True
    if normalized in _FALSE_VALUES:
        return False
    raise ValueError(f"{name} must be a boolean value")


@dataclass(frozen=True)
class RuntimeConfig:
    """Safety-relevant runtime settings; execution can only target paper."""

    execution_enabled: bool = False
    approved_strategies: tuple[str, ...] = ()
    paper_trading: bool = True


def load_runtime_config() -> RuntimeConfig:
    """Load validated, fail-safe execution controls from the environment."""
    enabled = _read_bool("QUANTBOT_EXECUTION_ENABLED", False)
    raw_approved = os.getenv("QUANTBOT_APPROVED_STRATEGIES", "")
    approved = tuple(
        item.strip().lower()
        for item in raw_approved.split(",")
        if item.strip()
    )
    if any(not _STRATEGY_ID.fullmatch(item) for item in approved):
        raise ValueError("QUANTBOT_APPROVED_STRATEGIES contains an invalid strategy id")
    if len(set(approved)) != len(approved):
        raise ValueError("QUANTBOT_APPROVED_STRATEGIES contains duplicates")
    return RuntimeConfig(
        execution_enabled=enabled,
        approved_strategies=approved,
        paper_trading=True,
    )
