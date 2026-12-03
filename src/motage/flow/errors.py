"""Typed Flow automation failures mapped to CLI exit codes."""
from __future__ import annotations

from pathlib import Path


class FlowError(RuntimeError):
    exit_code = 1
    code = "FLOW_ERROR"


class UiDrift(FlowError):
    """A configured locator no longer matches the Flow UI."""

    exit_code = 3
    code = "UI_DRIFT"

    def __init__(self, step: str, key: str, debug_dir: Path):
        self.step, self.key, self.debug_dir = step, key, debug_dir
        super().__init__(f"UI drift at step '{step}': selector '{key}' not found (evidence: {debug_dir})")


class HardStop(FlowError):
    """CAPTCHA / verification / sign-out / quota. Never retried or bypassed."""

    exit_code = 4
    code = "HARD_STOP"

    def __init__(self, reason: str, debug_dir: Path | None = None):
        self.reason, self.debug_dir = reason, debug_dir
        super().__init__(f"HARD STOP: {reason}. Resolve it manually in the browser, then re-run.")


class FlowTimeout(FlowError):
    code = "FLOW_TIMEOUT"


class ProfileLocked(FlowError):
    """Another Chrome instance holds SingletonLock on the profile directory."""

    exit_code = 2
    code = "PROFILE_LOCKED"
