"""Small per-session cooldown for AI-backed screening runs."""

import math
import time
from collections.abc import MutableMapping


def reserve_ai_run(
    session_state: MutableMapping[str, object],
    cooldown_seconds: int = 15,
    now: float | None = None,
) -> int:
    """Reserve an AI run or return the remaining cooldown seconds."""
    current_time = time.monotonic() if now is None else now
    last_run = session_state.get("last_ai_run_at")
    if isinstance(last_run, (int, float)):
        remaining = math.ceil(cooldown_seconds - (current_time - last_run))
        if remaining > 0:
            return remaining

    session_state["last_ai_run_at"] = current_time
    return 0
