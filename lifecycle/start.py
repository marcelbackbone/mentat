#!/usr/bin/env python3
"""
SessionStart lifecycle hook.
1. Quick Ollama health check — warns if tier 0 unavailable.
2. Injects session_last.md context if present and < 24h old.
"""
import sys
import datetime
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

SESSION_LAST = Path.home() / ".claude" / "session_last.md"
MAX_AGE_HOURS = 24


def _ollama_warning() -> str | None:
    """Return a warning string if Ollama is unreachable, else None."""
    try:
        from health import check_ollama_quick
        if not check_ollama_quick():
            return "[MENTAT] WARNING: Ollama not running — tier 0 tasks will fall back to DeepSeek"
    except Exception:
        return "[MENTAT] WARNING: Could not reach Ollama — tier 0 tasks will fall back to DeepSeek"
    return None


def main() -> None:
    output_lines = []

    warning = _ollama_warning()
    if warning:
        output_lines.append(warning)

    if SESSION_LAST.exists():
        mtime = datetime.datetime.fromtimestamp(SESSION_LAST.stat().st_mtime)
        age_hours = (datetime.datetime.now() - mtime).total_seconds() / 3600
        if age_hours <= MAX_AGE_HOURS:
            content = SESSION_LAST.read_text().strip()
            if content:
                output_lines.append("[MENTAT RESUME CONTEXT]")
                output_lines.append(content)

    if output_lines:
        print("\n".join(output_lines))

    sys.exit(0)


if __name__ == "__main__":
    main()
