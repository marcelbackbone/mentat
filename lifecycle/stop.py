#!/usr/bin/env python3
"""
Stop lifecycle hook.
1. Reads last session's JSONL entries
2. Writes ~/.claude/session_last.md with session summary
3. Updates thresholds.json from escalation patterns
4. Runs git gc --auto
5. Prunes wip branches older than 14 days
6. Compacts history JSONL to 5000 lines
"""
import sys
import json
import subprocess
import datetime
from pathlib import Path
from collections import Counter

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

from thresholds import ThresholdsManager

HISTORY_FILE = Path.home() / ".claude" / "mentat_history.jsonl"
SESSION_LAST = Path.home() / ".claude" / "session_last.md"
THRESHOLDS_FILE = _ROOT / "thresholds.json"
WIP_PRUNE_DAYS = 14


def _read_last_session(session_id: str) -> list:
    if not HISTORY_FILE.exists():
        return []
    entries = []
    for line in HISTORY_FILE.read_text().splitlines():
        try:
            e = json.loads(line)
            if e.get("session_id") == session_id:
                entries.append(e)
        except json.JSONDecodeError:
            pass
    return entries


def _write_session_summary(entries: list, session_id: str) -> None:
    if not entries:
        return
    ts = datetime.datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC")
    tier_counts = Counter(e["tier_name"] for e in entries)
    total_cost = sum(e.get("cost_usd", 0) for e in entries)
    escalations = [e for e in entries if e.get("escalated")]
    direct_handled = [e for e in entries if e.get("handled_directly")]

    lines = [
        f"# Session: {ts}",
        f"Session ID: {session_id}",
        "",
        "## Routing summary",
        f"- Prompts scored: {len(entries)}",
        f"- Handled directly (tier 0-2): {len(direct_handled)}",
        f"- Escalations: {len(escalations)}",
        f"- Estimated cost: ${total_cost:.6f}",
        "",
        "## Tier distribution",
    ]
    try:
        from score import TIER_NAMES
        tier_order = {v: k for k, v in TIER_NAMES.items()}
        sorted_tiers = sorted(tier_counts.items(), key=lambda x: tier_order.get(x[0], 99))
    except Exception:
        sorted_tiers = sorted(tier_counts.items())
    for tier_name, count in sorted_tiers:
        lines.append(f"- {tier_name}: {count}")

    if escalations:
        lines += ["", "## Escalations (patterns to review)"]
        for e in escalations[-5:]:
            lines.append(f"- hash:{e['prompt_hash']} {e['tier_name']} (escalated)")

    SESSION_LAST.parent.mkdir(parents=True, exist_ok=True)
    SESSION_LAST.write_text("\n".join(lines) + "\n")


def _update_thresholds(entries: list) -> None:
    tm = ThresholdsManager(str(THRESHOLDS_FILE))
    for e in entries:
        if e.get("escalated"):
            final_tier = e.get("tier", 2)
            from_tier = max(0, final_tier - 1)
            tm.record_escalation(e["prompt_hash"], from_tier=from_tier, to_tier=final_tier)


def _compact_history(max_lines: int = 5000) -> None:
    """Keep last max_lines entries; prepend a summary line for compacted entries."""
    if not HISTORY_FILE.exists():
        return
    lines = HISTORY_FILE.read_text().splitlines()
    if len(lines) <= max_lines:
        return
    dropped = lines[:-max_lines]
    kept = lines[-max_lines:]
    costs = []
    for line in dropped:
        try:
            costs.append(json.loads(line).get("cost_usd", 0))
        except json.JSONDecodeError:
            pass
    summary = json.dumps({
        "ts": datetime.datetime.utcnow().isoformat() + "Z",
        "_compacted": True,
        "entries_dropped": len(dropped),
        "cost_usd_total": round(sum(costs), 8),
    })
    HISTORY_FILE.write_text(summary + "\n" + "\n".join(kept) + "\n")


def _in_git_repo() -> bool:
    """Return True if the current working directory is inside a git repo."""
    result = subprocess.run(
        ["git", "rev-parse", "--is-inside-work-tree"],
        capture_output=True, text=True
    )
    return result.returncode == 0


def _prune_old_wip_branches() -> None:
    result = subprocess.run(
        ["git", "branch", "--list", "wip/*"], capture_output=True, text=True
    )
    cutoff = datetime.date.today() - datetime.timedelta(days=WIP_PRUNE_DAYS)
    for line in result.stdout.splitlines():
        branch = line.strip().lstrip("* ")
        if not branch.startswith("wip/"):
            continue
        try:
            date_part = branch.split("/", 1)[1]
            branch_date = datetime.date.fromisoformat(date_part)
            if branch_date < cutoff:
                subprocess.run(["git", "branch", "-D", branch], capture_output=True)
        except (ValueError, IndexError):
            pass


def main() -> None:
    raw = sys.stdin.read()
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        data = {}

    session_id = data.get("session_id", "unknown")

    try:
        entries = _read_last_session(session_id)
        _write_session_summary(entries, session_id)
        _update_thresholds(entries)
    except Exception:
        pass  # Never let summary/threshold work break the hook

    try:
        if _in_git_repo():
            subprocess.run(["git", "gc", "--auto", "--quiet"], capture_output=True)
            _prune_old_wip_branches()
    except Exception:
        pass

    try:
        _compact_history()
    except Exception:
        pass

    sys.exit(0)


if __name__ == "__main__":
    main()
