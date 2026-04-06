#!/usr/bin/env python3
"""
UserPromptSubmit hook for Claude Code.
Scores every prompt and routes to cheapest capable model.
Tier 0-2: handles directly (blocks Claude). Tier 3-4: injects badge and passes through.

Invoked by Claude Code as a subprocess. Reads JSON from stdin, writes to stdout.
Exit code 2 = block Claude (tier 0-2 handled directly).
Exit code 0 = pass through to Claude (tier 3-4).
"""
import sys
import json
import os
import re
import datetime
from pathlib import Path

# Allow import from project root whether installed or run from symlink
_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

from score import score
from thresholds import ThresholdsManager
from gateway import Gateway

HISTORY_FILE = Path.home() / ".claude" / "mentat_history.jsonl"
THRESHOLDS_FILE = _ROOT / "thresholds.json"

# Tier 0-2: handle directly (block Claude). Tier 3+ pass through.
DIRECT_HANDLE_TIERS = {0, 1, 2}


def _extract_file_refs(prompt: str) -> list:
    """Extract @filename or bare /path/to/file references from prompt."""
    at_refs = re.findall(r"@(\S+)", prompt)
    path_refs = re.findall(r"(?:^|\s)(/[\w/._-]+\.[\w]+)", prompt)
    return at_refs + path_refs


def _grep_todo_fixme(file_paths: list) -> int:
    """Return 1 if any referenced file contains TODO or FIXME, else 0."""
    pattern = re.compile(r"\b(TODO|FIXME)\b")
    for path_str in file_paths[:6]:
        try:
            with open(path_str, errors="ignore") as f:
                if pattern.search(f.read()):
                    return 1
        except OSError:
            pass
    return 0


def _log(entry: dict) -> None:
    """Atomic append — one line, flush immediately. Never raises."""
    try:
        HISTORY_FILE.parent.mkdir(parents=True, exist_ok=True)
        with HISTORY_FILE.open("a") as f:
            f.write(json.dumps(entry) + "\n")
            f.flush()
    except Exception:
        pass  # Never let logging break the hook


def main() -> None:
    raw = sys.stdin.read()
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        data = {"prompt": raw, "session_id": "unknown", "transcript_length": 0}

    prompt = data.get("prompt", "")
    session_id = data.get("session_id", "unknown")

    if not prompt.strip():
        sys.exit(0)

    # [SCORE] — all side-effectful signals computed here before calling pure score()
    refs = _extract_file_refs(prompt)
    todo_boost = _grep_todo_fixme(refs)

    tm = ThresholdsManager(str(THRESHOLDS_FILE))
    prompt_hash = ThresholdsManager.hash_prompt(prompt)
    historical_boost = tm.get_pattern_boost(prompt_hash)

    result = score(
        prompt=prompt,
        file_count=len(refs),
        todo_fixme_boost=todo_boost,
        historical_boost=historical_boost,
    )

    # [LOG — pre-response; cost/tokens filled in after if direct-handle]
    log_entry = {
        "ts": datetime.datetime.utcnow().isoformat() + "Z",
        "session_id": session_id,
        "prompt_hash": prompt_hash,
        "tier": result.tier,
        "tier_name": result.tier_name,
        "score": result.score,
        "breakdown": result.breakdown,
        "keywords_matched": [k for k, v in result.breakdown.items() if v and v > 0],
        "file_count": len(refs),
        "handled_directly": result.tier in DIRECT_HANDLE_TIERS,
        "escalated": False,
        "cost_usd": 0.0,
        "input_tokens": 0,
        "output_tokens": 0,
    }

    if result.tier in DIRECT_HANDLE_TIERS:
        # [DIRECT HANDLE] — call gateway, print response, block Claude
        try:
            gw = Gateway(
                thresholds_path=str(THRESHOLDS_FILE),
                anthropic_api_key=os.getenv("ANTHROPIC_API_KEY", "sk-ant-placeholder"),
                deepseek_api_key=os.getenv("DEEPSEEK_API_KEY", "sk-placeholder"),
                openrouter_api_key=os.getenv("OPENROUTER_API_KEY", "sk-or-placeholder"),
            )
            completion = gw.complete(prompt, tier=result.tier)
            log_entry["cost_usd"] = completion.cost_usd
            log_entry["input_tokens"] = completion.input_tokens
            log_entry["output_tokens"] = completion.output_tokens
            log_entry["escalated"] = completion.escalated
            _log(log_entry)

            tier_label = f"MENTAT TIER {result.tier} — {completion.model.upper()}"
            print(f"[{tier_label}]\n{completion.content}")
            sys.exit(2)  # Block Claude from responding

        except Exception as exc:
            # On gateway failure, fall through to Claude with error context
            _log(log_entry)
            print(f"[MENTAT] Tier {result.tier} handler failed ({exc}). Falling back to Claude.")
            sys.exit(0)
    else:
        # [PASS THROUGH] — inject badge, let Claude handle
        _log(log_entry)
        badge = (
            f"[MENTAT: {result.tier_name.upper()} | "
            f"score: {result.score} | "
            f"tier: {result.tier}/4 | "
            f"files: {len(refs)}]"
        )
        print(badge)
        sys.exit(0)


if __name__ == "__main__":
    main()
