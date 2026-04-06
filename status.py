#!/usr/bin/env python3
"""
Mentat status report.

Usage:
  python3 status.py                    # last 50 prompts summary
  python3 status.py --last 200         # wider window
  python3 status.py --cost             # monthly cost breakdown
  python3 status.py --explain "text"   # show scoring breakdown for a prompt
"""
import sys
import json
import argparse
import datetime
from pathlib import Path
from collections import Counter, defaultdict

_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(_ROOT))

from score import score, TIER_NAMES
from thresholds import ThresholdsManager

HISTORY_FILE = Path.home() / ".claude" / "mentat_history.jsonl"
THRESHOLDS_FILE = _ROOT / "thresholds.json"


def _load_history(last_n: int = None) -> list:
    """Load history entries from JSONL file. Returns list of dicts."""
    if not HISTORY_FILE.exists():
        return []
    lines = HISTORY_FILE.read_text().splitlines()
    if last_n:
        lines = lines[-last_n:]
    entries = []
    for line in lines:
        try:
            entries.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return entries


def _cmd_status(args) -> None:
    """Print summary: thresholds, recent tier distribution, escalations."""
    tm = ThresholdsManager(str(THRESHOLDS_FILE))
    entries = _load_history(args.last)

    print("=" * 52)
    print("  MENTAT STATUS")
    print("=" * 52)

    print(f"\nEscalation threshold: {tm.escalation_threshold} escalations → +1 tier")
    boosts = tm._data.get("pattern_boosts", {})
    if boosts:
        print(f"Learned boosts: {len(boosts)} patterns")
        for h, entry in list(boosts.items())[:5]:
            count = entry.get("count", entry) if isinstance(entry, dict) else entry
            print(f"  {h}: count={count}")
    else:
        print("Learned boosts: none yet")

    if not entries:
        print("\nNo history yet.")
        return

    print(f"\nLast {len(entries)} prompts:")
    tier_counts = Counter(e.get("tier_name", "?") for e in entries)
    tier_order = {v: k for k, v in TIER_NAMES.items()}
    for tier_name, count in sorted(tier_counts.items(), key=lambda x: tier_order.get(x[0], 99)):
        print(f"  {tier_name:15s}: {count:4d} prompts")

    total_cost = sum(e.get("cost_usd", 0) for e in entries)
    handled = sum(1 for e in entries if e.get("handled_directly"))
    escalated = sum(1 for e in entries if e.get("escalated"))

    print(f"\n  Estimated cost (window): ${total_cost:.6f}")
    print(f"  Handled directly (0-2):  {handled}")
    print(f"  Escalations:             {escalated}")

    escals = [e for e in entries if e.get("escalated")][-10:]
    if escals:
        print("\nLast 10 escalations:")
        for e in escals:
            print(f"  [{e.get('ts', '')[:16]}] hash:{e.get('prompt_hash', '?')} → {e.get('tier_name', '?')}")
    print()


def _cmd_cost(args) -> None:
    """Monthly cost breakdown from full history."""
    entries = _load_history()
    if not entries:
        print("No history yet.")
        return

    by_month: dict = defaultdict(float)
    by_month_tier: dict = defaultdict(Counter)
    for e in entries:
        if e.get("_compacted"):
            continue
        ts = e.get("ts", "")
        month = ts[:7]  # YYYY-MM
        cost = e.get("cost_usd", 0)
        by_month[month] += cost
        by_month_tier[month][e.get("tier_name", "?")] += 1

    print("=" * 52)
    print("  MENTAT — MONTHLY COST SUMMARY")
    print("=" * 52)
    tier_order = {v: k for k, v in TIER_NAMES.items()}
    for month in sorted(by_month.keys()):
        print(f"\n{month}  ${by_month[month]:.6f}")
        for tier_name, count in sorted(by_month_tier[month].items(), key=lambda x: tier_order.get(x[0], 99)):
            print(f"  {tier_name:15s}: {count:4d} prompts")
    print()


def _cmd_explain(prompt_text: str) -> None:
    """Show full scoring breakdown for a given prompt string."""
    result = score(prompt_text)
    print("=" * 52)
    print("  MENTAT — SCORING BREAKDOWN")
    print("=" * 52)
    print(f"\nPrompt: {prompt_text[:80]}{'...' if len(prompt_text) > 80 else ''}")
    print(f"\nResult: tier {result.tier} ({result.tier_name.upper()}) | score {result.score}")
    print("\nBreakdown:")
    for dim, val in result.breakdown.items():
        marker = "  *" if val and val != 0 else "   "
        print(f"{marker} {dim:25s}: {val}")
    print()


def main() -> None:
    parser = argparse.ArgumentParser(description="Mentat status and diagnostics")
    parser.add_argument("--last", type=int, default=50, help="Number of history entries to show")
    parser.add_argument("--cost", action="store_true", help="Monthly cost summary")
    parser.add_argument("--explain", type=str, metavar="PROMPT", help="Show scoring breakdown for a prompt")
    args = parser.parse_args()

    if args.explain:
        _cmd_explain(args.explain)
    elif args.cost:
        _cmd_cost(args)
    else:
        _cmd_status(args)


if __name__ == "__main__":
    main()
