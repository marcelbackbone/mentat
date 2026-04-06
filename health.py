#!/usr/bin/env python3
"""
Mentat health check — verifies all required models are reachable.

Usage:
  python3 health.py           # full report
  python3 health.py --quiet   # exit code only (0=pass, 1=fail)

Called by deploy/install.sh and lifecycle/start.py (Ollama-only fast check).
"""
import os
import sys
import argparse
from pathlib import Path

_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(_ROOT))

OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
REQUIRED_OLLAMA_MODEL = "llama3.2"


def check_ollama() -> tuple[bool, str]:
    try:
        import httpx
        r = httpx.get(f"{OLLAMA_HOST}/api/tags", timeout=5.0)
        r.raise_for_status()
        models = [m["name"] for m in r.json().get("models", [])]
        # Match by prefix so llama3.2 matches llama3.2:latest
        found = any(m.startswith(REQUIRED_OLLAMA_MODEL) for m in models)
        if found:
            return True, f"running — {REQUIRED_OLLAMA_MODEL} available"
        available = ", ".join(models[:5]) or "none"
        return False, (
            f"running but {REQUIRED_OLLAMA_MODEL} not found. Available: {available}\n"
            f"    Fix: ollama pull {REQUIRED_OLLAMA_MODEL}"
        )
    except Exception as exc:
        return False, (
            f"not reachable at {OLLAMA_HOST} ({exc})\n"
            f"    Fix: ollama serve"
        )


def check_deepseek() -> tuple[bool, str]:
    key = os.getenv("DEEPSEEK_API_KEY", "")
    if not key:
        return False, "DEEPSEEK_API_KEY not set\n    Fix: export DEEPSEEK_API_KEY=sk-..."
    if not key.startswith("sk-"):
        return False, "DEEPSEEK_API_KEY looks malformed (expected sk-...)"
    return True, "API key present"


def check_openrouter() -> tuple[bool, str]:
    key = os.getenv("OPENROUTER_API_KEY", "")
    if not key:
        return False, "OPENROUTER_API_KEY not set\n    Fix: free account at openrouter.ai → export OPENROUTER_API_KEY=sk-or-..."
    if not key.startswith("sk-or-"):
        return False, "OPENROUTER_API_KEY looks malformed (expected sk-or-...)"
    return True, "API key present (free tier — qwen3-coder)"


def check_anthropic() -> tuple[bool, str]:
    key = os.getenv("ANTHROPIC_API_KEY", "")
    if not key:
        return False, "ANTHROPIC_API_KEY not set\n    Fix: export ANTHROPIC_API_KEY=sk-ant-..."
    if not key.startswith("sk-ant-"):
        return False, "ANTHROPIC_API_KEY looks malformed (expected sk-ant-...)"
    # Live check with minimal token cost (max_tokens=1)
    try:
        from anthropic import Anthropic
        client = Anthropic(api_key=key)
        client.messages.create(
            model="claude-haiku-4-5-20251001",
            max_tokens=1,
            messages=[{"role": "user", "content": "hi"}],
        )
        return True, "API reachable — Haiku/Sonnet/Opus available"
    except Exception as exc:
        return False, f"API error: {exc}"


CHECKS = [
    ("Ollama      (tier 0)", check_ollama),
    ("DeepSeek    (tier 1)", check_deepseek),
    ("OpenRouter  (tier 2)", check_openrouter),
    ("Anthropic   (tier 3-4)", check_anthropic),
]


def run(quiet: bool = False) -> bool:
    all_pass = True

    if not quiet:
        print("=" * 52)
        print("  MENTAT — HEALTH CHECK")
        print("=" * 52)

    for name, fn in CHECKS:
        ok, msg = fn()
        if not ok:
            all_pass = False
        if not quiet:
            mark = "✓" if ok else "✗"
            print(f"\n  {mark} {name}")
            print(f"    {msg}")

    if not quiet:
        print()
        if all_pass:
            print("  All systems ready.\n")
        else:
            print("  One or more checks failed — fix issues above before using Mentat.\n")

    return all_pass


def check_ollama_quick() -> bool:
    """Fast Ollama-only check for use in SessionStart hook. No output."""
    ok, _ = check_ollama()
    return ok


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quiet", action="store_true", help="Exit code only, no output")
    args = parser.parse_args()
    ok = run(quiet=args.quiet)
    sys.exit(0 if ok else 1)
