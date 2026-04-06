# CLAUDE.md — Mentat

## What is Mentat?
An intelligent LLM routing system for Claude Code. Scores every prompt across 15
dimensions in <10ms (pure Python, zero tokens) and routes to the cheapest capable
model: Ollama → DeepSeek → Haiku → Sonnet → Opus. Includes session persistence
via auto-commits and crash-resilient session summaries.

Mentat is a global Claude Code tool, not a web app. It has no server, no HTTP API,
no frontend. It runs as Claude Code hooks and a set of Python scripts.

## Project details
| Property | Value |
|---|---|
| Brand | Jarotorque |
| Repo | git@github.com:marcelbackbone/mentat.git |
| Python | 3.10+ |
| Install target | ~/.claude/mentat/ (symlinked from here) |
| Hook config | ~/.claude/settings.json |

## Stack
- Pure Python — no frameworks, no web server
- `anthropic` SDK (Sonnet/Haiku/Opus)
- `openai` SDK (DeepSeek via base_url override)
- `httpx` (Ollama local REST)
- `pytest` for tests (install in .venv)

## Files and responsibilities
| File | Purpose |
|---|---|
| `score.py` | 15-dimension scoring engine. Pure function, no I/O |
| `gateway.py` | Unified LLM interface. Fallback chain. Cost tracking |
| `thresholds.py` | Load/save thresholds.json. Auto-escalation logic |
| `thresholds.json` | Version-controlled tier boundary config |
| `status.py` | CLI: print current thresholds, last 10 escalations, cost |
| `hooks/user_prompt_submit.py` | Claude Code hook: score → log → route |
| `lifecycle/start.py` | SessionStart: inject last session context |
| `lifecycle/stop.py` | Stop: session summary + threshold update + git gc |
| `lifecycle/post_tool.py` | PostToolUse(Write,Edit): auto-commit to wip branch |
| `deploy/install.sh` | Wire hooks into ~/.claude/settings.json |

## Secrets
No secrets in this project. API keys read from environment:
- `ANTHROPIC_API_KEY`
- `DEEPSEEK_API_KEY`
- `OLLAMA_HOST` (default: http://localhost:11434)

## Testing
```bash
cd /home/marcel/projects/mentat
source .venv/bin/activate
pytest tests/ -v
```

## Rules
- score.py must never do I/O (no file reads, no network calls)
- gateway.py never called outside gateway.py — all LLM calls go through it
- All costs logged to ~/.claude/mentat_history.jsonl per call
- Hooks must exit within 500ms for tier 2-4 (just score + log)
- Hooks may take longer for tier 0-1 (waiting on Ollama/DeepSeek)
