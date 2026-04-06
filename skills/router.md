---
name: router
description: Explains Mentat LLM routing decisions, scoring logic, threshold management, and session persistence. Invoke when user asks about routing, model selection, cost, or mentions Mentat. Also invoke for self-improvement analysis — reading session_last.md and suggesting thresholds.json adjustments.
---

# Mentat Router Skill

Mentat is the LLM routing system installed at `~/projects/mentat/` and wired into
Claude Code via `~/.claude/settings.json`. It scores every prompt before it reaches
Claude and routes to the cheapest capable model.

## Five model tiers

| Tier | Backend | Model | Cost/1K tokens | Use for |
|------|---------|-------|---------------|---------|
| 0 | Ollama (local) | llama3.2 | $0.00 | File reads, listings, trivial lookups |
| 0 | BitNet (local) | bitnet-2b4t | $0.00 | Tier 0 fallback (requires bitnet.cpp setup) |
| 0 | ONNX GenAI (local) | phi-4-mini | $0.00 | Tier 0 fallback (requires onnxruntime-genai) |
| 1 | DeepSeek | deepseek-chat | $0.00014 | Renaming, formatting, calculations |
| 2 | OpenRouter free | qwen/qwen3-coder:free | $0.00 (rate-limited) | Simple fixes, small additions |
| 3 | Anthropic | claude-sonnet-4-6 | $0.003 | Refactoring, features, debugging |
| 4 | Anthropic | claude-opus-4-6 | $0.015 | Architecture, design, hard problems |

Fallback chain within tier 0: Ollama → BitNet → Phi-4.
Cross-tier fallback: 0→1→2→3. Opus (tier 4) is never auto-escalated to.

## Scoring overview (15 dimensions, ~10ms, zero tokens)

1. `keyword_tier` — base tier from explicit keywords (0–4)
2. `file_count` — @file references (3–5 = +1, 6+ = +2)
3. `write_scope` — edit/create/delete verbs (+1, only when base tier ≥ 2)
4. `test_involvement` — test/pytest/spec/assert (+1)
5. `multi_step` — "step by step", "walk me through" (+1)
6. `arch_scope` — "across the codebase", "all apps", "everywhere" (+2)
7. `prompt_length` — >800 chars (+1)
8. `code_blocks` — 2+ fenced code blocks (+1)
9. `question_type_plan` — "plan"/"design"/"blueprint" (+2)
10. `question_type_debug` — "debug"/"trace"/"diagnose" (+1)
11. `code_hints` — 3+ code terms (class/def/async/import...) (+1)
12. `urgency` — "quick"/"just"/"simply" (−1) | "properly"/"production"/"robust" (+1)
13. `todo_fixme` — grep of referenced files for TODO/FIXME (+1)
14. `multiple_questions` — 2–4 "?" (+1), 5+ "?" (+2)
15. `historical_boost` — learned pattern adjustment from thresholds.json (0 to +1)

**Final tier = max(0, min(4, keyword_base + Σ modifiers))**

## Viewing routing decisions

Every prompt is logged to `~/.claude/mentat_history.jsonl`:

```bash
python3 ~/projects/mentat/status.py                   # last 50 prompts
python3 ~/projects/mentat/status.py --last 200        # wider window
python3 ~/projects/mentat/status.py --cost            # monthly cost breakdown
python3 ~/projects/mentat/status.py --explain "text"  # score a prompt
```

## Adding or swapping models

Edit `~/projects/mentat/thresholds.json` only — no code changes required:

1. Add to `"models"` registry:
```json
"my-new-model": {"backend": "ollama"}
```

2. Set as default or add to fallback list in `"tiers"`:
```json
"0": {"default_model": "my-new-model", "fallback_models": [...]}
```

Supported backends: `ollama`, `bitnet`, `onnx_genai`, `deepseek`, `openrouter`, `anthropic`.

## Manual threshold adjustment

Override a prompt pattern's boost in `thresholds.json`:

```json
"pattern_boosts": {
  "f3a9c2b1d4e5": {"count": 3, "from_tier": 2, "to_tier": 3}
}
```

Or let auto-learning do it: 3 escalations on the same pattern hash → +1 tier permanently.

## Self-improvement

Mentat can improve its own routing. After any session:

1. Read `~/.claude/session_last.md` — escalation patterns are listed there
2. Use `status.py --explain "prompt text"` to check individual scoring
3. Adjust keyword tables in `score.py` or pattern boosts in `thresholds.json`
4. Record observations in `~/projects/mentat/Learnings.md`:

```
**[Date] — Routing**
- Observation: [pattern mis-routed, e.g. "fix typo" escalated to Sonnet]
- Action: [add "typo" to tier 1 keywords / lower write_scope threshold]
- Confidence: high / medium / low
```

When working on the mentat project itself (cwd = `~/projects/mentat`), apply the same
routing decisions to your own prompts — the system is self-hosted.

## Session hooks summary

| Hook | File | Trigger | Action |
|------|------|---------|--------|
| UserPromptSubmit | `hooks/user_prompt_submit.py` | Every prompt | Score → route → log |
| PostToolUse | `lifecycle/post_tool.py` | Write / Edit | Auto-commit to wip branch |
| SessionStart | `lifecycle/start.py` | Session open | Ollama check + resume context |
| Stop | `lifecycle/stop.py` | Session end | Summary + threshold update + gc |

## Disable auto-commit

```bash
export NO_AUTOSAVE=1          # for current shell session
touch .mentat-no-autosave     # for current project directory
```
