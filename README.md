# Mentat

An intelligent LLM routing system for [Claude Code](https://claude.ai/claude-code). Scores every prompt across 15 dimensions in <10ms (pure Python, zero tokens) and routes to the cheapest capable model:

```
Tier 0 — Ollama (local, free)        read/show/display
Tier 1 — DeepSeek                    format/rename/convert
Tier 2 — OpenRouter free             fix/update/add/validate
Tier 3 — Claude Sonnet               refactor/implement/debug/explain
Tier 4 — Claude Opus                 architect/design system/from scratch
```

Includes session persistence via auto-commits and crash-resilient session summaries.

---

## How it works

Mentat installs four Claude Code hooks:

| Hook | File | What it does |
|---|---|---|
| `UserPromptSubmit` | `hooks/user_prompt_submit.py` | Scores prompt → logs tier + model in status bar |
| `SessionStart` | `lifecycle/start.py` | Injects last session summary into context |
| `Stop` | `lifecycle/stop.py` | Writes session summary + updates routing thresholds |
| `PostToolUse` | `lifecycle/post_tool.py` | Auto-commits Write/Edit changes to a `wip` branch |

The hook fires on every prompt and logs the result to `~/.claude/mentat_history.jsonl`. No tokens are consumed for routing — it's all regex + heuristics.

---

## Scoring dimensions

`score.py` evaluates 15 signals and produces a `ScoringResult(tier, score, tier_name, breakdown)`:

| Dimension | What it detects |
|---|---|
| `keyword_tier` | Primary verb: architect / refactor / fix / rename / read |
| `file_count` | Number of `@file` references in the prompt |
| `write_scope` | Edit/create/delete intent combined with tier ≥ 2 |
| `test_involvement` | pytest / spec / assert / coverage keywords |
| `multi_step` | "step by step", "walk me through", "end to end" |
| `prompt_length` | > 800 chars gets a boost |
| `code_blocks` | ≥ 2 fenced code blocks |
| `question_type_plan` | plan / design / blueprint / strategy |
| `question_type_debug` | debug / trace / diagnose / "why is" |
| `code_hints` | ≥ 3 of: class / def / async / import / function |
| `urgency` | "quick"/"just" → down; "production"/"robust" → up |
| `arch_scope` | "across the codebase" / "system-wide" / "everywhere" |
| `todo_fixme_boost` | Grep of referenced files for TODO/FIXME |
| `multiple_questions` | > 2 question marks → +1, > 4 → +2 |
| `historical_boost` | Pattern match against `thresholds.json` escalation history |
| `complexity_proxy` | ≥ 3 complexity connectors ("and also", "additionally", etc.) |

---

## Requirements

- Python 3.10+
- Claude Code CLI installed and configured
- At least one of:
  - [Ollama](https://ollama.com/) running locally (tier 0)
  - `DEEPSEEK_API_KEY` (tier 1)
  - `OPENROUTER_API_KEY` (tier 2)
  - `ANTHROPIC_API_KEY` (tiers 3–4)

Optional local backends (tier 0 fallbacks):
- [bitnet.cpp](https://github.com/microsoft/BitNet) — set `run_inference_script` path in `thresholds.json`
- [ONNX GenAI](https://github.com/microsoft/onnxruntime-genai) — install `onnxruntime-genai`, set `model_path` in `thresholds.json`

---

## Installation

```bash
# 1. Clone the repo
git clone https://github.com/marcelbackbone/mentat.git ~/projects/mentat
cd ~/projects/mentat

# 2. Create a virtual environment and install dependencies
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 3. Set your API keys in the environment
#    Add these to ~/.bashrc or ~/.zshrc as appropriate
export ANTHROPIC_API_KEY=sk-ant-...
export DEEPSEEK_API_KEY=sk-...
export OPENROUTER_API_KEY=sk-or-...
export OLLAMA_HOST=http://localhost:11434   # default, omit if using standard Ollama

# 4. Run the installer — wires hooks into ~/.claude/settings.json
bash deploy/install.sh
```

The installer:
- Creates a symlink `~/.claude/mentat → ~/projects/mentat`
- Injects four hook entries into `~/.claude/settings.json`
- Runs a health check (`health.py`)

**Restart Claude Code** after installation to activate the hooks.

---

## Model configuration

All routing is driven by `thresholds.json` — no code changes needed to swap models.

```json
{
  "tiers": {
    "0": { "default_model": "llama3.2", "fallback_models": ["bitnet-2b4t", "phi-4-mini"] },
    "1": { "default_model": "deepseek-chat" },
    "2": { "default_model": "qwen/qwen3-coder:free" },
    "3": { "default_model": "claude-sonnet-4-6" },
    "4": { "default_model": "claude-opus-4-6" }
  }
}
```

To use a different model at any tier, change `default_model` in `thresholds.json`. Within-tier fallbacks are tried in order before cross-tier escalation. The system never auto-escalates to Opus (tier 4) — that requires a score matching tier 4 keywords.

---

## Fallback chain

```
Tier 0: ollama → bitnet → onnx_genai
         ↓ (any failure)
Tier 1: deepseek
         ↓
Tier 2: openrouter (free)
         ↓
Tier 3: claude-sonnet  ← escalation ceiling
```

Opus is never reached via automatic escalation. It's only used when the prompt scores tier 4 directly.

---

## Cost tracking

Every call is appended to `~/.claude/mentat_history.jsonl`:

```json
{
  "ts": "2026-04-06T17:00:00Z",
  "prompt_preview": "refactor the auth module...",
  "tier": 3,
  "model": "claude-sonnet-4-6",
  "input_tokens": 420,
  "output_tokens": 180,
  "cost_usd": 0.0014,
  "score": 0.625
}
```

---

## Running tests

```bash
cd ~/projects/mentat
source .venv/bin/activate
pytest tests/ -v
```

37 tests covering the scoring engine, gateway routing, fallback logic, cost calculation, and threshold management.

---

## Project structure

```
mentat/
├── score.py                  # 15-dimension scoring engine (pure function, no I/O)
├── gateway.py                # Unified LLM interface — all backends, fallback chain
├── thresholds.py             # Load/save thresholds.json, auto-escalation logic
├── thresholds.json           # Version-controlled tier + model config
├── status.py                 # CLI: current thresholds, last 10 escalations, cost
├── health.py                 # Startup health check
├── hooks/
│   └── user_prompt_submit.py # Claude Code hook: score → log → route
├── lifecycle/
│   ├── start.py              # SessionStart: inject last session context
│   ├── stop.py               # Stop: session summary + threshold update + git gc
│   └── post_tool.py          # PostToolUse(Write,Edit): auto-commit to wip branch
├── deploy/
│   └── install.sh            # Wire hooks into ~/.claude/settings.json
└── tests/
    ├── test_score.py
    ├── test_gateway.py
    └── test_thresholds.py
```

---

## License

MIT
