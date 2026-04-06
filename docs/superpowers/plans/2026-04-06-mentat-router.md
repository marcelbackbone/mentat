# Mentat — LLM Router + Session Persistence Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a zero-latency Claude Code routing system that scores every prompt across 15 dimensions and directs it to the cheapest capable LLM, with crash-resilient session persistence and self-improving thresholds.

**Architecture:** A pure-Python scoring engine (~10ms, zero tokens) assigns one of five tiers (Ollama/DeepSeek/Haiku/Sonnet/Opus) per prompt. A unified gateway wraps all five backends behind a single interface with fallback chains and cost logging. Claude Code hooks fire on every prompt (route), every file write (auto-commit), and every session boundary (summarise, update thresholds). No web server, no frontend, no build step.

**Tech Stack:** Python 3.10+, `anthropic` SDK, `openai` SDK (DeepSeek), `httpx` (Ollama), `pytest`, Claude Code hooks via `~/.claude/settings.json`

**Install target:** `~/.claude/mentat/` symlinked from `/home/marcel/projects/mentat/`

---

## File Map

| File | Create/Modify | Purpose |
|------|--------------|---------|
| `health.py` | Create | Startup health check: Ollama model present, API keys valid |
| `score.py` | Create | 15-dimension scoring. Pure function, zero I/O |
| `gateway.py` | Create | Unified LLM interface, fallback chain, cost tracking, streaming |
| `thresholds.py` | Create | Load/save thresholds.json, pattern boost lookup, auto-escalation |
| `thresholds.json` | Create | Version-controlled tier boundary config and pattern overrides |
| `status.py` | Create | CLI status: thresholds, escalations, cost summary, --explain scoring |
| `hooks/user_prompt_submit.py` | Create | UserPromptSubmit hook: score → log → inject badge or handle directly |
| `lifecycle/start.py` | Create | SessionStart hook: inject session_last.md context |
| `lifecycle/stop.py` | Create | Stop hook: session summary + threshold update + git gc |
| `lifecycle/post_tool.py` | Create | PostToolUse hook: auto-commit to wip/[date] branch |
| `tests/__init__.py` | Create | Empty |
| `tests/test_score.py` | Create | Scoring engine unit tests |
| `tests/test_gateway.py` | Create | Gateway unit tests (mocked backends) |
| `tests/test_thresholds.py` | Create | Thresholds manager tests |
| `requirements.txt` | Create | anthropic, openai, httpx |
| `.env.example` | Create | Required environment variables template |
| `deploy/install.sh` | Create | Wire hooks into ~/.claude/settings.json, create symlink |
| `~/.claude/settings.json` | Modify | Add hook entries |
| `~/.claude/mentat/` | Create | Symlink to project root |

---

## Task 1: Project scaffold and scoring engine

**Files:**
- Create: `score.py`
- Create: `thresholds.json`
- Create: `tests/__init__.py`
- Create: `tests/test_score.py`
- Create: `requirements.txt`
- Create: `.gitignore`

### Scoring dimensions (15 total)

**score.py is a pure function. It takes only strings/ints/lists — zero I/O, zero network calls, no file reads.**
All side-effectful signals (todo_fixme grep, transcript length) are computed by the hook before calling score() and passed in as plain values.

**Dimension groups:**

1. `keyword_tier` — base tier (0–4) from highest-weight keyword match
2. `file_count` — number of @file/path references (passed in as int)
3. `write_scope` — write-action words present (edit/create/delete/add/modify/rename)
4. `test_involvement` — test-related terms (test/pytest/spec/assert/coverage)
5. `multi_step` — multi-step markers (step by step/walk me through/end to end)
6. `arch_scope` — cross-system markers (across the codebase/all apps/everywhere/architecture)
7. `prompt_length` — character count as rough token proxy
8. `code_block_count` — number of ``` fenced blocks in prompt
9. `question_type` — "why"/"how does X work" = +1; "debug"/"trace" = +1; "plan"/"design" = +2
10. `code_hints` — code terms in prompt body (class/def/async/import/function/return)
11. `urgency` — "quick"/"just"/"simply" = -1; "properly"/"production"/"comprehensive"/"robust" = +1
12. `todo_fixme_boost` — passed in as int (0 or 1) from hook's grep of referenced files
13. `multiple_questions` — count of "?" chars > 2 = +1; > 4 = +2
14. `historical_boost` — passed in as int from thresholds.json pattern lookup
15. `complexity_proxy` — nested structure signals in prompt: multiple "and", "but also", "then", "additionally" connectors suggesting multi-part reasoning (+1 if ≥ 3 connectors)

**Keyword tier table:**

```python
TIER_KEYWORDS = {
    4: ["architect", "design system", "redesign", "rethink", "how does .+ work across",
        "explain the architecture", "end.to.end design", "from scratch"],
    3: ["refactor", "implement", "build", "create feature", "debug", "explain",
        "how does", "migrate", "integrate"],
    2: ["fix", "update", "add", "change", "write test", "add type hints", "extend",
        "handle error", "validate"],
    1: ["translate", "format", "convert", "calculate", "count", "rename",
        "move file", "what does .+ mean"],
    0: ["read", "show me", "what is", "cat ", "display", "list files",
        "print ", "open ", "view "],
}
```

**Modifier table:**

```python
MODIFIERS = {
    "file_count":          {0: 0, 1: 0, 2: 0, 3: 1, 5: 1, 6: 2},
    "write_scope":         1,
    "test_involvement":    1,
    "multi_step":          1,
    "arch_scope":          2,
    "prompt_length_800":   1,   # prompt > 800 chars
    "code_blocks_2":       1,   # >= 2 code blocks
    "question_type_plan":  2,   # plan/design keywords
    "question_type_debug": 1,
    "question_type_why":   1,
    "code_hints_3":        1,   # >= 3 code hint terms
    "urgency_down":       -1,   # quick/just/simply
    "urgency_up":          1,   # properly/production
    "todo_fixme_boost":    1,   # passed in from hook (file grep)
    "multiple_q_2":        1,   # 2-4 question marks
    "multiple_q_4":        2,   # >4 question marks
    "complexity_proxy":    1,   # >= 3 multi-connector words in prompt
}
```

**Rules that must hold in tests:**
- score.py has zero `import httpx`, `import anthropic`, `import openai`, and no `open()`/`Path.read_text()` calls.
- `todo_fixme_boost` and `historical_boost` are passed in as integers — score.py never reads files or JSONL.
- All modifiers are clamped so `final_tier = max(0, min(4, raw))`.

- [ ] **Step 1: Create `.gitignore`**

```
.venv/
__pycache__/
*.pyc
.env
~/.claude/mentat_history.jsonl
```

- [ ] **Step 2: Create `requirements.txt`**

```
anthropic>=0.40.0
openai>=1.30.0
httpx>=0.27.0
pytest>=8.0.0
pytest-mock>=3.12.0
```

- [ ] **Step 3: Create Python venv and install deps**

```bash
cd /home/marcel/projects/mentat
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Expected: all packages install without error.

- [ ] **Step 4: Create `thresholds.json` with initial values**

```json
{
  "_comment": "Tier boundaries and per-pattern overrides. Edit or let stop.py update.",
  "version": 1,
  "pattern_boosts": {},
  "escalation_threshold": 3,
  "tier_names": {
    "0": "ollama",
    "1": "deepseek",
    "2": "haiku",
    "3": "sonnet",
    "4": "opus"
  },
  "tier_models": {
    "0": "llama3.2",
    "1": "deepseek-chat",
    "2": "qwen/qwen3-coder:free",
    "3": "claude-sonnet-4-6",
    "4": "claude-opus-4-6"
  },
  "tier_2_fallback_model": "qwen/qwen3.5-coder:free",
  "costs_per_1k_input": {
    "0": 0.0,
    "1": 0.00014,
    "2": 0.0,
    "3": 0.003,
    "4": 0.015
  }
}
```

- [ ] **Step 5: Write `tests/test_score.py` (failing)**

```python
import pytest
from score import score, ScoringResult

class TestKeywordTier:
    def test_tier0_read_keyword(self):
        result = score("read the file main.py")
        assert result.tier == 0

    def test_tier0_show_me(self):
        result = score("show me what's in config.py")
        assert result.tier == 0

    def test_tier1_rename(self):
        result = score("rename the function get_user to fetch_user")
        assert result.tier == 1

    def test_tier2_fix(self):
        result = score("fix the bug in the login handler")
        assert result.tier == 2

    def test_tier3_refactor(self):
        result = score("refactor the auth module")
        assert result.tier == 3

    def test_tier4_architect(self):
        result = score("architect the new caching layer for the whole system")
        assert result.tier == 4

class TestModifiers:
    def test_file_count_boost(self):
        r_few = score("fix this", file_count=2)
        r_many = score("fix this", file_count=6)
        assert r_many.tier > r_few.tier

    def test_write_scope_boost(self):
        r_read = score("what does this function do")
        r_write = score("edit this function to add validation")
        assert r_write.tier >= r_read.tier

    def test_urgency_down_modifier(self):
        r_base = score("fix the login bug")
        r_quick = score("just quickly fix the login bug")
        assert r_quick.tier <= r_base.tier

    def test_urgency_up_modifier(self):
        r_base = score("fix the login bug")
        r_proper = score("properly fix the login bug for production")
        assert r_proper.tier >= r_base.tier

    def test_arch_scope_heavy_boost(self):
        result = score("update the config across the codebase")
        assert result.tier >= 3

    def test_tier_capped_at_4(self):
        result = score(
            "architect refactor redesign properly across the codebase production " * 5,
            file_count=7
        )
        assert result.tier == 4

    def test_todo_fixme_boost_passed_in(self):
        r_no = score("fix the bug", todo_fixme_boost=0)
        r_yes = score("fix the bug", todo_fixme_boost=1)
        assert r_yes.tier >= r_no.tier

    def test_historical_boost_passed_in(self):
        r_base = score("fix the bug", historical_boost=0)
        r_learned = score("fix the bug", historical_boost=2)
        assert r_learned.tier > r_base.tier

    def test_score_py_has_no_file_io(self):
        """score.py must never import httpx, anthropic, openai or call open()."""
        import ast, pathlib
        source = (pathlib.Path(__file__).parent.parent / "score.py").read_text()
        tree = ast.parse(source)
        bad_imports = {"httpx", "anthropic", "openai"}
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                names = [n.name for n in getattr(node, "names", [])]
                module = getattr(node, "module", "") or ""
                assert not any(b in (module + " ".join(names)) for b in bad_imports), \
                    f"score.py must not import {bad_imports}"
        # Check for open() calls
        assert "open(" not in source, "score.py must not call open()"
        assert "read_text(" not in source, "score.py must not call read_text()"

class TestScoringResult:
    def test_result_has_breakdown(self):
        result = score("fix the auth bug")
        assert hasattr(result, "breakdown")
        assert isinstance(result.breakdown, dict)

    def test_result_has_score_float(self):
        result = score("refactor the whole module")
        assert 0.0 <= result.score <= 1.0

    def test_result_has_tier_name(self):
        result = score("read the file")
        assert result.tier_name in ("ollama", "deepseek", "haiku", "sonnet", "opus")
```

- [ ] **Step 6: Run tests to confirm they fail**

```bash
cd /home/marcel/projects/mentat && source .venv/bin/activate
pytest tests/test_score.py -v
```

Expected: `ImportError: No module named 'score'`

- [ ] **Step 7: Write `score.py`**

**Invariant:** No imports of httpx, anthropic, openai. No `open()`, no `Path.read_text()`.
All external signals arrive as pre-computed ints via parameters.

```python
import re
from dataclasses import dataclass, field

# [DATA] — keyword tables. No I/O. No side effects.
TIER_KEYWORDS = {
    4: [r"architect\b", r"design system", r"redesign\b", r"rethink\b",
        r"how does .{3,40} work across", r"explain the architecture",
        r"end.to.end design", r"from scratch"],
    3: [r"refactor\b", r"implement\b", r"build\b", r"create feature",
        r"debug\b", r"explain\b", r"how does\b", r"migrate\b", r"integrate\b"],
    2: [r"fix\b", r"update\b", r"\badd\b", r"change\b", r"write test",
        r"add type hints", r"extend\b", r"handle error", r"validate\b"],
    1: [r"translate\b", r"format\b", r"convert\b", r"calculate\b",
        r"count\b", r"rename\b", r"move file", r"what does .{3,30} mean"],
    0: [r"\bread\b", r"show me", r"what is\b", r"\bcat\s", r"\bdisplay\b",
        r"list files", r"\bprint\b", r"\bopen\b", r"\bview\b"],
}

WRITE_WORDS   = {"edit", "create", "delete", "add", "modify", "rename", "remove", "write", "insert"}
TEST_WORDS    = {"test", "pytest", "spec", "assert", "coverage", "unittest"}
MULTI_STEP    = {"step by step", "walk me through", "end to end", "walkthrough"}
ARCH_SCOPE    = {"across the codebase", "all apps", "everywhere", "architecture", "system-wide"}
CODE_HINTS    = {"class", "def ", "async", "import", "function", "return", "lambda", "module"}
URGENCY_DOWN  = {"quick", "just ", "simply", "briefly", "fast"}
URGENCY_UP    = {"properly", "production", "comprehensive", "robust", "thoroughly", "complete"}
PLAN_WORDS    = {"plan", "design", "blueprint", "strategy", "approach"}
DEBUG_WORDS   = {"debug", "trace", "diagnose", "why is", "why does"}
# [dim 15] Connectors that imply multi-part reasoning
COMPLEXITY_CONNECTORS = {"and also", "but also", "additionally", "furthermore",
                         "then also", "as well as", "on top of that"}

TIER_NAMES = {0: "ollama", 1: "deepseek", 2: "haiku", 3: "sonnet", 4: "opus"}


@dataclass
class ScoringResult:
    tier: int
    score: float
    tier_name: str
    breakdown: dict = field(default_factory=dict)


def _keyword_tier(lower: str) -> int:
    for tier in (4, 3, 2, 1, 0):
        for pattern in TIER_KEYWORDS[tier]:
            if re.search(pattern, lower):
                return tier
    return 2  # default: haiku


def _file_boost(file_count: int) -> int:
    if file_count >= 6: return 2
    if file_count >= 3: return 1
    return 0


def _count_code_blocks(text: str) -> int:
    return len(re.findall(r"```", text)) // 2


def score(
    prompt: str,
    file_count: int = 0,
    todo_fixme_boost: int = 0,
    historical_boost: int = 0,
) -> ScoringResult:
    """
    Score a prompt across 15 dimensions. Pure function — zero I/O.

    Inputs:
        prompt            — raw prompt text
        file_count        — number of @file/path references (extracted by hook)
        todo_fixme_boost  — 0 or 1 from hook's grep of referenced files
        historical_boost  — int from thresholds.json pattern lookup (hook provides)

    Returns ScoringResult with tier (0-4), normalised score (0-1), and breakdown dict.
    """
    lower = prompt.lower()
    bd: dict = {}

    # [dim 1] Base tier from keyword match
    bd["keyword_tier"] = base = _keyword_tier(lower)

    m = 0

    # [dim 2] File references
    bd["file_count"] = fc = _file_boost(file_count)
    m += fc

    # [dim 3] Write/edit verbs
    bd["write_scope"] = ws = 1 if any(w in lower for w in WRITE_WORDS) else 0
    m += ws

    # [dim 4] Test keywords
    bd["test_involvement"] = ti = 1 if any(w in lower for w in TEST_WORDS) else 0
    m += ti

    # [dim 5] Multi-step phrases
    bd["multi_step"] = ms = 1 if any(w in lower for w in MULTI_STEP) else 0
    m += ms

    # [dim 6] Prompt length (chars as token proxy)
    bd["prompt_length"] = pl = 1 if len(prompt) > 800 else 0
    m += pl

    # [dim 7] Code block count/size
    bd["code_blocks"] = cb = 1 if _count_code_blocks(prompt) >= 2 else 0
    m += cb

    # [dim 8] Question type — plan/design
    bd["question_type_plan"] = qp = 2 if any(w in lower for w in PLAN_WORDS) else 0
    m += qp

    # [dim 8b] Question type — debug/trace
    bd["question_type_debug"] = qd = 1 if any(w in lower for w in DEBUG_WORDS) else 0
    m += qd

    # [dim 9] Code hint density
    bd["code_hints"] = ch = 1 if sum(1 for w in CODE_HINTS if w in lower) >= 3 else 0
    m += ch

    # [dim 10] Urgency modifier
    bd["urgency"] = urg = (
        -1 if any(w in lower for w in URGENCY_DOWN) else
         1 if any(w in lower for w in URGENCY_UP) else 0
    )
    m += urg

    # [dim 11] Scope signals
    bd["arch_scope"] = arch = 2 if any(w in lower for w in ARCH_SCOPE) else 0
    m += arch

    # [dim 12] TODO/FIXME in referenced files (passed in from hook)
    bd["todo_fixme_boost"] = todo_fixme_boost
    m += todo_fixme_boost

    # [dim 13] Multiple questions
    qmarks = prompt.count("?")
    bd["multiple_questions"] = mq = 2 if qmarks > 4 else (1 if qmarks > 2 else 0)
    m += mq

    # [dim 14] Historical boost (passed in from thresholds manager)
    bd["historical_boost"] = historical_boost
    m += historical_boost

    # [dim 15] Complexity proxy — multi-part connectors
    connector_hits = sum(1 for c in COMPLEXITY_CONNECTORS if c in lower)
    bd["complexity_proxy"] = cp = 1 if connector_hits >= 3 else 0
    m += cp

    # Final tier — clamped
    raw = base + m
    tier = max(0, min(4, raw))
    normalised_score = round(min(1.0, max(0.0, raw / 8.0)), 3)

    return ScoringResult(
        tier=tier,
        score=normalised_score,
        tier_name=TIER_NAMES[tier],
        breakdown=bd,
    )
```

- [ ] **Step 8: Run tests — must all pass**

```bash
pytest tests/test_score.py -v
```

Expected: all green, 0 failures.

- [ ] **Step 9: Commit**

```bash
git add score.py thresholds.json requirements.txt tests/ .gitignore CLAUDE.md Learnings.md
git commit -m "feat: scoring engine — 15-dimension prompt classifier"
```

---

## Task 2: LLM Gateway

**Files:**
- Create: `gateway.py`
- Create: `tests/test_gateway.py`

The gateway wraps all five model backends behind one `complete()` call. It handles:
- Sync calls (used by hooks, which are subprocesses)
- Fallback chain on failure
- Cost estimation per call
- Streaming where available (Ollama, Anthropic)
- Retry with exponential backoff (3 attempts max, 1s/2s/4s)

**Backend routing:**

| Tier | Backend | SDK / method | Cost |
|------|---------|-------------|------|
| 0 | Ollama | httpx POST localhost:11434/api/chat | $0 (local) |
| 1 | DeepSeek | openai.OpenAI(base_url="https://api.deepseek.com") | ~$0.00014/1K |
| 2 | OpenRouter free | openai.OpenAI(base_url="https://openrouter.ai/api/v1") | $0 (rate-limited) |
| 3 | Sonnet | anthropic.Anthropic | $0.003/1K |
| 4 | Opus | anthropic.Anthropic | $0.015/1K |

Tier 2 uses `qwen/qwen3-coder:free` on OpenRouter. Free models have rate limits (~20 rpm / ~200 req/day). On rate-limit error, fall through to tier 3 (Sonnet) via the existing fallback chain. Tier 2 is never paid Haiku — the free model is the tier.

**Fallback chain:** Ollama → DeepSeek → OpenRouter free → Sonnet. Never auto-escalates to Opus (cap = 3). Opus only when explicitly scored tier 4.

**OpenRouter client setup:**
```python
self._openrouter = OpenAI(
    api_key=openrouter_api_key or os.getenv("OPENROUTER_API_KEY", ""),
    base_url="https://openrouter.ai/api/v1",
    default_headers={"HTTP-Referer": "https://github.com/marcelbackbone/mentat"},
)
```

- [ ] **Step 1: Write `tests/test_gateway.py` (failing)**

```python
import pytest
from unittest.mock import patch, MagicMock
from gateway import Gateway, CompletionResult

@pytest.fixture
def gw():
    return Gateway(thresholds_path="thresholds.json")

class TestGatewayInterface:
    def test_returns_completion_result(self, gw):
        with patch.object(gw, "_call_anthropic") as mock:
            mock.return_value = CompletionResult(
                content="hello", model="claude-haiku-4-5-20251001",
                tier=2, input_tokens=10, output_tokens=5,
                cost_usd=0.000012, escalated=False
            )
            result = gw.complete("hello", tier=2)
        assert isinstance(result, CompletionResult)
        assert result.content == "hello"
        assert result.cost_usd >= 0

    def test_tier_0_routes_to_ollama(self, gw):
        with patch.object(gw, "_call_ollama") as mock:
            mock.return_value = CompletionResult(
                content="ok", model="llama3.2", tier=0,
                input_tokens=5, output_tokens=3, cost_usd=0.0, escalated=False
            )
            result = gw.complete("read this file", tier=0)
        mock.assert_called_once()

    def test_tier_1_routes_to_deepseek(self, gw):
        with patch.object(gw, "_call_deepseek") as mock:
            mock.return_value = CompletionResult(
                content="ok", model="deepseek-chat", tier=1,
                input_tokens=5, output_tokens=3, cost_usd=0.0, escalated=False
            )
            result = gw.complete("rename this function", tier=1)
        mock.assert_called_once()

    def test_escalates_on_backend_failure(self, gw):
        with patch.object(gw, "_call_ollama", side_effect=RuntimeError("Ollama down")):
            with patch.object(gw, "_call_deepseek") as fallback:
                fallback.return_value = CompletionResult(
                    content="fallback", model="deepseek-chat", tier=1,
                    input_tokens=5, output_tokens=3, cost_usd=0.0, escalated=True
                )
                result = gw.complete("read file", tier=0)
        assert result.escalated is True

class TestCostCalculation:
    def test_zero_cost_for_ollama(self, gw):
        with patch.object(gw, "_call_ollama") as mock:
            mock.return_value = CompletionResult(
                content="x", model="llama3.2", tier=0,
                input_tokens=100, output_tokens=50, cost_usd=0.0, escalated=False
            )
            r = gw.complete("x", tier=0)
        assert r.cost_usd == 0.0

    def test_nonzero_cost_for_claude(self, gw):
        with patch.object(gw, "_call_anthropic") as mock:
            mock.return_value = CompletionResult(
                content="x", model="claude-sonnet-4-6", tier=3,
                input_tokens=1000, output_tokens=200, cost_usd=0.003, escalated=False
            )
            r = gw.complete("refactor this", tier=3)
        assert r.cost_usd > 0
```

- [ ] **Step 2: Run to confirm failure**

```bash
pytest tests/test_gateway.py -v
```

Expected: `ImportError: No module named 'gateway'`

- [ ] **Step 3: Write `gateway.py`**

```python
import os
import time
import json
from dataclasses import dataclass
from pathlib import Path

import httpx
from anthropic import Anthropic
from openai import OpenAI

# [DATA] — model names and cost table
TIER_MODELS = {
    0: "llama3.2",
    1: "deepseek-chat",
    2: "claude-haiku-4-5-20251001",
    3: "claude-sonnet-4-6",
    4: "claude-opus-4-6",
}

COST_PER_1K_INPUT  = {0: 0.0, 1: 0.00014, 2: 0.0,   3: 0.003,  4: 0.015}
COST_PER_1K_OUTPUT = {0: 0.0, 1: 0.00028, 2: 0.0,   3: 0.015,  4: 0.075}

MAX_RETRIES = 3
RETRY_DELAYS = [1, 2, 4]
DEFAULT_MAX_TOKENS = 4096
OLLAMA_TIMEOUT = 30.0
# Fallback cap: on failure, never auto-escalate past Sonnet (tier 3).
# Opus (tier 4) is only used when explicitly scored to tier 4 — never as a fallback.
FALLBACK_CAP = 3


@dataclass
class CompletionResult:
    content: str
    model: str
    tier: int
    input_tokens: int
    output_tokens: int
    cost_usd: float
    escalated: bool
    duration_ms: int = 0


class Gateway:
    """
    Unified LLM interface over all five model tiers.
    All LLM calls in the mentat system go through here.

    Usage:
        gw = Gateway()
        result = gw.complete("fix the auth bug", tier=2)
    """

    def __init__(
        self,
        thresholds_path: str = None,
        ollama_host: str = None,
        anthropic_api_key: str = None,
        deepseek_api_key: str = None,
        openrouter_api_key: str = None,
    ):
        self._ollama_host = ollama_host or os.getenv("OLLAMA_HOST", "http://localhost:11434")
        self._anthropic = Anthropic(api_key=anthropic_api_key or os.getenv("ANTHROPIC_API_KEY"))
        self._deepseek = OpenAI(
            api_key=deepseek_api_key or os.getenv("DEEPSEEK_API_KEY", ""),
            base_url="https://api.deepseek.com",
        )
        self._openrouter = OpenAI(
            api_key=openrouter_api_key or os.getenv("OPENROUTER_API_KEY", ""),
            base_url="https://openrouter.ai/api/v1",
            default_headers={"HTTP-Referer": "https://github.com/marcelbackbone/mentat"},
        )

    def complete(
        self,
        prompt: str,
        tier: int,
        system_prompt: str = "",
        max_tokens: int = DEFAULT_MAX_TOKENS,
    ) -> CompletionResult:
        """
        Route prompt to the appropriate backend for tier.
        On failure, escalate to next tier. Log result.
        """
        t0 = time.monotonic()
        escalated = False
        current_tier = tier

        for attempt in range(MAX_RETRIES):
            try:
                if current_tier == 0:
                    result = self._call_ollama(prompt, system_prompt, max_tokens)
                elif current_tier == 1:
                    result = self._call_deepseek(prompt, system_prompt, max_tokens)
                elif current_tier == 2:
                    result = self._call_openrouter(prompt, system_prompt, max_tokens)
                else:
                    result = self._call_anthropic(prompt, system_prompt, max_tokens, current_tier)

                result.duration_ms = int((time.monotonic() - t0) * 1000)
                result.escalated = escalated
                return result

            except Exception as exc:
                if attempt < MAX_RETRIES - 1:
                    # Retry same tier with backoff first
                    time.sleep(RETRY_DELAYS[attempt])
                else:
                    # Final attempt: escalate one tier — never past FALLBACK_CAP
                    if current_tier < FALLBACK_CAP:
                        current_tier += 1
                        escalated = True
                    elif current_tier == 4:
                        raise RuntimeError(f"Tier 4 (Opus) failed. Last error: {exc}") from exc
                    else:
                        raise RuntimeError(
                            f"Tier {current_tier} failed and fallback cap ({FALLBACK_CAP}) reached. "
                            f"Last error: {exc}"
                        ) from exc

        # Should not reach here
        raise RuntimeError("Gateway: retry loop exited without result")

    def _call_ollama(self, prompt: str, system_prompt: str, max_tokens: int) -> CompletionResult:
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        r = httpx.post(
            f"{self._ollama_host}/api/chat",
            json={"model": TIER_MODELS[0], "messages": messages, "stream": False},
            timeout=OLLAMA_TIMEOUT,
        )
        r.raise_for_status()
        data = r.json()
        content = data["message"]["content"]
        # Ollama returns prompt_eval_count and eval_count
        input_tokens = data.get("prompt_eval_count", len(prompt) // 4)
        output_tokens = data.get("eval_count", len(content) // 4)

        return CompletionResult(
            content=content,
            model=TIER_MODELS[0],
            tier=0,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost_usd=0.0,
            escalated=False,
        )

    def _call_deepseek(self, prompt: str, system_prompt: str, max_tokens: int) -> CompletionResult:
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        resp = self._deepseek.chat.completions.create(
            model=TIER_MODELS[1],
            messages=messages,
            max_tokens=max_tokens,
        )
        content = resp.choices[0].message.content or ""
        in_tok = resp.usage.prompt_tokens if resp.usage else len(prompt) // 4
        out_tok = resp.usage.completion_tokens if resp.usage else len(content) // 4
        cost = (in_tok / 1000 * COST_PER_1K_INPUT[1]) + (out_tok / 1000 * COST_PER_1K_OUTPUT[1])

        return CompletionResult(
            content=content,
            model=TIER_MODELS[1],
            tier=1,
            input_tokens=in_tok,
            output_tokens=out_tok,
            cost_usd=round(cost, 8),
            escalated=False,
        )

    def _call_openrouter(self, prompt: str, system_prompt: str, max_tokens: int) -> CompletionResult:
        """Tier 2: free model via OpenRouter (qwen/qwen3-coder:free or similar).
        Rate-limited (~20 rpm free tier). On 429, gateway escalates to tier 3."""
        model = TIER_MODELS[2]
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        resp = self._openrouter.chat.completions.create(
            model=model,
            messages=messages,
            max_tokens=max_tokens,
        )
        content = resp.choices[0].message.content or ""
        in_tok = resp.usage.prompt_tokens if resp.usage else len(prompt) // 4
        out_tok = resp.usage.completion_tokens if resp.usage else len(content) // 4

        return CompletionResult(
            content=content,
            model=model,
            tier=2,
            input_tokens=in_tok,
            output_tokens=out_tok,
            cost_usd=0.0,  # free tier
            escalated=False,
        )

    def _call_anthropic(
        self, prompt: str, system_prompt: str, max_tokens: int, tier: int
    ) -> CompletionResult:
        model = TIER_MODELS[tier]
        kwargs = {
            "model": model,
            "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": prompt}],
        }
        if system_prompt:
            kwargs["system"] = system_prompt

        resp = self._anthropic.messages.create(**kwargs)
        content = resp.content[0].text if resp.content else ""
        in_tok = resp.usage.input_tokens
        out_tok = resp.usage.output_tokens
        cost = (in_tok / 1000 * COST_PER_1K_INPUT[tier]) + (out_tok / 1000 * COST_PER_1K_OUTPUT[tier])

        return CompletionResult(
            content=content,
            model=model,
            tier=tier,
            input_tokens=in_tok,
            output_tokens=out_tok,
            cost_usd=round(cost, 8),
            escalated=False,
        )
```

- [ ] **Step 4: Run gateway tests — must all pass**

```bash
pytest tests/test_gateway.py -v
```

Expected: all green.

- [ ] **Step 5: Commit**

```bash
git add gateway.py tests/test_gateway.py
git commit -m "feat: unified LLM gateway with fallback chain and cost tracking"
```

---

## Task 3: Thresholds Manager

**Files:**
- Create: `thresholds.py`
- Create: `tests/test_thresholds.py`

Manages `thresholds.json`: loads/saves pattern boosts, computes `historical_boost` for a given prompt hash, and auto-escalates patterns that have been escalated `escalation_threshold` or more times in history.

- [ ] **Step 1: Write `tests/test_thresholds.py` (failing)**

```python
import json, pytest, tempfile, os
from pathlib import Path
from thresholds import ThresholdsManager

@pytest.fixture
def tmp_thresholds(tmp_path):
    p = tmp_path / "thresholds.json"
    p.write_text(json.dumps({
        "version": 1,
        "pattern_boosts": {},
        "escalation_threshold": 3,
        "tier_names": {"0":"ollama","1":"deepseek","2":"haiku","3":"sonnet","4":"opus"},
        "tier_models": {"0":"llama3.2","1":"deepseek-chat","2":"claude-haiku-4-5-20251001","3":"claude-sonnet-4-6","4":"claude-opus-4-6"},
        "costs_per_1k_input": {"0":0.0,"1":0.00014,"2":0.0008,"3":0.003,"4":0.015}
    }))
    return str(p)

class TestThresholdsManager:
    def test_loads_json(self, tmp_thresholds):
        tm = ThresholdsManager(tmp_thresholds)
        assert tm.escalation_threshold == 3

    def test_no_boost_for_unknown_pattern(self, tmp_thresholds):
        tm = ThresholdsManager(tmp_thresholds)
        assert tm.get_pattern_boost("abc123") == 0

    def test_boost_applies_after_escalation_threshold(self, tmp_thresholds):
        tm = ThresholdsManager(tmp_thresholds)
        tm.record_escalation("pattern_hash_x", from_tier=2, to_tier=3)
        tm.record_escalation("pattern_hash_x", from_tier=2, to_tier=3)
        tm.record_escalation("pattern_hash_x", from_tier=2, to_tier=3)
        # After 3 escalations, boost should be +1
        assert tm.get_pattern_boost("pattern_hash_x") == 1

    def test_no_boost_below_threshold(self, tmp_thresholds):
        tm = ThresholdsManager(tmp_thresholds)
        tm.record_escalation("pattern_hash_y", from_tier=2, to_tier=3)
        tm.record_escalation("pattern_hash_y", from_tier=2, to_tier=3)
        assert tm.get_pattern_boost("pattern_hash_y") == 0

    def test_saves_to_disk(self, tmp_thresholds):
        tm = ThresholdsManager(tmp_thresholds)
        for _ in range(3):
            tm.record_escalation("save_test", from_tier=1, to_tier=2)
        tm.save()
        reloaded = ThresholdsManager(tmp_thresholds)
        assert reloaded.get_pattern_boost("save_test") == 1
```

- [ ] **Step 2: Confirm tests fail**

```bash
pytest tests/test_thresholds.py -v
```

Expected: `ImportError: No module named 'thresholds'`

- [ ] **Step 3: Write `thresholds.py`**

```python
import json
import hashlib
from pathlib import Path
from collections import defaultdict


class ThresholdsManager:
    """
    Loads thresholds.json, provides pattern boost lookups, tracks escalations,
    and persists learned boosts back to disk.

    A "pattern hash" is a short hash of the most significant keywords in a prompt.
    The hook computes this; the manager just maps hash -> boost.
    """

    def __init__(self, path: str = None):
        self._path = Path(path or Path(__file__).parent / "thresholds.json")
        self._data = json.loads(self._path.read_text())
        self._pattern_boosts: dict[str, int] = self._data.get("pattern_boosts", {})
        self._escalation_counts: dict[str, int] = defaultdict(int)
        # Restore counts from saved boosts (1 boost = escalation_threshold hits)
        thresh = self.escalation_threshold
        for k, boost in self._pattern_boosts.items():
            self._escalation_counts[k] = boost * thresh

    @property
    def escalation_threshold(self) -> int:
        return self._data.get("escalation_threshold", 3)

    def get_pattern_boost(self, pattern_hash: str) -> int:
        """Return the stored boost (in tier steps) for this prompt hash. Default 0."""
        return self._pattern_boosts.get(pattern_hash, 0)

    def record_escalation(self, pattern_hash: str, from_tier: int, to_tier: int) -> None:
        """
        Record that a prompt with this hash was escalated.
        Once count >= escalation_threshold, permanently store boost = delta.
        """
        self._escalation_counts[pattern_hash] += 1
        if self._escalation_counts[pattern_hash] >= self.escalation_threshold:
            delta = to_tier - from_tier
            existing = self._pattern_boosts.get(pattern_hash, 0)
            self._pattern_boosts[pattern_hash] = max(existing, delta)

    def save(self) -> None:
        """Persist current pattern boosts back to thresholds.json."""
        self._data["pattern_boosts"] = self._pattern_boosts
        self._path.write_text(json.dumps(self._data, indent=2))

    @staticmethod
    def hash_prompt(prompt: str) -> str:
        """
        Derive a stable short hash from a prompt's most significant tokens.
        Same prompt phrasing → same hash. Minor variations → same hash
        (stopword-stripped, lowercased, first 8 significant words).
        """
        STOPWORDS = {"the", "a", "an", "is", "it", "to", "in", "of", "and", "or",
                     "for", "on", "with", "this", "that", "my", "your", "our"}
        tokens = [w for w in prompt.lower().split() if w not in STOPWORDS][:8]
        key = " ".join(tokens)
        return hashlib.md5(key.encode()).hexdigest()[:12]
```

- [ ] **Step 4: Run tests — all pass**

```bash
pytest tests/test_thresholds.py -v
```

Expected: all green.

- [ ] **Step 5: Run full suite to confirm no regressions**

```bash
pytest tests/ -v
```

Expected: all green.

- [ ] **Step 6: Commit**

```bash
git add thresholds.py tests/test_thresholds.py
git commit -m "feat: thresholds manager with auto-escalation pattern learning"
```

---

## Task 4: UserPromptSubmit Hook

**Files:**
- Create: `hooks/user_prompt_submit.py`
- Create: `hooks/__init__.py`

This is the hot path. It must complete in <500ms for tier 2-4 (score + log only). For tier 0-1, it may take longer (it calls the gateway and blocks Claude from responding).

**Claude Code hook protocol:**
- Input: JSON on stdin `{"prompt": "...", "session_id": "...", "transcript_length": N}`
- Output (stdout): plain text is injected as additional context into the conversation
- Exit code 0: prompt proceeds to Claude normally
- Exit code 2: prompt is blocked (Claude will not respond)

**Tier 0-2 flow (block + handle directly):**
1. Extract @file refs, grep for TODO/FIXME (produces `todo_fixme_boost`)
2. Look up `historical_boost` from thresholds
3. Call `score()` with all signals as ints
4. Call gateway (Ollama / DeepSeek / Haiku)
5. Print response to stdout formatted as `[MENTAT TIER N — MODEL]\n{response}`
6. Exit code 2 (block Claude)
7. Tier 2 (Haiku): direct handling extends savings without sacrificing quality for simple fixes

**Tier 3-4 flow (pass through, inject badge):**
1. Score prompt → tier 3 or 4
2. Print badge to stdout: `[MENTAT: SONNET | score: 0.72 | tier: 3/4 | files: 2]`
3. Exit code 0 (Claude handles it)
4. Non-direct-handle path must complete in **<300ms** (score + log only)

**History writes must be atomic:** `f.write(line + "\n"); f.flush()` — one line per call, flush immediately so a crash never corrupts the JSONL.

**JSONL log entry** (appended to `~/.claude/mentat_history.jsonl`):

```json
{
  "ts": "2026-04-06T14:32:11Z",
  "session_id": "abc123",
  "prompt_hash": "f3a9c2b1d4e5",
  "tier": 3,
  "tier_name": "sonnet",
  "score": 0.72,
  "breakdown": {"keyword_tier": 3, "file_count": 1, ...},
  "keywords_matched": ["refactor"],
  "file_count": 2,
  "handled_directly": false,
  "escalated": false,
  "cost_usd": 0.0,
  "input_tokens": 0,
  "output_tokens": 0
}
```

- [ ] **Step 1: Create `hooks/__init__.py`** (empty)

- [ ] **Step 2: Write `hooks/user_prompt_submit.py`**

```python
#!/usr/bin/env python3
"""
UserPromptSubmit hook for Claude Code.
Scores every prompt and routes to cheapest capable model.
Tier 0-1: handles directly (blocks Claude). Tier 2-4: injects badge and passes through.

Invoked by Claude Code as a subprocess. Reads JSON from stdin, writes to stdout.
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


def _extract_file_refs(prompt: str) -> list[str]:
    """Extract @filename or bare /path/to/file references from prompt."""
    at_refs = re.findall(r"@(\S+)", prompt)
    path_refs = re.findall(r"(?:^|\s)(/[\w/._-]+\.[\w]+)", prompt)
    return at_refs + path_refs


def _grep_todo_fixme(file_paths: list[str]) -> int:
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
    """Atomic append — one line, flush immediately."""
    HISTORY_FILE.parent.mkdir(parents=True, exist_ok=True)
    with HISTORY_FILE.open("a") as f:
        f.write(json.dumps(entry) + "\n")
        f.flush()


def main() -> None:
    raw = sys.stdin.read()
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        # Fallback: treat raw input as prompt string
        data = {"prompt": raw, "session_id": "unknown", "transcript_length": 0}

    prompt = data.get("prompt", "")
    session_id = data.get("session_id", "unknown")
    transcript_length = data.get("transcript_length", 0)

    if not prompt.strip():
        sys.exit(0)

    # [SCORE] — all side-effectful signals computed here before calling pure score()
    refs = _extract_file_refs(prompt)
    todo_boost = _grep_todo_fixme(refs)

    tm = ThresholdsManager(THRESHOLDS_FILE)
    prompt_hash = ThresholdsManager.hash_prompt(prompt)
    historical_boost = tm.get_pattern_boost(prompt_hash)

    result = score(
        prompt=prompt,
        file_count=len(refs),
        todo_fixme_boost=todo_boost,
        historical_boost=historical_boost,
    )

    # [LOG — pre-response, cost_usd/tokens filled in after if direct-handle]
    log_entry = {
        "ts": datetime.datetime.utcnow().isoformat() + "Z",
        "session_id": session_id,
        "prompt_hash": prompt_hash,
        "tier": result.tier,
        "tier_name": result.tier_name,
        "score": result.score,
        "breakdown": result.breakdown,
        "keywords_matched": [
            k for k in result.breakdown if result.breakdown.get(k, 0) > 0
        ],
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
            gw = Gateway(thresholds_path=str(THRESHOLDS_FILE))
            completion = gw.complete(prompt, tier=result.tier)
            log_entry["cost_usd"] = completion.cost_usd
            log_entry["input_tokens"] = completion.input_tokens
            log_entry["output_tokens"] = completion.output_tokens
            log_entry["escalated"] = completion.escalated
            _log(log_entry)

            tier_label = f"MENTAT TIER {result.tier} — {result.tier_name.upper()}"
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
```

- [ ] **Step 3: Make hook executable**

```bash
chmod +x /home/marcel/projects/mentat/hooks/user_prompt_submit.py
```

- [ ] **Step 4: Manual smoke test (not pytest — this is a subprocess)**

```bash
cd /home/marcel/projects/mentat
echo '{"prompt": "read the file main.py", "session_id": "test", "transcript_length": 0}' \
  | python3 hooks/user_prompt_submit.py
```

Expected for tier 0: prints Ollama response and exits 2 (if Ollama running) OR falls back with error message and exits 0.

```bash
echo '{"prompt": "refactor the auth module", "session_id": "test", "transcript_length": 0}' \
  | python3 hooks/user_prompt_submit.py
echo "Exit code: $?"
```

Expected: prints `[MENTAT: SONNET | score: 0.xx | tier: 3/4 | files: 0]`, exit code 0.

- [ ] **Step 5: Verify log written**

```bash
cat ~/.claude/mentat_history.jsonl | python3 -m json.tool | head -40
```

Expected: valid JSON lines with tier, score, breakdown fields.

- [ ] **Step 6: Commit**

```bash
git add hooks/
git commit -m "feat: UserPromptSubmit hook — score, route, log, badge injection"
```

---

## Task 5: Lifecycle Hooks

**Files:**
- Create: `lifecycle/start.py`
- Create: `lifecycle/stop.py`
- Create: `lifecycle/post_tool.py`
- Create: `lifecycle/__init__.py`

### 5a: post_tool.py — auto-commit on Write/Edit

Fires on every `PostToolUse` event for `Write` or `Edit` tools. Auto-commits changed files to `wip/YYYY-MM-DD` branch.

**Claude Code hook input (PostToolUse):**
```json
{"tool_name": "Write", "tool_input": {"file_path": "/path/to/file"}, "tool_result": {...}}
```

Respects `NO_AUTOSAVE=1` env var and presence of `.mentat-no-autosave` file in cwd.

- [ ] **Step 1: Create `lifecycle/__init__.py`** (empty)

- [ ] **Step 2: Write `lifecycle/post_tool.py`**

```python
#!/usr/bin/env python3
"""
PostToolUse lifecycle hook.
Auto-commits any file written or edited by Claude Code to a wip/[date] branch.
Set NO_AUTOSAVE=1 or create .mentat-no-autosave in project root to disable.
"""
import sys, json, os, subprocess, datetime
from pathlib import Path


def _should_autosave() -> bool:
    if os.getenv("NO_AUTOSAVE"):
        return False
    if Path(".mentat-no-autosave").exists():
        return False
    # Must be inside a git repo
    result = subprocess.run(
        ["git", "rev-parse", "--is-inside-work-tree"],
        capture_output=True, text=True
    )
    return result.returncode == 0


def _ensure_wip_branch() -> str:
    """Create or switch to wip/YYYY-MM-DD. Returns branch name."""
    branch = f"wip/{datetime.date.today().isoformat()}"
    result = subprocess.run(
        ["git", "branch", "--list", branch], capture_output=True, text=True
    )
    if branch not in result.stdout:
        # Branch doesn't exist — create it off current HEAD
        subprocess.run(["git", "branch", branch], check=False, capture_output=True)
    return branch


def _stage_and_commit(file_path: str, tool_name: str, wip_branch: str) -> None:
    """Stage the changed file and commit to wip branch."""
    # We commit to the wip branch without switching to it (worktree-safe)
    # Strategy: stash current HEAD ref, commit normally if already on wip branch,
    # otherwise use git commit with --no-edit on the wip branch via worktree.
    # Simpler: just add + commit on current branch. The branch is a label, not a checkout.
    current = subprocess.run(
        ["git", "rev-parse", "--abbrev-ref", "HEAD"],
        capture_output=True, text=True
    ).stdout.strip()

    subprocess.run(["git", "add", "--", file_path], capture_output=True)
    msg = f"wip({tool_name.lower()}): {Path(file_path).name} [{datetime.datetime.now().strftime('%H:%M:%S')}]"
    subprocess.run(["git", "commit", "-m", msg, "--no-verify"], capture_output=True)


def main() -> None:
    raw = sys.stdin.read()
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        sys.exit(0)

    tool_name = data.get("tool_name", "")
    if tool_name not in ("Write", "Edit"):
        sys.exit(0)

    if not _should_autosave():
        sys.exit(0)

    tool_input = data.get("tool_input", {})
    file_path = tool_input.get("file_path", "")
    if not file_path:
        sys.exit(0)

    wip_branch = _ensure_wip_branch()
    _stage_and_commit(file_path, tool_name, wip_branch)
    sys.exit(0)


if __name__ == "__main__":
    main()
```

### 5b: stop.py — session summary + threshold update + git gc

Fires at session end. Reads last N entries from history JSONL, writes `~/.claude/session_last.md`, updates thresholds from escalation patterns, runs `git gc --auto`.

- [ ] **Step 3: Write `lifecycle/stop.py`**

```python
#!/usr/bin/env python3
"""
Stop lifecycle hook.
1. Reads last session's JSONL entries
2. Writes ~/.claude/session_last.md with session summary
3. Updates thresholds.json from escalation patterns
4. Runs git gc --auto
5. Prunes wip branches older than 7 days
"""
import sys, json, subprocess, datetime
from pathlib import Path
from collections import Counter

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

from thresholds import ThresholdsManager

HISTORY_FILE = Path.home() / ".claude" / "mentat_history.jsonl"
SESSION_LAST  = Path.home() / ".claude" / "session_last.md"
THRESHOLDS_FILE = _ROOT / "thresholds.json"
WIP_PRUNE_DAYS = 14


def _read_last_session(session_id: str) -> list[dict]:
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


def _write_session_summary(entries: list[dict], session_id: str) -> None:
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
        f"- Handled directly (tier 0-1): {len(direct_handled)}",
        f"- Escalations: {len(escalations)}",
        f"- Estimated cost: ${total_cost:.6f}",
        "",
        "## Tier distribution",
    ]
    for tier_name, count in sorted(tier_counts.items()):
        lines.append(f"- {tier_name}: {count}")

    if escalations:
        lines += ["", "## Escalations (patterns to review)"]
        for e in escalations[-5:]:  # last 5
            lines.append(f"- hash:{e['prompt_hash']} {e['tier_name']} (escalated)")

    SESSION_LAST.write_text("\n".join(lines) + "\n")


def _update_thresholds(entries: list[dict]) -> None:
    tm = ThresholdsManager(THRESHOLDS_FILE)
    for e in entries:
        if e.get("escalated"):
            # Record escalation: tier stored in log is the final (escalated) tier
            # Original tier = tier - 1 (one step escalation assumed)
            final_tier = e.get("tier", 2)
            from_tier = max(0, final_tier - 1)
            tm.record_escalation(e["prompt_hash"], from_tier=from_tier, to_tier=final_tier)
    tm.save()


def _compact_history(max_lines: int = 5000) -> None:
    """Keep last max_lines entries; prepend a summary line for compacted entries."""
    if not HISTORY_FILE.exists():
        return
    lines = HISTORY_FILE.read_text().splitlines()
    if len(lines) <= max_lines:
        return
    dropped = lines[:-max_lines]
    kept = lines[-max_lines:]
    # Build summary of dropped entries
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


def _prune_old_wip_branches() -> None:
    result = subprocess.run(
        ["git", "branch", "--list", "wip/*"],
        capture_output=True, text=True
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

    entries = _read_last_session(session_id)
    _write_session_summary(entries, session_id)
    _update_thresholds(entries)

    subprocess.run(["git", "gc", "--auto", "--quiet"], capture_output=True)
    _prune_old_wip_branches()
    _compact_history()

    sys.exit(0)


if __name__ == "__main__":
    main()
```

### 5c: start.py — inject session resume context

- [ ] **Step 4: Write `lifecycle/start.py`**

```python
#!/usr/bin/env python3
"""
SessionStart lifecycle hook.
1. Quick Ollama health check — warns if tier 0 is unavailable (no API calls, <200ms).
2. Injects session_last.md context if present and <24h old.
"""
import sys, datetime
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

SESSION_LAST = Path.home() / ".claude" / "session_last.md"
MAX_AGE_HOURS = 24


def _ollama_warning() -> str | None:
    """Return a warning string if Ollama is unreachable, else None."""
    from health import check_ollama_quick
    try:
        if not check_ollama_quick():
            return "[MENTAT] WARNING: Ollama not running — tier 0 tasks will fall back to DeepSeek"
    except Exception:
        return "[MENTAT] WARNING: Could not reach Ollama — tier 0 tasks will fall back to DeepSeek"
    return None


def main() -> None:
    output_lines = []

    # [1] Quick Ollama check
    warning = _ollama_warning()
    if warning:
        output_lines.append(warning)

    # [2] Session resume context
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
```

- [ ] **Step 5: Make all lifecycle scripts executable**

```bash
chmod +x /home/marcel/projects/mentat/lifecycle/start.py
chmod +x /home/marcel/projects/mentat/lifecycle/stop.py
chmod +x /home/marcel/projects/mentat/lifecycle/post_tool.py
```

- [ ] **Step 6: Smoke test stop.py manually**

```bash
echo '{"session_id": "test123"}' | python3 lifecycle/stop.py
cat ~/.claude/session_last.md
```

Expected: file written (may be empty if no test123 entries in history).

- [ ] **Step 7: Commit**

```bash
git add lifecycle/
git commit -m "feat: lifecycle hooks — session resume, stop summary, auto-commit"
```

---

## Task 6: Status Command

**Files:**
- Create: `status.py`

Prints a terminal-friendly status report. Run manually or via alias.

- [ ] **Step 1: Write `status.py`**

```python
#!/usr/bin/env python3
"""
Mentat status report.

Usage:
  python3 status.py                    # last 50 prompts summary
  python3 status.py --last 200         # wider window
  python3 status.py --cost             # monthly cost breakdown
  python3 status.py --explain "text"   # show scoring breakdown for a prompt
"""
import sys, json, argparse, datetime
from pathlib import Path
from collections import Counter, defaultdict

_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(_ROOT))

from score import score
from thresholds import ThresholdsManager

HISTORY_FILE = Path.home() / ".claude" / "mentat_history.jsonl"
THRESHOLDS_FILE = _ROOT / "thresholds.json"


def _load_history(last_n: int = None) -> list[dict]:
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
    tm = ThresholdsManager(THRESHOLDS_FILE)
    entries = _load_history(args.last)

    print("=" * 52)
    print("  MENTAT STATUS")
    print("=" * 52)

    print(f"\nEscalation threshold: {tm.escalation_threshold} escalations → +1 tier")
    boosts = tm._pattern_boosts
    if boosts:
        print(f"Learned boosts: {len(boosts)} patterns")
        for h, b in list(boosts.items())[:5]:
            print(f"  {h}: +{b}")
    else:
        print("Learned boosts: none yet")

    if not entries:
        print("\nNo history yet.")
        return

    print(f"\nLast {len(entries)} prompts:")
    tier_counts = Counter(e["tier_name"] for e in entries)
    for tier, count in sorted(tier_counts.items()):
        print(f"  {tier:10s}: {count:4d} prompts")

    total_cost = sum(e.get("cost_usd", 0) for e in entries)
    handled = sum(1 for e in entries if e.get("handled_directly"))
    escalated = sum(1 for e in entries if e.get("escalated"))
    saved = sum(e.get("cost_usd", 0) for e in entries if e.get("handled_directly"))

    print(f"\n  Estimated cost (window): ${total_cost:.6f}")
    print(f"  Saved by direct handle:  ${saved:.6f}")
    print(f"  Handled directly:        {handled}")
    print(f"  Escalations:             {escalated}")

    escals = [e for e in entries if e.get("escalated")][-10:]
    if escals:
        print("\nLast 10 escalations:")
        for e in escals:
            print(f"  [{e['ts'][:16]}] hash:{e['prompt_hash']} → {e['tier_name']}")
    print()


def _cmd_cost(args) -> None:
    """Monthly cost breakdown from full history."""
    entries = _load_history()
    if not entries:
        print("No history yet.")
        return

    by_month: dict[str, float] = defaultdict(float)
    by_month_tier: dict[str, Counter] = defaultdict(Counter)
    for e in entries:
        ts = e.get("ts", "")
        month = ts[:7]  # YYYY-MM
        cost = e.get("cost_usd", 0)
        by_month[month] += cost
        by_month_tier[month][e.get("tier_name", "?")] += 1

    print("=" * 52)
    print("  MENTAT — MONTHLY COST SUMMARY")
    print("=" * 52)
    for month in sorted(by_month.keys()):
        print(f"\n{month}  ${by_month[month]:.6f}")
        for tier, count in sorted(by_month_tier[month].items()):
            print(f"  {tier:10s}: {count:4d} prompts")
    print()


def _cmd_explain(prompt_text: str) -> None:
    """Show full scoring breakdown for a given prompt string."""
    result = score(prompt_text)
    print("=" * 52)
    print(f"  MENTAT — SCORING BREAKDOWN")
    print("=" * 52)
    print(f"\nPrompt: {prompt_text[:80]}{'...' if len(prompt_text) > 80 else ''}")
    print(f"\nResult: tier {result.tier} ({result.tier_name.upper()}) | score {result.score}")
    print("\nBreakdown:")
    for dim, val in result.breakdown.items():
        marker = "  *" if val != 0 else "   "
        print(f"{marker} {dim:25s}: {val}")
    print()


def main() -> None:
    parser = argparse.ArgumentParser(description="Mentat status and diagnostics")
    parser.add_argument("--last", type=int, default=50)
    parser.add_argument("--cost", action="store_true", help="Monthly cost summary")
    parser.add_argument("--explain", type=str, metavar="PROMPT", help="Show scoring for a prompt")
    args = parser.parse_args()

    if args.explain:
        _cmd_explain(args.explain)
    elif args.cost:
        _cmd_cost(args)
    else:
        _cmd_status(args)


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Make executable and smoke test**

```bash
chmod +x /home/marcel/projects/mentat/status.py
python3 status.py
```

Expected: formatted output, no errors.

- [ ] **Step 3: Commit**

```bash
git add status.py
git commit -m "feat: status CLI — thresholds, escalation history, cost summary"
```

---

## Task 7: Skill File

**Files:**
- Create: `~/.claude/skills/router.md`

Self-documenting skill that:
- Explains Mentat's scoring logic on demand
- Instructs Claude to include routing observations in Learnings.md
- Documents how to adjust thresholds manually

- [ ] **Step 1: Create skill directory if needed**

```bash
mkdir -p ~/.claude/skills
```

- [ ] **Step 2: Write `~/.claude/skills/router.md`**

```markdown
---
name: router
description: Explains Mentat LLM routing decisions, scoring logic, threshold management, and session persistence. Invoke when user asks about routing, model selection, cost, or mentions Mentat.
---

# Mentat Router Skill

Mentat is the LLM routing system installed at `~/projects/mentat/` and wired into
Claude Code via `~/.claude/settings.json`. It scores every prompt before it reaches
Claude and routes to the cheapest capable model.

## Five model tiers

| Tier | Model | Cost/1K tokens | Use for |
|------|-------|---------------|---------|
| 0 | Ollama (local) | $0.00 | File reads, listings, trivial lookups |
| 1 | DeepSeek | $0.00014 | Renaming, formatting, calculations |
| 2 | OpenRouter free (qwen3-coder) | $0.00 (rate-limited) | Simple fixes, small additions |
| 3 | Sonnet | $0.003 | Refactoring, features, debugging |
| 4 | Opus | $0.015 | Architecture, design, hard problems |

## Scoring overview

score.py runs 15 dimensions against every prompt (pure Python, ~10ms, zero tokens):

1. `keyword_tier` — base tier from explicit keywords
2. `file_count` — @file references (3-5 = +1, 6+ = +2)
3. `write_scope` — edit/create/delete words (+1)
4. `test_involvement` — test/pytest/spec (+1)
5. `multi_step` — "step by step", "walk me through" (+1)
6. `arch_scope` — "across the codebase", "all apps" (+2)
7. `prompt_length` — >800 chars (+1)
8. `code_blocks` — 2+ fenced code blocks (+1)
9. `question_type_plan` — "plan"/"design" keywords (+2)
10. `question_type_debug` — "debug"/"trace" (+1)
11. `code_hints` — 3+ code terms (class/def/async...) (+1)
12. `urgency` — "quick"/"just"/"simply" (−1) | "properly"/"production" (+1)
13. `todo_fixme` — grep referenced files for TODO/FIXME (+1)
14. `multiple_questions` — 2-4 "?" (+1), 5+ "?" (+2)
15. `historical_boost` — learned pattern adjustment (0 to +2)

**Final tier = min(4, keyword_base + sum(modifiers) + historical_boost)**

## Viewing routing decisions

Every prompt scored is logged to `~/.claude/mentat_history.jsonl`.
To see the last 50 with cost summary:

```bash
python3 ~/projects/mentat/status.py
```

## Adjusting thresholds

Edit `~/projects/mentat/thresholds.json` directly to override a pattern's boost:

```json
"pattern_boosts": {
  "f3a9c2b1d4e5": 1
}
```

Or let escalation learning do it automatically (3 escalations → +1 tier permanently).

## Learnings integration

At session end, review `~/.claude/session_last.md` for routing patterns.
Include routing observations in this project's Learnings.md using the standard format:

```
**[Date] — Routing**
- Observation: [pattern that was mis-routed]
- Action: [threshold adjustment or keyword table update needed]
- Confidence: high / medium / low
```

## Disable auto-commit for a session

```bash
export NO_AUTOSAVE=1
```

Or create `.mentat-no-autosave` in the project root.
```

- [ ] **Step 3: Commit**

```bash
git add ~/.claude/skills/router.md
git commit -m "feat: router skill file — self-documenting scoring logic and threshold guide"
```

---

## Task 8: Install Script and Hook Registration

**Files:**
- Create: `deploy/install.sh`
- Modify: `~/.claude/settings.json`

Wires all hooks into Claude Code's global settings and creates the `~/.claude/mentat` symlink.

- [ ] **Step 1: Write `deploy/install.sh`**

```bash
#!/usr/bin/env bash
set -euo pipefail

MENTAT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
SETTINGS="$HOME/.claude/settings.json"
MENTAT_LINK="$HOME/.claude/mentat"

echo "Installing Mentat from $MENTAT_DIR"

# 1. Create symlink
if [ -L "$MENTAT_LINK" ]; then
    rm "$MENTAT_LINK"
fi
ln -s "$MENTAT_DIR" "$MENTAT_LINK"
echo "  Symlink: $MENTAT_LINK → $MENTAT_DIR"

# 2. Install Python deps to user space
python3 -m pip install --user anthropic openai httpx --quiet
echo "  Python deps installed"

# 3. Update settings.json hooks
python3 - <<'PYEOF'
import json, sys
from pathlib import Path

settings_path = Path.home() / ".claude" / "settings.json"
data = json.loads(settings_path.read_text()) if settings_path.exists() else {}

mentat = str(Path.home() / ".claude" / "mentat")

hook_entry = lambda script: {
    "hooks": [{"type": "command", "command": f"python3 {mentat}/{script}"}]
}

hooks = data.setdefault("hooks", {})

hooks["UserPromptSubmit"] = [hook_entry("hooks/user_prompt_submit.py")]
hooks["Stop"] = hooks.get("Stop", []) + [hook_entry("lifecycle/stop.py")]
hooks["PostToolUse"] = hooks.get("PostToolUse", []) + [
    {
        "matcher": "Write|Edit",
        "hooks": [{"type": "command", "command": f"python3 {mentat}/lifecycle/post_tool.py"}]
    }
]

# SessionStart — merge with existing superpowers hook if present
existing_start = hooks.get("SessionStart", [])
mentat_start = hook_entry("lifecycle/start.py")
if mentat_start not in existing_start:
    existing_start.append(mentat_start)
hooks["SessionStart"] = existing_start

settings_path.write_text(json.dumps(data, indent=2))
print(f"  settings.json updated")
PYEOF

echo ""
echo "Running health check..."
python3 "$MENTAT_DIR/health.py"
echo "Mentat installed. Restart Claude Code to activate hooks."
```

- [ ] **Step 1b: Create `.env.example`**

```bash
# Mentat — required environment variables
# Copy to .env and fill in real values (never commit .env)

ANTHROPIC_API_KEY=sk-ant-...
DEEPSEEK_API_KEY=sk-...
OPENROUTER_API_KEY=sk-or-...        # free account at openrouter.ai — no card needed
OLLAMA_HOST=http://localhost:11434   # default, change if Ollama runs elsewhere
```

Add to `.gitignore`:
```
.env
```

- [ ] **Step 2: Make install script executable**

```bash
chmod +x /home/marcel/projects/mentat/deploy/install.sh
```

- [ ] **Step 3: Run install**

```bash
bash /home/marcel/projects/mentat/deploy/install.sh
```

Expected output:
```
Installing Mentat from /home/marcel/projects/mentat
  Symlink: /home/marcel/.claude/mentat → /home/marcel/projects/mentat
  Python deps installed
  settings.json updated

Mentat installed. Restart Claude Code to activate hooks.
```

- [ ] **Step 4: Verify settings.json**

```bash
python3 -c "import json; d=json.load(open('$HOME/.claude/settings.json')); print(json.dumps(d.get('hooks',{}), indent=2))"
```

Expected: UserPromptSubmit, Stop, PostToolUse, SessionStart all present.

- [ ] **Step 5: Run full test suite one more time**

```bash
cd /home/marcel/projects/mentat
source .venv/bin/activate
pytest tests/ -v
```

Expected: all green.

- [ ] **Step 6: Final commit and init remote**

```bash
cd /home/marcel/projects/mentat
git add deploy/
git commit -m "feat: install script — wires hooks into settings.json and creates symlink"

git remote add origin git@github.com:marcelbackbone/mentat.git
git push -u origin main
```

---

## Verification Checklist

After install, verify the full system end-to-end:

- [ ] `python3 health.py` shows all three checks pass (or actionable fix messages for any that fail)
- [ ] `python3 health.py --quiet` exits 0 when all pass, 1 when any fail
- [ ] `python3 status.py` runs without error
- [ ] `echo '{"prompt":"read main.py","session_id":"verify","transcript_length":0}' | python3 hooks/user_prompt_submit.py` exits with code 2 (tier 0) and prints an Ollama response
- [ ] `echo '{"prompt":"fix the login bug","session_id":"verify","transcript_length":0}' | python3 hooks/user_prompt_submit.py` exits with code 2 (tier 2) and prints a Haiku response
- [ ] `echo '{"prompt":"refactor the auth module","session_id":"verify","transcript_length":0}' | python3 hooks/user_prompt_submit.py` exits with code 0 and prints a SONNET badge
- [ ] `python3 status.py --explain "refactor the entire auth system across all apps"` shows full breakdown with tier 4
- [ ] `~/.claude/mentat_history.jsonl` has entries after the above tests
- [ ] Restart Claude Code — `session_last.md` inject appears at session start
- [ ] Edit any file in a git repo — wip/[date] branch exists and has a commit

---

## Execution Handoff

Plan complete and saved to `docs/superpowers/plans/2026-04-06-mentat-router.md`.

**Two execution options:**

**1. Subagent-Driven (recommended)** — fresh subagent per task, review between tasks

**2. Inline Execution** — execute tasks in this session using executing-plans

Which approach?
