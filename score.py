import re
from dataclasses import dataclass, field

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
COMPLEXITY_CONNECTORS = {"and also", "but also", "additionally", "furthermore",
                         "then also", "as well as", "on top of that"}

TIER_NAMES = {0: "ollama", 1: "deepseek", 2: "openrouter_free", 3: "sonnet", 4: "opus"}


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
    return 2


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
    """
    lower = prompt.lower()
    bd: dict = {}

    bd["keyword_tier"] = base = _keyword_tier(lower)
    m = 0

    bd["file_count"] = fc = _file_boost(file_count)
    m += fc

    bd["write_scope"] = ws = 1 if (base >= 2 and any(w in lower for w in WRITE_WORDS)) else 0
    m += ws

    bd["test_involvement"] = ti = 1 if any(w in lower for w in TEST_WORDS) else 0
    m += ti

    bd["multi_step"] = ms = 1 if any(w in lower for w in MULTI_STEP) else 0
    m += ms

    bd["prompt_length"] = pl = 1 if len(prompt) > 800 else 0
    m += pl

    bd["code_blocks"] = cb = 1 if _count_code_blocks(prompt) >= 2 else 0
    m += cb

    bd["question_type_plan"] = qp = 2 if any(w in lower for w in PLAN_WORDS) else 0
    m += qp

    bd["question_type_debug"] = qd = 1 if any(w in lower for w in DEBUG_WORDS) else 0
    m += qd

    bd["code_hints"] = ch = 1 if sum(1 for w in CODE_HINTS if w in lower) >= 3 else 0
    m += ch

    bd["urgency"] = urg = (
        -1 if any(w in lower for w in URGENCY_DOWN) else
         1 if any(w in lower for w in URGENCY_UP) else 0
    )
    m += urg

    bd["arch_scope"] = arch = 2 if any(w in lower for w in ARCH_SCOPE) else 0
    m += arch

    bd["todo_fixme_boost"] = todo_fixme_boost
    m += todo_fixme_boost

    qmarks = prompt.count("?")
    bd["multiple_questions"] = mq = 2 if qmarks > 4 else (1 if qmarks > 2 else 0)
    m += mq

    bd["historical_boost"] = historical_boost
    m += historical_boost

    connector_hits = sum(1 for c in COMPLEXITY_CONNECTORS if c in lower)
    bd["complexity_proxy"] = cp = 1 if connector_hits >= 3 else 0
    m += cp

    raw = base + m
    tier = max(0, min(4, raw))
    normalised_score = round(min(1.0, max(0.0, raw / 8.0)), 3)

    return ScoringResult(
        tier=tier,
        score=normalised_score,
        tier_name=TIER_NAMES[tier],
        breakdown=bd,
    )
