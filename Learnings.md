# Learnings — Mentat

## What Has Worked
- Pure-Python scoring engine (no I/O, no network) meets <10ms performance target for LLM routing
- 15-dimension scoring across keyword tiers + modifiers (file count, write scope, urgency, etc.) captures prompt complexity reliably
- ScoringResult dataclass with detailed breakdown dict enables easy debugging and future tuning
- Conditional write_scope boost (only applies when base tier >= 2) prevents over-promotion of simple read/show tasks
- OpenRouter free tier (qwen/qwen3-coder:free) as tier 2 keeps routing cost-efficient while maintaining code capability

## What Has Failed
- (Nothing recorded yet)

**2026-04-06 — Task 3: ThresholdsManager + gateway refactor**
- Observation: Lazy import pattern (`import onnxruntime_genai as og` inside the function body) correctly isolates optional heavy dependencies — missing package only fails at call time, not at module import. All 37 tests pass with package absent.
- Action: Use lazy imports for any optional SDK that may not be installed in all environments (BitNet, ONNX GenAI). Never import them at module level.
- Confidence: high

## Patterns and Preferences
- Test-driven approach required: test expectations (tier ceiling at 4, conditional write_scope) override bare spec wording
- All external API keys must be listed in .env.example for visibility, even if optional (OPENROUTER_API_KEY added)
- Scoring algorithm should be deterministic and auditable — breakdown dict logs all 15 dimensions for transparency
- Config-driven routing (thresholds.json models + tiers) is the correct pattern: adding or swapping a model requires zero code changes. The null-path skip pattern (bitnet, onnx_genai) correctly handles optional local backends without erroring.
- Within-tier fallback_models list + cross-tier escalation are orthogonal concerns — implement both; the gateway loop handles them cleanly in sequence.

## Open Questions
- (Nothing recorded yet)
