# Learnings — Mentat

## What Has Worked
- Pure-Python scoring engine (no I/O, no network) meets <10ms performance target for LLM routing
- 15-dimension scoring across keyword tiers + modifiers (file count, write scope, urgency, etc.) captures prompt complexity reliably
- ScoringResult dataclass with detailed breakdown dict enables easy debugging and future tuning
- Conditional write_scope boost (only applies when base tier >= 2) prevents over-promotion of simple read/show tasks
- OpenRouter free tier (qwen/qwen3-coder:free) as tier 2 keeps routing cost-efficient while maintaining code capability

## What Has Failed
- (Nothing recorded yet)

## Patterns and Preferences
- Test-driven approach required: test expectations (tier ceiling at 4, conditional write_scope) override bare spec wording
- All external API keys must be listed in .env.example for visibility, even if optional (OPENROUTER_API_KEY added)
- Scoring algorithm should be deterministic and auditable — breakdown dict logs all 15 dimensions for transparency

## Open Questions
- (Nothing recorded yet)
