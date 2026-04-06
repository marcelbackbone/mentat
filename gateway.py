"""
gateway.py — Unified LLM interface for Mentat.

Routes prompts to the correct backend tier. All LLM calls in the
mentat system go through here — never call backends directly.

Tiers:
  0 — Ollama (local, free)
  1 — DeepSeek (openai SDK, base_url override)
  2 — OpenRouter free (qwen/qwen3-coder:free, openai SDK)
  3 — Sonnet (anthropic SDK)
  4 — Opus (anthropic SDK — only when explicitly scored tier 4)

Fallback chain: 0 → 1 → 2 → 3. Never auto-escalates to Opus.
"""
import os
import time
from dataclasses import dataclass, field

import httpx
from anthropic import Anthropic
from openai import OpenAI

# [DATA] — model names. Tier 2 = OpenRouter free (not Haiku).
TIER_MODELS = {
    0: "llama3.2",
    1: "deepseek-chat",
    2: "qwen/qwen3-coder:free",
    3: "claude-sonnet-4-6",
    4: "claude-opus-4-6",
}

COST_PER_1K_INPUT  = {0: 0.0,  1: 0.00014, 2: 0.0,   3: 0.003,  4: 0.015}
COST_PER_1K_OUTPUT = {0: 0.0,  1: 0.00028, 2: 0.0,   3: 0.015,  4: 0.075}

MAX_RETRIES = 3
RETRY_DELAYS = [1, 2, 4]
DEFAULT_MAX_TOKENS = 4096
OLLAMA_TIMEOUT = 30.0
# On failure, never auto-escalate past Sonnet (tier 3).
# Opus (tier 4) only used when explicitly scored to tier 4.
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

        _anthropic_key = anthropic_api_key or os.getenv("ANTHROPIC_API_KEY", "")
        _deepseek_key = deepseek_api_key or os.getenv("DEEPSEEK_API_KEY", "")
        _openrouter_key = openrouter_api_key or os.getenv("OPENROUTER_API_KEY", "")

        if not _anthropic_key:
            raise ValueError("ANTHROPIC_API_KEY is required but not set")
        if not _deepseek_key:
            raise ValueError("DEEPSEEK_API_KEY is required but not set")
        if not _openrouter_key:
            raise ValueError("OPENROUTER_API_KEY is required but not set")

        self._anthropic = Anthropic(api_key=_anthropic_key)
        self._deepseek = OpenAI(
            api_key=_deepseek_key,
            base_url="https://api.deepseek.com",
        )
        self._openrouter = OpenAI(
            api_key=_openrouter_key,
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
        On failure, retry with backoff then escalate. Never escalates past FALLBACK_CAP.
        """
        t0 = time.monotonic()
        escalated = False
        current_tier = tier
        last_exc: Exception = None

        while True:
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
                    last_exc = exc
                    if attempt < MAX_RETRIES - 1:
                        time.sleep(RETRY_DELAYS[attempt])
                    # else: fall through to escalation logic below

            # All retries exhausted for current_tier
            if current_tier >= FALLBACK_CAP:
                raise RuntimeError(
                    f"Tier {current_tier} failed and fallback cap ({FALLBACK_CAP}) reached. "
                    f"Last error: {last_exc}"
                ) from last_exc
            current_tier += 1
            escalated = True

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
        input_tokens = data.get("prompt_eval_count", len(prompt) // 4)
        output_tokens = data.get("eval_count", len(content) // 4)

        return CompletionResult(
            content=content,
            model=TIER_MODELS[0],
            tier=0,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost_usd=0.0,
            escalated=False,  # [gateway loop stamps escalated]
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
            escalated=False,  # [gateway loop stamps escalated]
        )

    def _call_openrouter(self, prompt: str, system_prompt: str, max_tokens: int) -> CompletionResult:
        """Tier 2: free model via OpenRouter (qwen/qwen3-coder:free).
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
            escalated=False,  # [gateway loop stamps escalated]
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
        content = resp.content[0].text if resp.content and hasattr(resp.content[0], "text") else ""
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
            escalated=False,  # [gateway loop stamps escalated]
        )
