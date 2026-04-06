"""
gateway.py — Unified LLM interface for Mentat.

Routes prompts to the correct backend tier. All LLM calls in the
mentat system go through here — never call backends directly.

Model routing is fully config-driven via thresholds.json.
To swap or add a model, edit thresholds.json only — no code changes required.

Backends:
  ollama     — httpx POST to local Ollama server
  bitnet     — subprocess to run_inference.py (bitnet.cpp)
  onnx_genai — onnxruntime-genai Python SDK
  deepseek   — openai SDK with base_url override
  openrouter — openai SDK with OpenRouter base_url (free models)
  anthropic  — anthropic SDK

Fallback order within a tier: default_model → fallback_models list.
Cross-tier escalation: 0→1→2→3. Never auto-escalates to Opus (tier 4).
"""
import os
import sys
import subprocess
import time
from dataclasses import dataclass

import httpx
from anthropic import Anthropic
from openai import OpenAI

from thresholds import ThresholdsManager

MAX_RETRIES = 3
RETRY_DELAYS = [1, 2]   # delays for attempts 0 and 1; attempt 2 triggers escalation
DEFAULT_MAX_TOKENS = 4096
OLLAMA_TIMEOUT = 30.0
# On failure, never auto-escalate past tier 2 (OpenRouter free).
# Tiers 3-4 are Claude Code's responsibility — not direct-called by the gateway.
FALLBACK_CAP = 2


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
    Unified LLM interface over all model tiers.
    Model routing is fully driven by ThresholdsManager (thresholds.json).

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
        self._thresholds = ThresholdsManager(thresholds_path)
        self._ollama_host = ollama_host or os.getenv("OLLAMA_HOST", "http://localhost:11434")

        # [LAZY INIT] — keys stored, clients created on first use so missing keys
        # only fail when the backend is actually called, not at construction time.
        self._anthropic_key  = anthropic_api_key  or os.getenv("ANTHROPIC_API_KEY", "")
        self._deepseek_key   = deepseek_api_key   or os.getenv("DEEPSEEK_API_KEY", "")
        self._openrouter_key = openrouter_api_key or os.getenv("OPENROUTER_API_KEY", "")

        self._anthropic:  Anthropic | None = None
        self._deepseek:   OpenAI | None = None
        self._openrouter: OpenAI | None = None
        self._onnx_model_cache: dict = {}  # model_path → (og.Model, og.Tokenizer)

    # [PUBLIC API]

    def complete(
        self,
        prompt: str,
        tier: int,
        system_prompt: str = "",
        max_tokens: int = DEFAULT_MAX_TOKENS,
    ) -> CompletionResult:
        """
        Route prompt to the best available backend for tier.
        Within a tier: tries default_model, then fallback_models in order.
        Across tiers: escalates to next tier if all within-tier options fail.
        Never auto-escalates past FALLBACK_CAP (Sonnet, tier 3).
        """
        t0 = time.monotonic()
        escalated = False
        current_tier = tier
        last_exc: Exception = None

        while True:
            tier_cfg = self._thresholds.get_tier_config(current_tier)
            if not tier_cfg:
                raise RuntimeError(f"No config for tier {current_tier} in thresholds.json")

            models_to_try = [tier_cfg.get("default_model")] + tier_cfg.get("fallback_models", [])
            models_to_try = [m for m in models_to_try if m]

            for model_name in models_to_try:
                model_cfg = self._thresholds.get_model_config(model_name)
                backend = model_cfg.get("backend", "")

                # Skip unconfigured local models (null paths)
                if backend == "bitnet" and not model_cfg.get("run_inference_script"):
                    print(f"[mentat] skipping {model_name}: run_inference_script not set in thresholds.json", file=sys.stderr)
                    continue
                if backend == "onnx_genai" and not model_cfg.get("model_path"):
                    print(f"[mentat] skipping {model_name}: model_path not set in thresholds.json", file=sys.stderr)
                    continue

                for attempt in range(MAX_RETRIES):
                    try:
                        result = self._dispatch(
                            backend, model_name, model_cfg,
                            prompt, system_prompt, max_tokens, current_tier
                        )
                        result.duration_ms = int((time.monotonic() - t0) * 1000)
                        result.escalated = escalated  # [gateway loop stamps escalated]
                        return result

                    except Exception as exc:
                        last_exc = exc
                        if attempt < MAX_RETRIES - 1:
                            time.sleep(RETRY_DELAYS[min(attempt, len(RETRY_DELAYS) - 1)])
                        # else: fall through to next model in this tier

            # All within-tier models exhausted — escalate
            if current_tier >= FALLBACK_CAP:
                raise RuntimeError(
                    f"fallback cap ({FALLBACK_CAP}) reached after tier {current_tier} exhausted all options. "
                    f"Last error: {last_exc}"
                ) from last_exc
            current_tier += 1
            escalated = True

    # [DISPATCH]

    def _dispatch(
        self,
        backend: str,
        model_name: str,
        model_cfg: dict,
        prompt: str,
        system_prompt: str,
        max_tokens: int,
        tier: int,
    ) -> CompletionResult:
        """Route to the correct backend method."""
        if backend == "ollama":
            return self._call_ollama(prompt, system_prompt, max_tokens, model_name, tier=tier)
        elif backend == "bitnet":
            return self._call_bitnet(model_name, model_cfg, prompt, system_prompt, max_tokens, tier=tier)
        elif backend == "onnx_genai":
            return self._call_onnx_genai(model_name, model_cfg, prompt, system_prompt, max_tokens, tier=tier)
        elif backend == "deepseek":
            return self._call_deepseek(prompt, system_prompt, max_tokens, model_name, tier)
        elif backend == "openrouter":
            return self._call_openrouter(prompt, system_prompt, max_tokens, model_name, tier)
        elif backend == "anthropic":
            return self._call_anthropic(prompt, system_prompt, max_tokens, model_name, tier)
        else:
            raise RuntimeError(f"Unknown backend '{backend}' for model '{model_name}'")

    # [LAZY CLIENT INIT]

    def _get_anthropic(self) -> Anthropic:
        if not self._anthropic:
            if not self._anthropic_key:
                raise ValueError("ANTHROPIC_API_KEY is required but not set")
            self._anthropic = Anthropic(api_key=self._anthropic_key)
        return self._anthropic

    def _get_deepseek(self) -> OpenAI:
        if not self._deepseek:
            if not self._deepseek_key:
                raise ValueError("DEEPSEEK_API_KEY is required but not set")
            self._deepseek = OpenAI(api_key=self._deepseek_key, base_url="https://api.deepseek.com")
        return self._deepseek

    def _get_openrouter(self) -> OpenAI:
        if not self._openrouter:
            if not self._openrouter_key:
                raise ValueError("OPENROUTER_API_KEY is required but not set")
            self._openrouter = OpenAI(
                api_key=self._openrouter_key,
                base_url="https://openrouter.ai/api/v1",
                default_headers={"HTTP-Referer": "https://github.com/marcelbackbone/mentat"},
            )
        return self._openrouter

    # [BACKENDS]

    def _call_ollama(
        self, prompt: str, system_prompt: str, max_tokens: int, model_name: str, tier: int = 0
    ) -> CompletionResult:
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        r = httpx.post(
            f"{self._ollama_host}/api/chat",
            json={"model": model_name, "messages": messages, "stream": False},
            timeout=OLLAMA_TIMEOUT,
        )
        r.raise_for_status()
        data = r.json()
        content = data["message"]["content"]
        input_tokens  = data.get("prompt_eval_count", len(prompt) // 4)
        output_tokens = data.get("eval_count", len(content) // 4)

        return CompletionResult(
            content=content, model=model_name, tier=tier,
            input_tokens=input_tokens, output_tokens=output_tokens,
            cost_usd=0.0, escalated=False,  # [gateway loop stamps escalated]
        )

    def _call_bitnet(
        self, model_name: str, model_cfg: dict, prompt: str, system_prompt: str, max_tokens: int, tier: int = 0
    ) -> CompletionResult:
        """
        Invoke BitNet via run_inference.py subprocess.
        model_cfg must have 'run_inference_script' pointing to the absolute path of run_inference.py.
        """
        script = model_cfg["run_inference_script"]
        full_prompt = f"{system_prompt}\n\n{prompt}".strip() if system_prompt else prompt

        cmd = [
            sys.executable, script,
            "-m", model_name,
            "-p", full_prompt,
            "-n", str(max_tokens),
            "-cnv",
        ]
        proc = subprocess.run(
            cmd, capture_output=True, text=True, timeout=60.0
        )
        if proc.returncode != 0:
            raise RuntimeError(f"BitNet subprocess failed (exit {proc.returncode}): {proc.stderr[:200]}")

        content = proc.stdout.strip()
        # Estimate tokens (no exact count from subprocess)
        input_tokens  = len(full_prompt) // 4
        output_tokens = len(content) // 4

        return CompletionResult(
            content=content, model=model_name, tier=tier,
            input_tokens=input_tokens, output_tokens=output_tokens,
            cost_usd=0.0, escalated=False,  # [gateway loop stamps escalated]
        )

    def _call_onnx_genai(
        self, model_name: str, model_cfg: dict, prompt: str, system_prompt: str, max_tokens: int, tier: int = 0
    ) -> CompletionResult:
        """
        Invoke Phi-4 (or any ONNX GenAI model) via onnxruntime-genai Python SDK.
        model_cfg must have 'model_path' pointing to the directory with ONNX GenAI model files.
        Lazy import so a missing onnxruntime-genai package only fails when this backend is actually called.
        """
        try:
            import onnxruntime_genai as og  # noqa: PLC0415
        except ImportError as exc:
            raise RuntimeError(
                "onnxruntime-genai is not installed. "
                "Install with: pip install onnxruntime-genai"
            ) from exc

        model_path = model_cfg["model_path"]
        if model_path not in self._onnx_model_cache:
            self._onnx_model_cache[model_path] = (og.Model(model_path), None)
            loaded_model = self._onnx_model_cache[model_path][0]
            self._onnx_model_cache[model_path] = (loaded_model, og.Tokenizer(loaded_model))
        loaded_model, tokenizer = self._onnx_model_cache[model_path]
        tokenizer_stream = tokenizer.create_stream()

        full_prompt = f"<|system|>{system_prompt}<|end|><|user|>{prompt}<|end|><|assistant|>" if system_prompt \
            else f"<|user|>{prompt}<|end|><|assistant|>"

        input_tokens_ids = tokenizer.encode(full_prompt)
        params = og.GeneratorParams(loaded_model)
        params.max_length = len(input_tokens_ids) + max_tokens
        params.input_ids = input_tokens_ids

        generator = og.Generator(loaded_model, params)
        output_pieces = []
        while not generator.is_done():
            generator.compute_logits()
            generator.generate_next_token()
            tok = tokenizer_stream.decode(generator.get_next_tokens()[0])
            output_pieces.append(tok)

        content = "".join(output_pieces).strip()
        input_tokens  = len(input_tokens_ids)
        output_tokens = len(output_pieces)

        return CompletionResult(
            content=content, model=model_name, tier=tier,
            input_tokens=input_tokens, output_tokens=output_tokens,
            cost_usd=0.0, escalated=False,  # [gateway loop stamps escalated]
        )

    def _call_deepseek(
        self, prompt: str, system_prompt: str, max_tokens: int, model_name: str, tier: int
    ) -> CompletionResult:
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        resp = self._get_deepseek().chat.completions.create(
            model=model_name, messages=messages, max_tokens=max_tokens,
        )
        content = resp.choices[0].message.content or ""
        in_tok  = resp.usage.prompt_tokens     if resp.usage else len(prompt) // 4
        out_tok = resp.usage.completion_tokens if resp.usage else len(content) // 4

        tier_cfg = self._thresholds.get_tier_config(tier)
        cost = (in_tok / 1000 * tier_cfg.get("cost_per_1k_input", 0)) + \
               (out_tok / 1000 * tier_cfg.get("cost_per_1k_output", 0))

        return CompletionResult(
            content=content, model=model_name, tier=tier,
            input_tokens=in_tok, output_tokens=out_tok,
            cost_usd=round(cost, 8), escalated=False,  # [gateway loop stamps escalated]
        )

    def _call_openrouter(
        self, prompt: str, system_prompt: str, max_tokens: int, model_name: str, tier: int
    ) -> CompletionResult:
        """Free model via OpenRouter. On 429 rate limit, gateway escalates to next tier."""
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        resp = self._get_openrouter().chat.completions.create(
            model=model_name, messages=messages, max_tokens=max_tokens,
        )
        content = resp.choices[0].message.content or ""
        in_tok  = resp.usage.prompt_tokens     if resp.usage else len(prompt) // 4
        out_tok = resp.usage.completion_tokens if resp.usage else len(content) // 4

        return CompletionResult(
            content=content, model=model_name, tier=tier,
            input_tokens=in_tok, output_tokens=out_tok,
            cost_usd=0.0, escalated=False,  # [gateway loop stamps escalated]
        )

    def _call_anthropic(
        self, prompt: str, system_prompt: str, max_tokens: int, model_name: str, tier: int
    ) -> CompletionResult:
        kwargs = {
            "model": model_name,
            "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": prompt}],
        }
        if system_prompt:
            kwargs["system"] = system_prompt

        resp = self._get_anthropic().messages.create(**kwargs)
        content = resp.content[0].text if resp.content and hasattr(resp.content[0], "text") else ""
        in_tok  = resp.usage.input_tokens
        out_tok = resp.usage.output_tokens

        tier_cfg = self._thresholds.get_tier_config(tier)
        cost = (in_tok / 1000 * tier_cfg.get("cost_per_1k_input", 0)) + \
               (out_tok / 1000 * tier_cfg.get("cost_per_1k_output", 0))

        return CompletionResult(
            content=content, model=model_name, tier=tier,
            input_tokens=in_tok, output_tokens=out_tok,
            cost_usd=round(cost, 8), escalated=False,  # [gateway loop stamps escalated]
        )
