import pytest
from unittest.mock import patch, MagicMock
from pathlib import Path
from gateway import Gateway, CompletionResult

THRESHOLDS_PATH = str(Path(__file__).parent.parent / "thresholds.json")


@pytest.fixture
def gw():
    return Gateway(
        thresholds_path=THRESHOLDS_PATH,
        anthropic_api_key="sk-ant-test",
        deepseek_api_key="sk-test",
        openrouter_api_key="sk-or-test",
    )


class TestGatewayInterface:
    def test_returns_completion_result(self, gw):
        with patch.object(gw, "_call_anthropic") as mock:
            mock.return_value = CompletionResult(
                content="hello", model="claude-sonnet-4-6",
                tier=3, input_tokens=10, output_tokens=5,
                cost_usd=0.000012, escalated=False,
            )
            result = gw.complete("hello", tier=3)
        assert isinstance(result, CompletionResult)
        assert result.content == "hello"
        assert result.cost_usd >= 0

    def test_tier_0_routes_to_ollama(self, gw):
        with patch.object(gw, "_call_ollama") as mock:
            mock.return_value = CompletionResult(
                content="ok", model="llama3.2", tier=0,
                input_tokens=5, output_tokens=3, cost_usd=0.0, escalated=False,
            )
            gw.complete("read this file", tier=0)
        mock.assert_called_once()

    def test_tier_1_routes_to_deepseek(self, gw):
        with patch.object(gw, "_call_deepseek") as mock:
            mock.return_value = CompletionResult(
                content="ok", model="deepseek-chat", tier=1,
                input_tokens=5, output_tokens=3, cost_usd=0.0, escalated=False,
            )
            gw.complete("rename this function", tier=1)
        mock.assert_called_once()

    def test_tier_2_routes_to_openrouter(self, gw):
        with patch.object(gw, "_call_openrouter") as mock:
            mock.return_value = CompletionResult(
                content="ok", model="qwen/qwen3-coder:free", tier=2,
                input_tokens=5, output_tokens=3, cost_usd=0.0, escalated=False,
            )
            gw.complete("fix this bug", tier=2)
        mock.assert_called_once()

    def test_escalates_on_backend_failure(self, gw):
        with patch.object(gw, "_call_ollama", side_effect=RuntimeError("Ollama down")):
            with patch.object(gw, "_call_deepseek") as fallback:
                fallback.return_value = CompletionResult(
                    content="fallback", model="deepseek-chat", tier=1,
                    input_tokens=5, output_tokens=3, cost_usd=0.0, escalated=False,
                )
                result = gw.complete("read file", tier=0)
        assert result.escalated is True

    def test_fallback_cap_at_sonnet(self, gw):
        """Fallback chain must never auto-escalate past tier 3 (Sonnet)."""
        with patch.object(gw, "_call_anthropic", side_effect=RuntimeError("Sonnet down")):
            with pytest.raises(RuntimeError, match="fallback cap"):
                gw.complete("fix this", tier=3)

    def test_within_tier_fallback_uses_second_model_on_first_failure(self):
        """Within-tier: if default_model fails, gateway tries fallback_models before escalating."""
        import json, tempfile, os
        # Build a thresholds.json with tier 0 having two ollama models
        data = {
            "version": 2,
            "pattern_boosts": {},
            "escalation_threshold": 3,
            "models": {
                "llama3.2":         {"backend": "ollama"},
                "llama3.2:7b":      {"backend": "ollama"},
                "deepseek-chat":    {"backend": "deepseek"},
                "qwen/qwen3-coder:free": {"backend": "openrouter"},
                "claude-sonnet-4-6": {"backend": "anthropic"},
                "claude-opus-4-6":  {"backend": "anthropic"},
            },
            "tiers": {
                "0": {"default_model": "llama3.2", "fallback_models": ["llama3.2:7b"], "cost_per_1k_input": 0.0, "cost_per_1k_output": 0.0},
                "1": {"default_model": "deepseek-chat", "fallback_models": [], "cost_per_1k_input": 0.00014, "cost_per_1k_output": 0.00028},
                "2": {"default_model": "qwen/qwen3-coder:free", "fallback_models": [], "cost_per_1k_input": 0.0, "cost_per_1k_output": 0.0},
                "3": {"default_model": "claude-sonnet-4-6", "fallback_models": [], "cost_per_1k_input": 0.003, "cost_per_1k_output": 0.015},
                "4": {"default_model": "claude-opus-4-6", "fallback_models": [], "cost_per_1k_input": 0.015, "cost_per_1k_output": 0.075},
            },
        }
        tmp = tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False)
        json.dump(data, tmp)
        tmp.close()

        try:
            gw2 = Gateway(
                thresholds_path=tmp.name,
                anthropic_api_key="sk-ant-test",
                deepseek_api_key="sk-test",
                openrouter_api_key="sk-or-test",
            )
            call_count = {"n": 0, "models": []}

            def fake_ollama(prompt, system_prompt, max_tokens, model_name, tier=0):
                call_count["models"].append(model_name)
                call_count["n"] += 1
                if model_name == "llama3.2":
                    raise RuntimeError("llama3.2 down")
                return CompletionResult(
                    content="ok", model=model_name, tier=0,
                    input_tokens=3, output_tokens=2, cost_usd=0.0, escalated=False,
                )

            with patch.object(gw2, "_call_ollama", side_effect=fake_ollama):
                result = gw2.complete("read file", tier=0)

            assert result.model == "llama3.2:7b", "Should have fallen back to second ollama model"
            assert result.escalated is False, "Within-tier fallback should not set escalated"
            assert "llama3.2" in call_count["models"]
            assert "llama3.2:7b" in call_count["models"]
        finally:
            os.unlink(tmp.name)


class TestCostCalculation:
    def test_zero_cost_for_ollama(self, gw):
        with patch.object(gw, "_call_ollama") as mock:
            mock.return_value = CompletionResult(
                content="x", model="llama3.2", tier=0,
                input_tokens=100, output_tokens=50, cost_usd=0.0, escalated=False,
            )
            r = gw.complete("x", tier=0)
        assert r.cost_usd == 0.0

    def test_zero_cost_for_openrouter(self, gw):
        with patch.object(gw, "_call_openrouter") as mock:
            mock.return_value = CompletionResult(
                content="x", model="qwen/qwen3-coder:free", tier=2,
                input_tokens=100, output_tokens=50, cost_usd=0.0, escalated=False,
            )
            r = gw.complete("x", tier=2)
        assert r.cost_usd == 0.0

    def test_nonzero_cost_for_claude(self, gw):
        with patch.object(gw, "_call_anthropic") as mock:
            mock.return_value = CompletionResult(
                content="x", model="claude-sonnet-4-6", tier=3,
                input_tokens=1000, output_tokens=200, cost_usd=0.003, escalated=False,
            )
            r = gw.complete("refactor this", tier=3)
        assert r.cost_usd > 0
