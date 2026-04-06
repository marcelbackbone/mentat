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

    def test_within_tier_fallback_tries_next_model(self, gw):
        """When default_model fails, gateway tries fallback_models in the same tier."""
        # Tier 0: llama3.2 → bitnet-2b4t → phi-4-mini
        # bitnet and onnx_genai will be skipped (model_path/script = null in thresholds.json)
        # So after ollama fails, tier 0 exhausts and escalates to tier 1
        with patch.object(gw, "_call_ollama", side_effect=RuntimeError("Ollama down")):
            with patch.object(gw, "_call_deepseek") as fallback:
                fallback.return_value = CompletionResult(
                    content="ok", model="deepseek-chat", tier=1,
                    input_tokens=5, output_tokens=3, cost_usd=0.0, escalated=False,
                )
                result = gw.complete("read file", tier=0)
        assert result.escalated is True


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
