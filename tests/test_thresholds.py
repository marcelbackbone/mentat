import json, pytest
from pathlib import Path
from thresholds import ThresholdsManager


@pytest.fixture
def tmp_thresholds(tmp_path):
    data = {
        "version": 2,
        "pattern_boosts": {},
        "escalation_threshold": 3,
        "models": {
            "llama3.2":            {"backend": "ollama"},
            "deepseek-chat":       {"backend": "deepseek"},
            "qwen/qwen3-coder:free": {"backend": "openrouter"},
            "claude-sonnet-4-6":   {"backend": "anthropic"},
            "claude-opus-4-6":     {"backend": "anthropic"},
        },
        "tiers": {
            "0": {"default_model": "llama3.2",          "fallback_models": [], "cost_per_1k_input": 0.0,    "cost_per_1k_output": 0.0},
            "1": {"default_model": "deepseek-chat",     "fallback_models": [], "cost_per_1k_input": 0.00014,"cost_per_1k_output": 0.00028},
            "2": {"default_model": "qwen/qwen3-coder:free","fallback_models": [], "cost_per_1k_input": 0.0, "cost_per_1k_output": 0.0},
            "3": {"default_model": "claude-sonnet-4-6", "fallback_models": [], "cost_per_1k_input": 0.003,  "cost_per_1k_output": 0.015},
            "4": {"default_model": "claude-opus-4-6",   "fallback_models": [], "cost_per_1k_input": 0.015,  "cost_per_1k_output": 0.075},
        },
    }
    p = tmp_path / "thresholds.json"
    p.write_text(json.dumps(data))
    return str(p)


class TestThresholdsManager:
    def test_loads_json(self, tmp_thresholds):
        tm = ThresholdsManager(tmp_thresholds)
        assert tm.escalation_threshold == 3

    def test_get_tier_config_returns_dict(self, tmp_thresholds):
        tm = ThresholdsManager(tmp_thresholds)
        cfg = tm.get_tier_config(0)
        assert cfg["default_model"] == "llama3.2"
        assert isinstance(cfg["fallback_models"], list)

    def test_get_tier_config_has_costs(self, tmp_thresholds):
        tm = ThresholdsManager(tmp_thresholds)
        cfg = tm.get_tier_config(3)
        assert cfg["cost_per_1k_input"] == 0.003
        assert cfg["cost_per_1k_output"] == 0.015

    def test_get_model_config_returns_backend(self, tmp_thresholds):
        tm = ThresholdsManager(tmp_thresholds)
        cfg = tm.get_model_config("llama3.2")
        assert cfg["backend"] == "ollama"

    def test_get_model_config_unknown_returns_empty(self, tmp_thresholds):
        tm = ThresholdsManager(tmp_thresholds)
        assert tm.get_model_config("unknown-model") == {}

    def test_no_boost_for_unknown_pattern(self, tmp_thresholds):
        tm = ThresholdsManager(tmp_thresholds)
        assert tm.get_pattern_boost("abc123") == 0

    def test_boost_applies_after_escalation_threshold(self, tmp_thresholds):
        tm = ThresholdsManager(tmp_thresholds)
        for _ in range(3):
            tm.record_escalation("hash_x", from_tier=2, to_tier=3)
        assert tm.get_pattern_boost("hash_x") == 1

    def test_no_boost_below_threshold(self, tmp_thresholds):
        tm = ThresholdsManager(tmp_thresholds)
        tm.record_escalation("hash_y", from_tier=1, to_tier=2)
        tm.record_escalation("hash_y", from_tier=1, to_tier=2)
        assert tm.get_pattern_boost("hash_y") == 0

    def test_save_persists_escalation(self, tmp_thresholds):
        tm = ThresholdsManager(tmp_thresholds)
        tm.record_escalation("hash_z", from_tier=0, to_tier=1)
        # Reload from disk
        tm2 = ThresholdsManager(tmp_thresholds)
        raw = tm2._data["pattern_boosts"]["hash_z"]["count"]
        assert raw == 1
