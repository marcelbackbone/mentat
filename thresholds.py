"""
thresholds.py — Config manager for model routing.

Loads thresholds.json. Provides tier config, model config,
pattern boost lookup, and auto-escalation recording.
Adding or swapping a model requires only editing thresholds.json.
"""
import json
import os
import tempfile
from pathlib import Path


class ThresholdsManager:
    """
    Manages thresholds.json: tier routing config, model registry,
    pattern boost lookup, and escalation recording.
    """

    def __init__(self, path: str = None):
        # [INIT] Default to thresholds.json next to this file
        self._path = path or str(Path(__file__).parent / "thresholds.json")
        self._data: dict = {}
        self._load()

    def _load(self) -> None:
        with open(self._path) as f:
            self._data = json.load(f)

    def _save(self) -> None:
        # Atomic write: write to temp file in same dir, then rename.
        # Prevents corrupt JSON if process is killed mid-write.
        target = Path(self._path)
        tmp_fd, tmp_path = tempfile.mkstemp(dir=target.parent, suffix=".tmp")
        try:
            with os.fdopen(tmp_fd, "w") as f:
                json.dump(self._data, f, indent=2)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_path, self._path)
        except Exception:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
            raise

    # [TIER CONFIG]

    @property
    def escalation_threshold(self) -> int:
        return self._data.get("escalation_threshold", 3)

    def get_tier_config(self, tier: int) -> dict:
        """
        Return full tier config for the given tier integer.
        Keys: default_model, fallback_models, cost_per_1k_input, cost_per_1k_output.
        Returns empty dict if tier not found.
        """
        return self._data.get("tiers", {}).get(str(tier), {})

    def get_model_config(self, model_name: str) -> dict:
        """
        Return model registry entry for the given model name.
        Keys: backend, and optionally model_path / run_inference_script.
        Returns empty dict if model not registered.
        """
        return self._data.get("models", {}).get(model_name, {})

    # [PATTERN BOOSTS]

    def get_pattern_boost(self, pattern_hash: str) -> int:
        """
        Return +1 if pattern has been escalated >= escalation_threshold times, else 0.
        """
        entry = self._data.get("pattern_boosts", {}).get(pattern_hash, {})
        count = entry.get("count", 0)
        return 1 if count >= self.escalation_threshold else 0

    def record_escalation(self, pattern_hash: str, from_tier: int, to_tier: int) -> None:
        """
        Record one escalation event for this pattern hash.
        Persists to disk immediately (atomic intent — single write).
        """
        boosts = self._data.setdefault("pattern_boosts", {})
        if pattern_hash not in boosts:
            boosts[pattern_hash] = {"count": 0, "from_tier": from_tier, "to_tier": to_tier}
        entry = boosts[pattern_hash]
        entry["count"] += 1
        entry["from_tier"] = from_tier
        entry["to_tier"] = to_tier
        self._save()

    @staticmethod
    def hash_prompt(prompt: str) -> str:
        """
        Derive a stable short hash from a prompt's most significant tokens.
        Same prompt phrasing → same hash. Stopword-stripped, lowercased, first 8 tokens.
        """
        import hashlib
        STOPWORDS = {"the", "a", "an", "is", "it", "to", "in", "of", "and", "or",
                     "for", "on", "with", "this", "that", "my", "your", "our"}
        tokens = [w for w in prompt.lower().split() if w not in STOPWORDS][:8]
        key = " ".join(tokens)
        return hashlib.md5(key.encode()).hexdigest()[:12]
