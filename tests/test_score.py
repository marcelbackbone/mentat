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
        assert result.tier_name in ("ollama", "deepseek", "openrouter_free", "sonnet", "opus")
