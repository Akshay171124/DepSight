"""Tests for the refactoring-pattern knowledge base."""
from pathlib import Path

from src.knowledge.loader import PatternLoader


PATTERNS_DIR = Path(__file__).parent.parent / "knowledge_base" / "patterns"


def test_every_pattern_file_loads():
    """PatternLoader skips files it can't parse (printing only a warning), so a
    bad enum value or YAML error silently drops a pattern from retrieval."""
    files = sorted(p.stem for p in PATTERNS_DIR.glob("*.yaml"))
    loaded = PatternLoader(PATTERNS_DIR).load_all()

    missing = sorted(set(files) - {Path(p.source_file).stem for p in loaded})
    assert missing == [], f"pattern files that failed to load: {missing}"


def test_pattern_ids_are_unique():
    """load_all keys patterns by pattern_id, so a duplicate id hides a pattern."""
    files = list(PATTERNS_DIR.glob("*.yaml"))
    loaded = PatternLoader(PATTERNS_DIR).load_all()

    assert len(loaded) == len(files)


def test_every_pattern_renders_for_rag():
    """Patterns are embedded with to_embedding_text and put in prompts with
    to_prompt_context. An unquoted "Key: value" list item in YAML parses as a
    dict and makes these fail, which breaks index_patterns for every pattern."""
    for pattern in PatternLoader(PATTERNS_DIR).load_all():
        for field in ("symptoms", "step_by_step", "related_patterns",
                      "common_causes", "pitfalls", "keywords"):
            items = getattr(pattern, field)
            assert all(isinstance(i, str) for i in items), f"{pattern.pattern_id}.{field}"
        assert pattern.to_embedding_text()
        assert pattern.to_prompt_context()
