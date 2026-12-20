"""Tests for AutoFixer."""
from src.graph.builder import DependencyGraphBuilder
from src.graph.analyzer import CycleAnalyzer
from src.llm.base import BaseLLM, LLMResponse
from src.fixer import AutoFixer, FixStrategy


class FakeLLM(BaseLLM):
    """Returns a fixed reply instead of calling Ollama."""

    def __init__(self):
        self.prompts = []

    async def generate(self, prompt: str, system: str = "") -> LLMResponse:
        self.prompts.append(prompt)
        return LLMResponse(content="# fixed file", model="fake")


def _fixer_and_cycle(project):
    graph = DependencyGraphBuilder(project).build()
    cycle = CycleAnalyzer(graph).find_all_cycles()[0]
    fixer = AutoFixer()
    fixer.llm = FakeLLM()
    return fixer, cycle


def test_generates_fix_for_each_import_in_cycle(simple_cycle_project):
    fixer, cycle = _fixer_and_cycle(simple_cycle_project)

    fixes = fixer.generate_fix_sync(cycle, simple_cycle_project, FixStrategy.LAZY_IMPORT)

    assert {f.file_path.split("/")[-1] for f in fixes} == {"module_a.py", "module_b.py"}
    assert fixer.skipped == []


def test_skips_files_too_long_to_send_whole(simple_cycle_project):
    """A file longer than the prompt limit must be skipped, not cut short: the
    LLM's reply replaces the whole file, so a truncated prompt would delete code."""
    long_file = simple_cycle_project / "module_a.py"
    long_file.write_text(long_file.read_text() + "\n# padding\n" * 1000)
    fixer, cycle = _fixer_and_cycle(simple_cycle_project)

    fixes = fixer.generate_fix_sync(cycle, simple_cycle_project, FixStrategy.LAZY_IMPORT)

    assert [f.file_path.split("/")[-1] for f in fixes] == ["module_b.py"]
    assert len(fixer.skipped) == 1 and "module_a.py" in fixer.skipped[0]
    # The long file was never sent to the LLM.
    assert all("# padding" not in p for p in fixer.llm.prompts)


def _fix_for(path, fixed_code):
    from src.fixer import CodeFix
    return CodeFix(file_path=str(path), original_code=path.read_text(), fixed_code=fixed_code,
                   strategy=FixStrategy.LAZY_IMPORT, description="test", line_start=1, line_end=1)


def test_apply_fixes_writes_valid_python(tmp_path):
    target = tmp_path / "a.py"
    target.write_text("import b\n")
    fixer = AutoFixer()

    result = fixer.apply_fixes([_fix_for(target, "def f():\n    import b\n")], dry_run=False)

    assert result["applied"] == [str(target)]
    assert target.read_text() == "def f():\n    import b\n"


def test_apply_fixes_refuses_invalid_python(tmp_path):
    """LLM output that doesn't parse (e.g. prose or a truncated reply) must not
    overwrite the user's file."""
    target = tmp_path / "a.py"
    target.write_text("import b\n")
    fixer = AutoFixer()

    result = fixer.apply_fixes([_fix_for(target, "Here is the fixed file:\ndef f(:")], dry_run=False)

    assert result["applied"] == []
    assert "not valid Python" in result["errors"][0]["error"]
    assert target.read_text() == "import b\n"
