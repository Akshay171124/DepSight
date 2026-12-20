"""Import forms and project layouts the graph builder must resolve."""
from pathlib import Path

from src.graph.analyzer import CycleAnalyzer
from src.graph.builder import DependencyGraphBuilder


def write(root: Path, files: dict) -> None:
    for rel, text in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)


def edges(root: Path) -> set:
    return set(DependencyGraphBuilder(root).build().edges)


def test_from_package_import_submodule(temp_project):
    write(temp_project, {
        "pkg/__init__.py": "",
        "pkg/a.py": "from pkg import b\n",
        "pkg/b.py": "from pkg import a\n",
    })
    e = edges(temp_project)
    assert ("pkg/a.py", "pkg/b.py") in e
    assert ("pkg/a.py", "pkg/__init__.py") in e  # __init__ still runs first
    assert len(CycleAnalyzer(DependencyGraphBuilder(temp_project).build()).find_all_cycles()) == 1


def test_from_dot_import_sibling(temp_project):
    write(temp_project, {
        "pkg/__init__.py": "",
        "pkg/a.py": "from . import b\n",
        "pkg/b.py": "from . import a\n",
    })
    assert {("pkg/a.py", "pkg/b.py"), ("pkg/b.py", "pkg/a.py")} <= edges(temp_project)


def test_from_dot_import_sibling_without_init(temp_project):
    write(temp_project, {
        "ns/a.py": "from . import b\n",
        "ns/b.py": "x = 1\n",
    })
    assert ("ns/a.py", "ns/b.py") in edges(temp_project)


def test_from_import_names_that_are_not_modules(temp_project):
    write(temp_project, {
        "pkg/__init__.py": "VALUE = 1\n",
        "pkg/a.py": "from pkg import VALUE\n",
    })
    assert edges(temp_project) == {("pkg/a.py", "pkg/__init__.py")}


def test_src_layout(temp_project):
    write(temp_project, {
        "src/app/__init__.py": "",
        "src/app/models.py": "from app.services import run\n",
        "src/app/services.py": "import app.models\n",
        "setup.py": "",
    })
    assert {("src/app/models.py", "src/app/services.py"),
            ("src/app/services.py", "src/app/models.py")} <= edges(temp_project)


def test_root_is_the_package_itself(temp_project):
    # Pointing the tool at mypkg/ while its code says `from mypkg.x import ...`
    write(temp_project, {
        "mypkg/__init__.py": "",
        "mypkg/x.py": "from mypkg.y import f\n",
        "mypkg/y.py": "from mypkg import x\n",
    })
    e = edges(temp_project / "mypkg")
    assert {("x.py", "y.py"), ("y.py", "x.py")} <= e


def test_parent_root_does_not_pull_in_outside_files(temp_project):
    write(temp_project, {
        "mypkg/__init__.py": "",
        "mypkg/x.py": "import sibling\n",
        "sibling.py": "",
    })
    assert edges(temp_project / "mypkg") == set()
