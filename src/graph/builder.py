"""Dependency graph construction from parsed imports."""
import networkx as nx
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional

from ..parser import ImportExtractor, ModuleResolver


@dataclass 
class DependencyEdge:
    """An edge in the dependency graph."""
    source: str           # Importing file
    target: str           # Imported file
    import_type: str      # 'import', 'from', 'relative'
    is_type_checking: bool = False
    is_local: bool = False
    line_number: int = 0
    names: list[str] = field(default_factory=list)


TEST_DIR_NAMES = {"tests", "test"}


def is_test_file(rel_path: Path) -> bool:
    """True for files in a tests/ or test/ directory, test_*.py, *_test.py and conftest.py."""
    name = rel_path.name
    return (
        any(part in TEST_DIR_NAMES for part in rel_path.parts[:-1])
        or name.startswith("test_")
        or name.endswith("_test.py")
        or name == "conftest.py"
    )


class DependencyGraphBuilder:
    """Builds a directed dependency graph from Python files."""
    
    def __init__(self, project_root: Path, exclude_tests: bool = False):
        self.project_root = project_root.resolve()
        self.resolver = ModuleResolver(project_root)
        self.exclude_tests = exclude_tests
        self.graph = nx.DiGraph()
        self.edges: list[DependencyEdge] = []
    
    def _included(self, path: Path) -> bool:
        return not (self.exclude_tests and is_test_file(path.relative_to(self.project_root)))
    
    def build(self) -> nx.DiGraph:
        """Build the complete dependency graph."""
        python_files = [f for f in self.resolver.get_all_python_files() if self._included(f)]
        
        # Add all files as nodes
        for file_path in python_files:
            rel_path = str(file_path.relative_to(self.project_root))
            self.graph.add_node(rel_path, path=str(file_path))
        
        # Extract imports and add edges
        for file_path in python_files:
            self._process_file(file_path)
        
        return self.graph
    
    def _process_file(self, file_path: Path) -> None:
        """Process a single file and add its import edges."""
        rel_source = str(file_path.relative_to(self.project_root))
        
        extractor = ImportExtractor(file_path, self.project_root)
        imports = extractor.extract()
        
        for imp in imports:
            resolved = self.resolver.resolve(imp.module, file_path, level=imp.level)
            targets = [resolved] if resolved.is_internal and resolved.resolved_path else []
            if imp.names:  # from X import a  ->  X/a.py too, when a is a submodule
                targets += self.resolver.resolve_submodules(imp.module, file_path, imp.level, imp.names)

            for target in targets:
                if self._included(target.resolved_path):
                    self._add_edge(rel_source, target.resolved_path, imp)

    def _add_edge(self, rel_source: str, target_path: Path, imp) -> None:
        rel_target = str(target_path.relative_to(self.project_root))
        if rel_target == rel_source:
            return  # `from . import x` inside pkg/__init__.py resolving to itself
        self.edges.append(DependencyEdge(
            source=rel_source,
            target=rel_target,
            import_type='relative' if imp.is_relative else 'from' if imp.names else 'import',
            is_type_checking=imp.is_type_checking,
            is_local=imp.is_local,
            line_number=imp.line_number,
            names=imp.names,
        ))
        self.graph.add_edge(
            rel_source,
            rel_target,
            type_checking=imp.is_type_checking,
            local=imp.is_local,
            line=imp.line_number,
        )

    def get_edge_info(self, source: str, target: str) -> Optional[DependencyEdge]:
        """Get detailed info about an edge."""
        for edge in self.edges:
            if edge.source == source and edge.target == target:
                return edge
        return None
