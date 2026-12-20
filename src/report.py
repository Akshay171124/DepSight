"""Run the analysis pipeline and build the JSON report (shared by the CLI and API)."""
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import networkx as nx

from .graph.analyzer import CycleAnalyzer, CycleInfo
from .graph.builder import DependencyGraphBuilder
from .scoring.severity import SeverityScore, SeverityScorer


@dataclass
class AnalysisResult:
    graph: nx.DiGraph
    cycles: List[CycleInfo]           # ordered by priority (level, then score)
    scores: Dict[int, SeverityScore]  # keyed by cycle_id


class ProjectTooLarge(ValueError):
    """The import graph is over the caller's limit (checked before the costly analysis)."""


def analyze_project(project_path: Path, exclude_tests: bool = False,
                    max_imports: Optional[int] = None) -> AnalysisResult:
    """Build the import graph, find cycles and score them.

    Betweenness centrality is O(files x imports), so callers analyzing untrusted
    uploads should pass max_imports.
    """
    graph = DependencyGraphBuilder(Path(project_path), exclude_tests=exclude_tests).build()
    if max_imports is not None and graph.number_of_edges() > max_imports:
        raise ProjectTooLarge(f"Project has {graph.number_of_edges()} internal imports; the limit is {max_imports}")
    cycles = CycleAnalyzer(graph).find_all_cycles()
    scores = SeverityScorer(graph).score_all_cycles(cycles) if cycles else {}
    cycles = sorted(cycles, key=lambda c: scores[c.cycle_id].priority_rank)
    return AnalysisResult(graph=graph, cycles=cycles, scores=scores)


def build_report(result: AnalysisResult, project_label: str) -> dict:
    """The JSON written by `cdd analyze -o` and returned by `POST /analyze`."""
    return {
        "project": project_label,
        "total_files": result.graph.number_of_nodes(),
        "total_imports": result.graph.number_of_edges(),
        "cycles": [
            {**cycle.to_dict(), "score": result.scores[cycle.cycle_id].to_dict()}
            for cycle in result.cycles
        ],
    }
