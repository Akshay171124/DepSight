"""Tests for SeverityScorer and its agreement with CycleAnalyzer."""
import networkx as nx

from src.graph.analyzer import CycleAnalyzer, SeverityLevel
from src.scoring.severity import SeverityScorer


def _graph():
    graph = nx.DiGraph()
    graph.add_edges_from([("a", "b"), ("b", "a")])                          # 2 files: low
    graph.add_edges_from([("c", "d"), ("d", "e"), ("e", "c")])              # 3 files: medium
    graph.add_edges_from([("p", "q"), ("q", "r"), ("r", "s"), ("s", "t"), ("t", "p")])  # 5: critical
    graph.add_nodes_from(f"x{i}" for i in range(40))                        # keep centrality low
    return graph


def test_scorer_level_matches_analyzer_level():
    """There is one severity level per cycle: the scorer reports the analyzer's."""
    graph = _graph()
    cycles = CycleAnalyzer(graph).find_all_cycles()
    scores = SeverityScorer(graph).score_all_cycles(cycles)

    assert {c.severity for c in cycles} == {SeverityLevel.LOW, SeverityLevel.MEDIUM, SeverityLevel.CRITICAL}
    for cycle in cycles:
        assert scores[cycle.cycle_id].overall == cycle.severity


def test_priority_rank_orders_by_level_then_score():
    graph = _graph()
    cycles = CycleAnalyzer(graph).find_all_cycles()
    scores = SeverityScorer(graph).score_all_cycles(cycles)

    by_rank = sorted(cycles, key=lambda c: scores[c.cycle_id].priority_rank)
    assert [c.severity for c in by_rank] == [SeverityLevel.CRITICAL, SeverityLevel.MEDIUM, SeverityLevel.LOW]
