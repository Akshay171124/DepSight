"""The graph HTML embeds file names from the analyzed project."""
import networkx as nx

from src.visualization.graph_viz import DependencyVisualizer


def test_file_names_cannot_close_the_script_block(tmp_path):
    evil = "x</script><img src=x onerror=alert(1)>/a.py"  # a folder may be named "x<"
    g = nx.DiGraph()
    g.add_edge(evil, "b.py", line=1)
    out = DependencyVisualizer(g).generate_html(tmp_path / "g.html")
    html = out.read_text()
    assert "</script><img" not in html
    assert "<\\/script><img" in html  # still present, as an escaped JS string
