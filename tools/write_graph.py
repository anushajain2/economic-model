"""Write the map of every number, its formula and its sources."""

from pathlib import Path

from ripple_engine.nodes import engine_graph

from pipeline.registry import load_registry

ROOT = Path(__file__).resolve().parents[1]
GRAPH_FILE = ROOT / "schemas" / "graph.json"


def render_graph() -> str:
    """The graph for the committed parameter registry."""
    return engine_graph(load_registry(ROOT / "params" / "registry.yaml")).to_json()


if __name__ == "__main__":
    GRAPH_FILE.write_text(render_graph())
