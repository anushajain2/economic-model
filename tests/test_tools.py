import json
from pathlib import Path

import pytest

from tools.engine_numbers import find_numbers, find_numbers_in_engine
from tools.write_graph import GRAPH_FILE, render_graph
from tools.write_schemas import SCHEMAS, render

ROOT = Path(__file__).resolve().parents[1]


def test_committed_schemas_match_the_code() -> None:
    for relative_path, model in SCHEMAS.items():
        committed = (ROOT / relative_path).read_text()
        assert committed == render(model), "run `make schemas`"
        assert json.loads(committed)["title"] == model.__name__


def test_committed_graph_matches_the_code() -> None:
    assert GRAPH_FILE.read_text() == render_graph(), "run `make schemas`"


@pytest.mark.parametrize(
    ("source", "lines"),
    [
        ("x = 0.35", [1]),
        ("def f(a: float = 0.5) -> float:\n    return a * 2", [1, 2]),
        ("y = x[:, 2]", [1]),
        ("x = -0.5", [1]),
        ("x = 1 + 1", [1]),
        ("x = 0 + 1 - 1.0 + 0.0", []),
        ("flag = True\nname = '35'", []),
    ],
)
def test_number_check(source: str, lines: list[int]) -> None:
    assert [line for line, _ in find_numbers(source)] == lines


def test_engine_has_no_unexplained_numbers() -> None:
    assert find_numbers_in_engine() == []
