"""The engine must run unchanged in the browser, so its imports are restricted."""

import ast
import sys
from pathlib import Path

import pytest

ENGINE = Path(__file__).resolve().parents[1] / "engine" / "ripple_engine"
ALLOWED = sys.stdlib_module_names | {"numpy", "pydantic", "ripple_engine"}


def forbidden_imports(source: str) -> set[str]:
    """Top-level packages imported by `source` that the engine may not use."""
    found: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            found |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            found.add(node.module.split(".")[0])
    return found - ALLOWED


def test_engine_imports_only_allowed_packages() -> None:
    files = sorted(ENGINE.rglob("*.py"))
    assert files, "no engine files found"
    offenders = {str(f.relative_to(ENGINE)): forbidden_imports(f.read_text()) for f in files}
    assert {name: bad for name, bad in offenders.items() if bad} == {}


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("import numpy as np\nfrom pydantic import BaseModel\nimport math", set()),
        ("from . import types\nfrom ripple_engine.types import X", set()),
        ("import pandas as pd", {"pandas"}),
        ("def f():\n    from scipy.linalg import solve", {"scipy"}),
        ("from pipeline.sources import registry", {"pipeline"}),
    ],
)
def test_checker_spots_forbidden_imports(source: str, expected: set[str]) -> None:
    assert forbidden_imports(source) == expected
