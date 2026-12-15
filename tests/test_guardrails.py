"""Nothing may change a balance except the accounts, or carry on after a failed check."""

import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CODE_FOLDERS = ("engine/ripple_engine", "pipeline", "trials", "behaviour", "tools")
STOCK_FIELDS = {
    "households_savings",
    "households_debt",
    "households_arrears",
    "firms_net_financial",
    "government_debt",
    "rest_of_world_net",
}
NEVER_CAUGHT = {"AccountingError", "PopulationError", "Exception", "BaseException"}


def names_in(node: ast.AST) -> set[str]:
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name)} | {
        n.attr for n in ast.walk(node) if isinstance(n, ast.Attribute)
    }


def changes_stocks(source: str) -> bool:
    """Whether code builds a `Stocks` or sets one of its fields."""
    calls = [n for n in ast.walk(ast.parse(source)) if isinstance(n, ast.Call)]
    return any(
        "Stocks" in names_in(call.func) or {k.arg for k in call.keywords} & STOCK_FIELDS
        for call in calls
    )


def catches_failed_checks(source: str) -> bool:
    """Whether code catches a failed check, by name or with a catch-all."""
    handlers = [n for n in ast.walk(ast.parse(source)) if isinstance(n, ast.ExceptHandler)]
    return any(h.type is None or names_in(h.type) & NEVER_CAUGHT for h in handlers)


def test_only_the_accounts_change_stocks() -> None:
    files = sorted((ROOT / "engine" / "ripple_engine").rglob("*.py"))
    assert [f.name for f in files if changes_stocks(f.read_text())] == ["accounts.py"]


def test_failed_checks_are_never_caught() -> None:
    files = [f for folder in CODE_FOLDERS for f in sorted((ROOT / folder).rglob("*.py"))]
    assert [f.name for f in files if catches_failed_checks(f.read_text())] == []


@pytest.mark.parametrize(
    "source",
    ["s = Stocks(1, 2)", "s = accounts.Stocks(1)", "s = replace(s, government_debt=0.0)"],
)
def test_spots_changed_stocks(source: str) -> None:
    assert changes_stocks(source)


@pytest.mark.parametrize("caught", ["", " AccountingError", " (KeyError, a.PopulationError)"])
def test_spots_caught_checks(caught: str) -> None:
    assert catches_failed_checks(f"try:\n    f()\nexcept{caught}:\n    g()")
