"""Flag unexplained numbers in engine code.

Economic values must come from the parameter registry or the snapshot. Only 0 and 1 may be
written directly; unit conversions, tolerances and fixed codes live in `conventions.py`.
"""

import ast
import sys
from pathlib import Path

ENGINE = Path(__file__).resolve().parents[1] / "engine" / "ripple_engine"
EXEMPT = {"conventions.py"}


def find_numbers(source: str) -> list[tuple[int, str]]:
    """(line, number) for every numeric literal other than 0 and 1, in line order."""
    return sorted(
        (node.lineno, repr(node.value))
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Constant)
        and isinstance(node.value, int | float | complex)
        and not isinstance(node.value, bool)
        and node.value not in (0, 1)
    )


def find_numbers_in_engine() -> list[str]:
    """`file:line: number` for every unexplained number in the engine."""
    return [
        f"{path.relative_to(ENGINE)}:{line}: {number}"
        for path in sorted(ENGINE.rglob("*.py"))
        if path.name not in EXEMPT
        for line, number in find_numbers(path.read_text())
    ]


if __name__ == "__main__":
    if problems := find_numbers_in_engine():
        sys.exit("Unexplained numbers in the engine:\n" + "\n".join(problems))
