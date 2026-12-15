"""Flag unexplained numbers in engine code.

Economic values must come from the parameter registry or the snapshot. Only 0 and 1 may be
written directly; unit conversions, tolerances and fixed codes live in `conventions.py`.
"""

import ast
import operator
import sys
from pathlib import Path

ENGINE = Path(__file__).resolve().parents[1] / "engine" / "ripple_engine"
EXEMPT = {"conventions.py"}
_ARITHMETIC = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul}


def find_numbers(source: str) -> list[tuple[int, str]]:
    """(line, number) for every number written out other than 0 and 1, in line order.

    Sums such as `1 + 1` count too.
    """
    expressions = [node for node in ast.walk(ast.parse(source)) if isinstance(node, ast.expr)]
    return sorted(
        (node.lineno, ast.unparse(node))
        for node in expressions
        if (value := _written_number(node)) is not None and abs(value) not in (0, 1)
    )


def _written_number(node: ast.expr) -> complex | None:
    """The value of a number, or of simple arithmetic on numbers alone."""
    if isinstance(node, ast.Constant):
        value = node.value
        return complex(value) if type(value) in (int, float, complex) else None  # type: ignore[arg-type]
    if isinstance(node, ast.BinOp) and type(node.op) in _ARITHMETIC:
        left, right = _written_number(node.left), _written_number(node.right)
        if left is not None and right is not None:
            return complex(_ARITHMETIC[type(node.op)](left, right))
    return None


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
