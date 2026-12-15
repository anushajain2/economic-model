"""Check reasoning written by a language model: only Ripple's own facts, and only known numbers."""

import math
import re
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from typing import Any

from ripple_engine.evidence import appeals_to_evidence

_NUMBER = re.compile(r"(?<![\w.])-?\$?\d[\d,]*(?:\.\d+)?\s?(?:%|percent\b|million\b|k\b)?", re.I)
_CLOSE = 0.01  # numbers may be rounded by this much
PERCENT = 100.0


@dataclass(frozen=True)
class FilterResult:
    ok: bool
    reason: str = ""


def evidence_filter(
    text: str, inputs: Mapping[str, Any], outputs: Mapping[str, Any]
) -> FilterResult:
    """Accept text that leans only on the facts given and the answers it explains.

    Appeals to studies, reports and the like fail. So does every figure that can't be matched,
    within 1%, to one of those facts or answers. A share may be written as a percentage, and money
    in thousands or millions. Whether answers are in range is checked where they are parsed.
    """
    if appeals_to_evidence(text):
        return FilterResult(False, "it appeals to evidence from outside the facts given")
    known = [*numbers_in(inputs), *numbers_in(outputs)]
    for match in _NUMBER.finditer(text):
        if not any(_same(value, fact) for value in _readings(match.group()) for fact in known):
            return FilterResult(False, f"{match.group().strip()!r} isn't among the facts given")
    return FilterResult(True)


def numbers_in(value: object) -> Iterator[float]:
    """Every number anywhere in nested data, those inside text included."""
    if isinstance(value, bool) or value is None:
        return
    if isinstance(value, int | float):
        yield float(value)
    elif isinstance(value, str):
        for match in _NUMBER.finditer(value):
            yield from _readings(match.group())
    elif isinstance(value, Mapping):
        for name, item in value.items():
            yield from numbers_in(name)
            yield from numbers_in(item)
    elif isinstance(value, Iterable):
        for item in value:
            yield from numbers_in(item)


def _readings(text: str) -> list[float]:
    """What a written number can stand for: 20% is 20 or 0.2."""
    plain = float(re.sub(r"[^\d.-]", "", text.split("%")[0]) or "nan")
    word = text.lower()
    if "%" in word or "percent" in word:
        return [plain, plain / PERCENT]
    if "million" in word:
        return [plain * 1e6]
    if word.endswith("k"):
        return [plain * 1e3]
    return [plain]


def _same(value: float, fact: float) -> bool:
    return math.isclose(value, fact, rel_tol=_CLOSE, abs_tol=1e-9)
