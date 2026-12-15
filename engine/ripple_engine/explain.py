"""Explain a number in plain English.

Text is written with placeholders such as {{n1}}; the engine's own values are filled in last.
A language model may write the text, but it never sees a value and can't add one.
"""

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import zip_longest
from typing import Literal, Protocol

from ripple_engine import templates
from ripple_engine.conventions import (
    CENTRAL_FIGURES,
    LARGE_NUMBERS,
    MAX_NARRATION_WORDS,
    MONEY_TOLERANCE_DOLLARS,
    MONEY_TOLERANCE_RELATIVE,
    PERCENT,
    TOP_ASSUMPTIONS,
    TOP_CAUSES,
    Unit,
)
from ripple_engine.evidence import appeals_to_evidence
from ripple_engine.trace import EVERY, Graph, NodeKind, RunValues, chain, inputs_at, resolve

type Kind = NodeKind

_DOLLARS = (Unit.DOLLARS, Unit.DOLLARS_PER_QUARTER, Unit.DOLLARS_PER_WEEK)


class ModelUnavailableError(Exception):
    """The language model can't be reached or is over its limit."""


class LanguageModel(Protocol):
    """Anything that can turn a request into text. The engine itself never uses a network."""

    def complete(self, request: dict[str, object]) -> str: ...


@dataclass(frozen=True)
class NarrationNode:
    """One number in an explanation. value: its change from the baseline; 0 if unchanged."""

    key: str
    id: str
    label: str
    unit: Unit | None
    formula_words: str
    value: float

    @property
    def placeholder(self) -> str:
        return f"{{{{{self.key}}}}}"

    @property
    def direction(self) -> str:
        return templates.FELL if self.value < 0 else templates.ROSE


@dataclass(frozen=True)
class Subgraph:
    """What an explanation may mention.

    causal: whether `inputs` are measured causes, rather than what the number is computed from.
    """

    result: NarrationNode
    inputs: tuple[NarrationNode, ...]
    assumptions: tuple[NarrationNode, ...]
    kind: Kind
    causal: bool

    def nodes(self) -> tuple[NarrationNode, ...]:
        return (self.result, *self.inputs, *self.assumptions)


@dataclass(frozen=True)
class CheckResult:
    ok: bool
    reason: str | None


@dataclass(frozen=True)
class Narration:
    """Text with placeholders, and who wrote it."""

    text: str
    source: Literal["model", "template"]


# --- choosing what to mention ---


def subgraph_for_narration(
    graph: Graph,
    values: RunValues,
    node_id: str,
    quarter: int,
    top_causes: int = TOP_CAUSES,
    top_assumptions: int = TOP_ASSUMPTIONS,
    contributions: Mapping[str, float] | None = None,
    influential: Sequence[str] = (),
) -> Subgraph:
    """The number, the inputs that changed most and the main assumptions behind it.

    influential: ids of the assumptions known to move the number most, which come first. The
    nearest follow.

    contributions: measured effect of each cause, by id. Without them the inputs are only
    what the number was computed from, and the text may not call them causes.
    """
    template = resolve(graph, node_id).template
    if contributions is None:
        moved = _changed_inputs(graph, values, node_id, quarter)
    else:
        ranked = sorted(contributions, key=lambda name: -abs(contributions[name]))
        moved = [(name, quarter) for name in ranked if _change(values, name, quarter) != 0]
    unmeasured = ("assumption", "reasoning")
    behind = [node.id for node in chain(graph, node_id) if node.template.kind in unmeasured]
    place = {name: number for number, name in enumerate(influential)}
    behind.sort(key=lambda name: place.get(name, len(place)))
    chosen = [(node_id, quarter), *moved[:top_causes]]
    chosen += [(name, quarter) for name in behind if name != node_id][:top_assumptions]
    nodes = []
    for number, (name, when) in enumerate(chosen, start=1):
        described = resolve(graph, name).template
        is_number = described.kind == "computed"
        nodes.append(
            NarrationNode(
                key=f"n{number}",
                id=name,
                label=values.label(name),
                unit=described.unit,
                formula_words=described.formula_words,
                value=_change(values, name, when) if is_number else 0.0,
            )
        )
    split = 1 + len(moved[:top_causes])
    return Subgraph(
        result=nodes[0],
        inputs=tuple(nodes[1:split]),
        assumptions=tuple(nodes[split:]),
        kind=template.kind,
        causal=contributions is not None,
    )


def _changed_inputs(
    graph: Graph, values: RunValues, node_id: str, quarter: int
) -> list[tuple[str, int]]:
    """Inputs that changed, as (id, quarter).

    Different inputs can have different units, so they aren't ranked against each other: each
    takes a turn in the formula's order, offering its biggest change first.
    """
    turns = []
    for name, when in inputs_at(graph, node_id, quarter):
        if resolve(graph, name).template.kind != "computed":
            continue
        members = values.members(name.removesuffix(f".{EVERY}")) if name.endswith(EVERY) else [name]
        changes = {member: abs(_change(values, member, when)) for member in members}
        ranked = sorted(members, key=lambda member: -changes[member])
        turns.append([(member, when) for member in ranked if changes[member] > 0])
    return [item for turn in zip_longest(*turns) for item in turn if item is not None]


def _change(values: RunValues, node_id: str, quarter: int) -> float:
    """Scenario minus baseline, or 0 when the gap is only rounding."""
    change = values.value(node_id, "diff", quarter)
    size = abs(values.value(node_id, "baseline", quarter))
    negligible = MONEY_TOLERANCE_RELATIVE * size
    if values.unit(node_id) in _DOLLARS:
        negligible = max(negligible, MONEY_TOLERANCE_DOLLARS)
    return change if abs(change) > negligible else 0.0


# --- checking text ---

_PLACEHOLDER = re.compile(r"\{\{(n\d+)\}\}")
_NUMBER_WORDS = re.compile(
    r"\b(?:two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|\w+teen|twenty|thirty"
    r"|forty|fifty|sixty|seventy|eighty|ninety|dozens?|hundreds?|thousands?|millions?"
    r"|billions?|trillions?|half|halved|halves|twice|doubled?|doubles|tripled?|triples"
    r"|percent|per cent|percentage)\b",
    re.IGNORECASE,
)
_CAUSE_WORDS = re.compile(
    r"\b(?:because|due to|caused?|causes|causing|led to|leads to|driven by|drove|thanks to"
    r"|as a result|result of|owing to)\b",
    re.IGNORECASE,
)
_RISING = r"rose|rises?|risen|grew|grows?|grown|increase[sd]?|climb(?:s|ed)?|gain(?:s|ed)?"
_FALLING = r"fell|falls?|fallen|drop(?:s|ped)?|decline[sd]?|decrease[sd]?|shr[aiu]nks?|lost|loses?"
_DIRECTIONS = re.compile(rf"\b(?:(?P<up>{_RISING})|(?P<down>{_FALLING}))\b", re.IGNORECASE)


def check_narration(
    text: str, subgraph: Subgraph, max_words: int = MAX_NARRATION_WORDS
) -> CheckResult:
    """Reject text that could mislead: the first problem found is the reason."""
    reason = _problem(text, subgraph, max_words)
    return CheckResult(ok=reason is None, reason=reason)


def _problem(text: str, subgraph: Subgraph, max_words: int) -> str | None:
    if not text.strip():
        return "the text is empty"
    if len(text.split()) > max_words:
        return f"the text has more than {max_words} words"
    known = {node.key for node in subgraph.nodes()}
    if unknown := [key for key in _PLACEHOLDER.findall(text) if key not in known]:
        return f"{unknown[0]} isn't one of the numbers given"
    # Names such as "Grade 12 teachers" may hold digits or words that are otherwise banned.
    unnamed = text
    for label in sorted({node.label for node in subgraph.nodes()}, key=len, reverse=True):
        unnamed = re.sub(re.escape(label), " ", unnamed, flags=re.IGNORECASE)
    words = _PLACEHOLDER.sub(" ", unnamed)
    checks = (
        ("{" in words or "}" in words, "a placeholder is malformed"),
        (any(c.isnumeric() for c in words), "a digit appears outside a placeholder"),
        (re.search(r"[%$£€]", words) is not None, "a symbol is written next to a number"),
        (_NUMBER_WORDS.search(words) is not None, "a number word appears"),
        (appeals_to_evidence(words), "the text appeals to outside evidence"),
        (
            not subgraph.causal and _CAUSE_WORDS.search(words) is not None,
            "the text claims a cause that wasn't measured",
        ),
        (_wrong_direction(unnamed, subgraph), "the text gives the wrong direction of change"),
    )
    return next((reason for failed, reason in checks if failed), None)


def _wrong_direction(text: str, subgraph: Subgraph) -> bool:
    """Whether the last verb before any number says it rose when it fell, or the reverse."""
    changes = {node.key: node.value for node in subgraph.nodes()}
    position = 0
    for number in _PLACEHOLDER.finditer(text):
        verbs = list(_DIRECTIONS.finditer(text, position, number.start()))
        if verbs and (verbs[-1]["up"] is not None) != (changes[number[1]] > 0):
            return True
        position = number.end()
    return False


# --- writing text ---


def narrate(subgraph: Subgraph, model: LanguageModel | None) -> Narration:
    """Text with placeholders, from the model if it passes the check within two tries.

    Sources and unchanged numbers have nothing to interpret, so they always use a template.
    """
    template = Narration(_from_template(subgraph), "template")
    if model is None or subgraph.kind != "computed" or subgraph.result.value == 0:
        return template
    request = _request(subgraph)
    for _ in ("first try", "retry"):
        try:
            text = model.complete(request)
        except ModelUnavailableError:
            return template
        result = check_narration(text, subgraph)
        if result.ok:
            return Narration(text, "model")
        request = request | {"problem": result.reason}
    return template


def _request(subgraph: Subgraph) -> dict[str, object]:
    """What the model is told. It never includes a value."""

    def describe(node: NarrationNode) -> dict[str, object]:
        return {
            "placeholder": node.placeholder,
            "label": node.label,
            "unit": node.unit,
            "formula": node.formula_words,
            "direction": node.direction,
        }

    return {
        "result": describe(subgraph.result),
        "inputs": [describe(node) for node in subgraph.inputs],
        "assumptions": [node.label for node in subgraph.assumptions],
        "inputs_are_measured_causes": subgraph.causal,
    }


def _from_template(subgraph: Subgraph) -> str:
    result = subgraph.result
    if subgraph.kind != "computed":
        return templates.SOURCES[subgraph.kind].format(label=result.label)
    if result.value == 0:
        text = templates.UNCHANGED.format(label=result.label)
    else:
        text = templates.CHANGED.format(
            label=result.label, direction=result.direction, value=result.placeholder
        )
        if subgraph.inputs:
            parts = _join(
                [
                    templates.PART.format(
                        label=_mid_sentence(node.label),
                        direction=node.direction,
                        value=node.placeholder,
                    )
                    for node in subgraph.inputs
                ]
            )
            link = templates.BECAUSE if subgraph.causal else templates.WORKED_OUT_FROM
            text += link.format(parts=parts)
    if subgraph.assumptions:
        labels = "; ".join(_mid_sentence(node.label) for node in subgraph.assumptions)
        text += templates.ASSUMPTIONS.format(labels=labels)
    return text


def _mid_sentence(label: str) -> str:
    """Lowercase the first letter, unless it starts an abbreviation such as AI."""
    if re.match(r"[A-Z]{2}", label):
        return label
    return label[:1].lower() + label[1:]


def _join(parts: list[str]) -> str:
    return parts[0] if len(parts) == 1 else f"{', '.join(parts[:-1])}, and {parts[-1]}"


def explain(subgraph: Subgraph, model: LanguageModel | None) -> str:
    """The finished explanation. Directions are in words, so numbers are shown without signs."""
    values = {node.key: abs(node.value) for node in subgraph.nodes()}
    units = {node.key: node.unit for node in subgraph.nodes()}
    return fill_placeholders(narrate(subgraph, model).text, values, units)


# --- putting the numbers in ---


def fill_placeholders(
    text: str,
    values: Mapping[str, float],
    units: Mapping[str, Unit | None],
    figures: int = CENTRAL_FIGURES,
) -> str:
    """Replace each placeholder with its value, rounded and with its unit.

    This is the only place where numbers are formatted. figures: significant figures.
    """
    return _PLACEHOLDER.sub(
        lambda match: _format_change(values[match[1]], units[match[1]], figures), text
    )


def _format_change(value: float, unit: Unit | None, figures: int) -> str:
    """A change in words: changes in shares are percentage points, and so on."""
    if unit in _DOLLARS:
        return ("-$" if value < 0 else "$") + _format_number(abs(value), figures)
    if unit is Unit.FRACTION:
        return f"{_format_number(value * PERCENT, figures)} percentage points"
    if unit is Unit.PRICE_INDEX:
        return f"{_format_number(value * PERCENT, figures)}% of the base-year level"
    suffix = {
        Unit.HOURS_PER_QUARTER: " hours",
        Unit.WEEKS: " weeks",
        Unit.QUARTERS: " quarters",
        Unit.YEARS: " years",
    }
    return _format_number(value, figures) + ("" if unit is None else suffix.get(unit, ""))


def _format_number(value: float, figures: int) -> str:
    """`figures` significant figures, with words for millions and above: 36.5 million."""
    if value == 0:
        return "0"
    rounded = round(value, figures - 1 - math.floor(math.log10(abs(value))))
    scale, word = next(
        ((size, f" {name}") for size, name in LARGE_NUMBERS if abs(rounded) >= size), (1.0, "")
    )
    scaled = rounded / scale
    decimals = max(0, figures - 1 - math.floor(math.log10(abs(scaled))))
    text = f"{scaled:,.{decimals}f}"
    return (text.rstrip("0").rstrip(".") if decimals else text) + word
