"""Where every number comes from: a map of all calculations, and the values of each run.

A node is one kind of number. Its id is dotted and may end in a key, as in
`prices.industry.{industry}`. An input to a node is written as:
    a.b.{industry}   the value for the same industry as the node
    a.b.*            the values for every industry
    a.b@previous     last quarter's value, or the node's `start` before the first quarter
"""

import io
import json
import re
from collections import deque
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from functools import cache
from graphlib import CycleError, TopologicalSorter
from types import MappingProxyType
from typing import Literal

import numpy as np

from ripple_engine.conventions import (
    DOTTED_ID_PATTERN,
    ENGINE_VERSION,
    FIXED_KEYS,
    FloatArray,
    Unit,
)
from ripple_engine.types import Meta, RegistryEntry, RunResult, Series, read_only

type NodeKind = Literal["computed", "data", "trial", "reasoning", "assumption"]
type LeafKind = Literal["data", "trial", "reasoning", "assumption"]
type View = Literal["baseline", "scenario", "diff"]

EVERY = "*"
_PREVIOUS = "@previous"
_ATTRIBUTE = "trace_template"


class TraceError(Exception):
    """A number without a complete, correct description."""


@dataclass(frozen=True)
class LeafRef:
    """Where a chain ends: a snapshot array, trial, reasoning file, law or named assumption."""

    kind: LeafKind
    ref: str
    url: str | None


@dataclass(frozen=True)
class NodeTemplate:
    """What one kind of number is and what it is computed from.

    start: leaves that supply the value just before the first quarter.
    """

    id_pattern: str
    label: str
    unit: Unit | None
    formula_words: str
    formula_tex: str | None = None
    inputs: tuple[str, ...] = ()
    start: tuple[str, ...] = ()
    kind: NodeKind = "computed"
    leaf: LeafRef | None = None

    def __post_init__(self) -> None:
        _split(self.id_pattern)

    @property
    def family(self) -> str:
        """The id without its key."""
        return _split(self.id_pattern)[0]

    @property
    def key(self) -> str | None:
        return _split(self.id_pattern)[1]


@cache  # asked for every number in every quarter
def _split(pattern: str) -> tuple[str, str | None]:
    """`a.b.{industry}` -> (`a.b`, `industry`); `a.b` -> (`a.b`, None)."""
    match = re.fullmatch(r"(?P<family>[^{}*]+?)(?:\.\{(?P<key>[a-z_]+)\})?", pattern)
    if match is None or not re.fullmatch(DOTTED_ID_PATTERN, match["family"]):
        raise TraceError(f"not a valid node pattern: {pattern!r}")
    return match["family"], match["key"]


# --- describing calculations ---


def traced[**P, R](
    id_pattern: str,
    *,
    label: str,
    unit: Unit,
    formula_words: str,
    formula_tex: str | None = None,
    inputs: tuple[str, ...] = (),
    start: tuple[str, ...] = (),
) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """Attach a description to a function. The function itself is returned unchanged."""
    template = NodeTemplate(id_pattern, label, unit, formula_words, formula_tex, inputs, start)

    def attach(function: Callable[P, R]) -> Callable[P, R]:
        setattr(function, _ATTRIBUTE, template)
        return function

    return attach


def template_of(function: Callable[..., object]) -> NodeTemplate:
    """The description attached by `traced`."""
    template = getattr(function, _ATTRIBUTE, None)
    if not isinstance(template, NodeTemplate):
        raise TraceError(f"{getattr(function, '__name__', function)} has no description")
    return template


def leaf(
    node_id: str, label: str, unit: Unit | None, kind: LeafKind, ref: str, url: str | None = None
) -> NodeTemplate:
    """A node where chains end."""
    return NodeTemplate(node_id, label, unit, label, kind=kind, leaf=LeafRef(kind, ref, url))


def parameter_leaf(entry: RegistryEntry) -> NodeTemplate:
    """A parameter. A placeholder counts as an assumption, whatever it will rest on later."""
    kind: LeafKind = "data"
    if entry.placeholder:
        kind = "assumption"
    elif entry.basis == "reasoning":
        kind = "reasoning"
    return leaf(f"parameter.{entry.id}", entry.label, None, kind, entry.reference)


# --- the graph ---


@dataclass(frozen=True)
class Graph:
    """Every node, by family. Built and checked by `build_graph`."""

    nodes: Mapping[str, NodeTemplate]

    def leaves(self) -> list[NodeTemplate]:
        return [node for node in self.nodes.values() if node.kind != "computed"]

    def to_json(self) -> str:
        """The whole graph as JSON, always in the same order."""
        nodes = [
            {
                "id": node.id_pattern,
                "label": node.label,
                "unit": node.unit,
                "kind": node.kind,
                "formula_words": node.formula_words,
                "formula_tex": node.formula_tex,
                "inputs": node.inputs,
                "start": node.start,
                "leaf": node.leaf
                and {"kind": node.leaf.kind, "ref": node.leaf.ref, "url": node.leaf.url},
            }
            for node in self.nodes.values()
        ]
        return json.dumps({"engine": ENGINE_VERSION, "nodes": nodes}, indent=1) + "\n"


def build_graph(templates: Iterable[NodeTemplate]) -> Graph:
    """Check every link and return the graph.

    Invariants: every input exists; nothing depends on itself within a quarter; whatever is
    used from last quarter has a starting value. So every chain ends at leaves.
    """
    nodes: dict[str, NodeTemplate] = {}
    for node in sorted(templates, key=lambda item: item.id_pattern):
        if node.family in nodes:
            raise TraceError(f"{node.family} is described twice")
        nodes[node.family] = node
    within_quarter: dict[str, set[str]] = {}
    for family, node in nodes.items():
        if (node.kind == "computed") != bool(node.inputs):
            raise TraceError(f"{family}: calculations have inputs and sources have none")
        for start in node.start:
            if start not in nodes or nodes[start].kind == "computed":
                raise TraceError(f"{family} must start from a source, not {start}")
        within_quarter[family] = set()
        for reference in node.inputs:
            target, previous = _check_input(nodes, node, reference)
            if not previous:
                within_quarter[family].add(target.family)
    try:
        TopologicalSorter(within_quarter).prepare()
    except CycleError as error:
        raise TraceError(f"numbers depend on each other in a circle: {error.args[1]}") from error
    return Graph(MappingProxyType(nodes))


def _check_input(
    nodes: Mapping[str, NodeTemplate], node: NodeTemplate, reference: str
) -> tuple[NodeTemplate, bool]:
    """The node an input refers to, and whether it is last quarter's value."""
    name = reference.removesuffix(_PREVIOUS)
    every = name.endswith(f".{EVERY}")
    family, key = (name.removesuffix(f".{EVERY}"), None) if every else _split(name)
    if family not in nodes:
        raise TraceError(f"{node.id_pattern} uses {reference}, which doesn't exist")
    target = nodes[family]
    matches = target.key is not None if every else key == target.key
    if not matches or (key is not None and key != node.key):
        raise TraceError(f"{node.id_pattern} can't use {reference}: the keys don't match")
    previous = name != reference
    if previous and not target.start:
        raise TraceError(f"{node.id_pattern} uses {reference}, which has no start")
    return target, previous


@dataclass(frozen=True)
class ResolvedNode:
    """A node for one key. `uses` pairs each id with whether it is last quarter's value."""

    id: str
    template: NodeTemplate
    uses: tuple[tuple[str, bool], ...]

    @property
    def inputs(self) -> tuple[str, ...]:
        return tuple(name for name, previous in self.uses if not previous)

    @property
    def previous(self) -> tuple[str, ...]:
        return tuple(name for name, previous in self.uses if previous)

    @property
    def start(self) -> tuple[str, ...]:
        return self.template.start


def _find(graph: Graph, node_id: str) -> tuple[NodeTemplate, str | None]:
    """The template for an id, and the id's key if it has one."""
    if (node := graph.nodes.get(node_id)) is not None and node.key is None:
        return node, None
    family, _, code = node_id.rpartition(".")
    if (node := graph.nodes.get(family)) is not None and node.key is not None:
        return node, code
    raise TraceError(f"no number has the id {node_id}")


def resolve(graph: Graph, node_id: str) -> ResolvedNode:
    """The node for one id. A key of `*` stands for every industry, category and so on."""
    template, code = _find(graph, node_id)
    names = [
        reference if code is None else reference.replace(f"{{{template.key}}}", code)
        for reference in template.inputs
    ]
    uses = tuple((name.removesuffix(_PREVIOUS), name.endswith(_PREVIOUS)) for name in names)
    return ResolvedNode(node_id, template, uses)


def chain(graph: Graph, node_id: str) -> list[ResolvedNode]:
    """The node and everything behind it, nearest first, each id once."""
    found: dict[str, ResolvedNode] = {}
    queue = deque([node_id])
    while queue:
        current = queue.popleft()
        if current not in found:
            found[current] = node = resolve(graph, current)
            queue.extend((*node.inputs, *node.previous, *node.start))
    return list(found.values())


def inputs_at(graph: Graph, node_id: str, quarter: int) -> list[tuple[str, int]]:
    """What a number in one quarter was computed from, as (id, quarter) pairs.

    Last quarter's values become starting values when there is no earlier quarter, so
    stepping back repeatedly always ends at sources.
    """
    steps: list[tuple[str, int]] = []
    for name, previous in resolve(graph, node_id).uses:
        if not previous:
            steps.append((name, quarter))
        elif quarter > 0:
            steps.append((name, quarter - 1))
        else:
            steps += [(start, 0) for start in resolve(graph, name).start]
    return list(dict.fromkeys(steps))


# --- recording a run ---


@dataclass(frozen=True)
class Recorder:
    """Values so far by family, one entry per quarter. Recording returns a new recorder."""

    values: Mapping[str, tuple[FloatArray, ...]] = field(
        default_factory=lambda: MappingProxyType({})
    )


def record(
    recorder: Recorder, template: NodeTemplate, value: FloatArray | float, quarter: int
) -> Recorder:
    """Add one quarter's value: a number, or one number per key."""
    family, stored = template.family, read_only(np.array(value, dtype=np.float64))
    so_far = recorder.values.get(family, ())
    if quarter != len(so_far):
        problem = "twice" if quarter < len(so_far) else "after a gap"
        raise TraceError(f"{family} was recorded {problem} in quarter {quarter}")
    if stored.ndim != (template.key is not None):
        raise TraceError(f"{family} has the wrong shape: {stored.shape}")
    if not np.isfinite(stored).all():
        raise TraceError(f"{family} isn't finite in quarter {quarter}")
    return Recorder(MappingProxyType({**recorder.values, family: (*so_far, stored)}))


def close_quarter(recorder: Recorder, templates: Iterable[NodeTemplate], quarter: int) -> None:
    """Raise unless every described number has been recorded up to this quarter."""
    expected = {template.family for template in templates}
    missing = sorted(name for name in expected if len(recorder.values.get(name, ())) != quarter + 1)
    if missing:
        raise TraceError(f"quarter {quarter} has no value for {', '.join(missing)}")


def collect(recorder: Recorder) -> Series:
    """Everything recorded, by quarter and key."""
    return Series({name: np.array(values) for name, values in recorder.values.items()})


# --- reading a run ---

_KEY_CODES = {
    "industry": "industries",
    "occupation": "occupations",
    "category": "spending_categories",
    "state": "states",
}


def key_codes(meta: Meta) -> dict[str, dict[str, tuple[int, str]]]:
    """For each kind of key, the position and label of every code."""
    return {
        key: {item.code.lower(): (i, item.label) for i, item in enumerate(getattr(meta, name))}
        for key, name in _KEY_CODES.items()
    } | {
        key: {code: (i, label) for i, (code, label) in enumerate(items)}
        for key, items in FIXED_KEYS.items()
    }


class RunValues:
    """A run's values and labels by node id."""

    def __init__(self, result: RunResult, meta: Meta, graph: Graph) -> None:
        self._views: dict[View, Series] = {
            "baseline": result.baseline,
            "scenario": result.scenario,
            "diff": result.diff,
        }
        self._graph = graph
        self._codes = key_codes(meta)

    def node_ids(self) -> list[str]:
        """Every id with a value in this run."""
        return [node_id for family in self._views["baseline"] for node_id in self.members(family)]

    def members(self, family: str) -> list[str]:
        """The ids in one family: one per code, or just the family if it has no key."""
        key = self._graph.nodes[family].key
        return [family] if key is None else [f"{family}.{code}" for code in self._codes[key]]

    def _place(self, node: NodeTemplate, code: str | None) -> tuple[int, str] | None:
        if code is None or node.key is None:
            return None
        if code not in self._codes[node.key]:
            raise TraceError(f"no {node.key} has the code {code}")
        return self._codes[node.key][code]

    def value(self, node_id: str, view: View, quarter: int) -> float:
        """The value in one quarter, at full precision."""
        node, code = _find(self._graph, node_id)
        place = self._place(node, code)
        if node.family not in self._views[view]:
            raise TraceError(f"{node_id} has no value in a run")
        values = self._views[view][node.family]
        return float(values[quarter] if place is None else values[quarter, place[0]])

    def unit(self, node_id: str) -> Unit | None:
        return _find(self._graph, node_id)[0].unit

    def label(self, node_id: str) -> str:
        """The label in plain words, naming the industry, category and so on."""
        node, code = _find(self._graph, node_id)
        place = self._place(node, code)
        return node.label if place is None else node.label.replace(f"{{{node.key}}}", place[1])


def to_npz(result: RunResult) -> bytes:
    """A run as a compressed file: `view/family` arrays in float32, plus `about` as JSON."""
    about = {
        "versions": result.versions.model_dump(),
        "seed": result.seed,
        "scenario_hash": result.scenario_hash,
    }
    views = {"baseline": result.baseline, "scenario": result.scenario, "diff": result.diff}
    arrays = {
        f"{view}/{name}": values.astype(np.float32)
        for view, series in views.items()
        for name, values in series.items()
    }
    buffer = io.BytesIO()
    np.savez_compressed(
        buffer, allow_pickle=False, about=np.array(json.dumps(about, sort_keys=True)), **arrays
    )
    return buffer.getvalue()
