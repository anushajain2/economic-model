"""Ask a language model what people and companies would do, several times, and keep the middle."""

import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from ripple_engine.conventions import AGE_BANDS, FloatArray, Situation, TypeKey
from ripple_engine.types import IntArray, Record

from behaviour.actions import ACTIONS, ANSWERS, Choice, CutShare, LosesJob
from behaviour.evidence_filter import evidence_filter
from trials.llm import ask, prompt
from trials.models import Usage
from trials.runner.adapters.base import Adapter

RUNS = 3


class Reasoned[T: Choice](Record):
    """Every answer that passed the checks. A person looks at any with fewer than three."""

    name: str
    runs: tuple[T, ...]
    problems: tuple[str, ...] = ()
    reviewed_by: str | None = None
    asked_again: bool = False  # because it didn't fit with similar households

    @property
    def needs_review(self) -> bool:
        return (len(self.runs) < RUNS or bool(self.problems)) and self.reviewed_by is None


def household_request(
    facts: Mapping[str, Any], situation: Situation, words: str, problem: str = ""
) -> str:
    """The whole prompt. problem: what was inconsistent about an earlier answer."""
    request = prompt(
        "household",
        facts=json.dumps(facts, indent=1),
        situation=words,
        actions=ACTIONS[ANSWERS[situation]],
    )
    if problem:
        request += f"\nAn earlier answer didn't fit with those for similar households: {problem}\n"
    return request


def reason_household(
    adapter: Adapter,
    name: str,
    key: IntArray,
    situation: Situation,
    facts: Mapping[str, Any],
    words: str,
    problem: str = "",
) -> tuple[Reasoned[Choice], tuple[Usage, ...]]:
    """Three separate answers for one type in one situation."""
    too_young = 0 <= key[TypeKey.AGE] < len(AGE_BANDS)

    def check(answer: Choice) -> str:
        if too_young and isinstance(answer, LosesJob) and answer.early_claim > 0:
            return "early_claim must be 0 for anyone under 62"
        return explained(answer, {**facts, "what happened": words, "pension age": AGE_BANDS[-1]})

    request = household_request(facts, situation, words, problem)
    return run(adapter, name, request, ANSWERS[situation], check)


def explained(answer: Choice, facts: Mapping[str, Any]) -> str:
    """What is wrong with the explanation, or nothing."""
    outputs = answer.model_dump(exclude={"reasoning"})
    return evidence_filter(answer.reasoning, facts, outputs).reason


def run[T: Choice](
    adapter: Adapter, name: str, request: str, shape: type[T], check: Callable[[T], str]
) -> tuple[Reasoned[T], tuple[Usage, ...]]:
    found, problems = [], []
    usage: tuple[Usage, ...] = ()
    for _ in range(RUNS):
        answer = ask(adapter, request, shape, check)
        usage += answer.usage
        if answer.value is None:
            problems.append(answer.problem)
        else:
            found.append(answer.value)
    return Reasoned[T](name=name, runs=tuple(found), problems=tuple(problems)), usage


# --- answers as numbers ---


def numbers(answer: Choice, field: str) -> FloatArray:
    value = getattr(answer, field)
    return np.array(value.in_order() if isinstance(value, CutShare) else value, dtype=np.float64)


def spread(answers: Sequence[Choice], field: str) -> FloatArray:
    """Lowest, middle and highest answer, in a last dimension of three."""
    if not answers:
        raise ValueError("there is no usable answer, so a person has to write one")
    each = np.array([numbers(one, field) for one in answers])
    return np.stack([each.min(axis=0), np.median(each, axis=0), each.max(axis=0)], axis=-1)


def middle(answers: Sequence[Choice]) -> Choice:
    """The answer nearest the middle of them all: its reasoning is the one readers see."""
    fields = [one for one in type(answers[0]).model_fields if one != "reasoning"]
    centre = [np.median([numbers(one, f) for one in answers], axis=0) for f in fields]

    def distance(answer: Choice) -> float:
        return sum(
            float(np.abs(numbers(answer, f) - c).mean())
            for f, c in zip(fields, centre, strict=True)
        )

    return min(answers, key=distance)


# --- kept on disk, so that nothing is paid for twice ---


class Notebook:
    """One file per question, under a folder."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder

    def _path(self, name: str) -> Path:
        return self.folder / f"{name}.json"

    def has(self, name: str) -> bool:
        return self._path(name).is_file()

    def save(self, found: Reasoned[Any]) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        self._path(found.name).write_text(found.model_dump_json(indent=1) + "\n")

    def read[T: Choice](self, name: str, shape: type[T]) -> Reasoned[T]:
        return Reasoned[shape].model_validate_json(self._path(name).read_text())  # type: ignore[valid-type]
