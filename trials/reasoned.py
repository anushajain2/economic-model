"""Estimates for activities nobody tested, reasoned from the most similar ones that were."""

from collections.abc import Sequence
from typing import Annotated, Any

import numpy as np
from pydantic import Field, model_validator
from ripple_engine.conventions import FloatArray, Level
from ripple_engine.types import IntArray, NonEmpty, Record

from behaviour.evidence_filter import evidence_filter
from trials.llm import Answer, ask, prompt
from trials.runner.adapters.base import Adapter

MOST_SIBLINGS = 8
Share = Annotated[float, Field(ge=-1, le=1)]


class ReasonedSaving(Record):
    reasoning: NonEmpty
    low: Share
    central: Share
    high: Share

    @model_validator(mode="after")
    def _in_order(self) -> "ReasonedSaving":
        if not self.low <= self.central <= self.high:
            raise ValueError("low, central and high must be in that order")
        return self


def siblings(activity: int, codes: Sequence[str], tested: IntArray) -> IntArray:
    """Tested activities in the smallest branch of O*NET's hierarchy that has any.

    Codes such as 4.A.2.a.4.I02.D07 name the branch from the widest to the narrowest part.
    """
    parts = codes[activity].split(".")
    for length in range(len(parts) - 1, 0, -1):
        start = ".".join(parts[:length]) + "."
        found = [one for one in tested if codes[one].startswith(start) and one != activity]
        if found:
            return np.array(found[:MOST_SIBLINGS], dtype=np.int64)
    raise ValueError(f"no tested activity is anything like {codes[activity]}")


def widen(estimate: FloatArray, width: float) -> FloatArray:
    """The same centre, with a range at least `width` wide. [low, central, high]

    What is missing is added equally on both sides, and goes below when the top would pass 1.
    """
    low, central, high = estimate
    short = max(width - (high - low), 0.0)
    top = min(high + short / 2, 1.0)
    return np.array([low - short + (top - high), central, top])


def facts_for(
    activity: int,
    titles: Sequence[str],
    tasks: Sequence[str],
    near: IntArray,
    saving: FloatArray,
) -> dict[str, Any]:
    """Everything the model may use. saving: tested results, [D, 3]."""
    return {
        "activity": titles[activity],
        "examples of tasks": list(tasks),
        "tested activities like it": [
            {
                "activity": titles[one],
                "saving": round(float(saving[one, Level.CENTRAL]), 2),
                "low": round(float(saving[one, Level.LOW]), 2),
                "high": round(float(saving[one, Level.HIGH]), 2),
            }
            for one in near
        ],
    }


def reason_saving(
    adapter: Adapter, facts: dict[str, Any], near: IntArray, saving: FloatArray
) -> tuple[FloatArray | None, Answer[ReasonedSaving]]:
    """[low, central, high], as wide as the widest sibling's range at least, or None."""

    def check(value: ReasonedSaving) -> str:
        outputs = value.model_dump(exclude={"reasoning"})
        return evidence_filter(value.reasoning, facts, outputs).reason

    answer = ask(adapter, prompt("reasoned_saving", facts=_lines(facts)), ReasonedSaving, check)
    if answer.value is None:
        return None, answer
    found = np.array([answer.value.low, answer.value.central, answer.value.high])
    widest = float((saving[near, Level.HIGH] - saving[near, Level.LOW]).max())
    return widen(found, widest), answer


def _lines(facts: dict[str, Any]) -> str:
    lines = [f"Kind of work: {facts['activity']}", "Examples:"]
    lines += [f"- {task}" for task in facts["examples of tasks"]]
    lines.append("Tested work like it, with the share of time AI saves:")
    lines += [
        f"- {one['activity']}: {one['saving']} (range {one['low']} to {one['high']})"
        for one in facts["tested activities like it"]
    ]
    return "\n".join(lines)
