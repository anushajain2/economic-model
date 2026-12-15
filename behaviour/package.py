"""Turn reasoned answers into the tables the engine reads."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from ripple_engine.conventions import (
    FLEXIBLE_GROUPS,
    PLAN_QUARTERS,
    SPELL_QUARTERS,
    FloatArray,
    Level,
    Situation,
)
from ripple_engine.types import PolicyArrays

from behaviour.actions import ANSWERS, Choice, SpendsOnce
from behaviour.reason import Reasoned, spread
from behaviour.situations import Homes, can_happen
from behaviour.types import Types, name_of

CHANCES = ("partner_more_hours", "partner_start_search", "retrain", "move", "early_claim")


@dataclass(frozen=True)
class Question:
    """What one type of household does in one situation."""

    row: int
    situation: Situation
    name: str


def questions(types: Types, homes: Homes) -> list[Question]:
    """Every situation each type can be in."""
    return [
        Question(row, situation, f"{name_of(key)}.{situation.name.lower()}")
        for row, key in enumerate(types.keys)
        for situation in ANSWERS
        if can_happen(key, situation, homes)
    ]


def household_tables(
    rows: int,
    asked: Sequence[Question],
    read: Callable[[str, type[Choice]], Reasoned[Choice]],
) -> dict[str, FloatArray]:
    """Every household field of `PolicyArrays`. Situations nobody was asked about change nothing.

    rows: number of types. read: gives the answers to a question by its name.
    """
    size = (rows, len(Situation))
    tables = {
        "cut_share": np.zeros((*size, FLEXIBLE_GROUPS, PLAN_QUARTERS, len(Level))),
        "spend_share": np.zeros((*size, PLAN_QUARTERS, len(Level))),
        "reservation": np.ones((*size, SPELL_QUARTERS, len(Level))),
        "stop_search": np.zeros((*size, SPELL_QUARTERS, len(Level))),
    } | {name: np.zeros((*size, len(Level))) for name in CHANCES}
    for one in asked:
        shape, place = ANSWERS[one.situation], (one.row, one.situation)
        answers = read(one.name, shape)
        if answers.needs_review:
            raise ValueError(f"a person has to review {one.name} first")
        for field in set(shape.model_fields) & set(tables):
            tables[field][place] = spread(answers.runs, field)
        if shape is SpendsOnce:
            tables["spend_share"][place] = _at_most_all(tables["spend_share"][place])
    return tables


def _at_most_all(shares: FloatArray) -> FloatArray:
    """The middle of three plans can add up to more than 1 although each of them doesn't."""
    total = float(shares[:, Level.CENTRAL].sum())
    if total <= 1:
        return shares
    found = shares.copy()
    found[:, Level.CENTRAL] /= total
    found[:, Level.LOW] = np.minimum(found[:, Level.LOW], found[:, Level.CENTRAL])
    return found


def policy_arrays(
    types: Types, tables: Mapping[str, FloatArray], company: FloatArray
) -> PolicyArrays:
    return PolicyArrays(company=company, type_keys=types.keys, **tables)
