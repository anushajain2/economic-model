"""Household and person records for tests, with everything zero unless given."""

from dataclasses import fields
from typing import Any

import numpy as np
from ripple_engine.conventions import Situation
from ripple_engine.types import HouseholdState, PersonState, array_specs


def people(count: int, **given: Any) -> PersonState:
    """`count` adults. A single value is repeated for everyone."""
    values: dict[str, Any] = {}
    for item in fields(PersonState):
        spec = array_specs(PersonState)[item.name]
        value = given.pop(item.name, 0)
        values[item.name] = np.array(np.broadcast_to(value, count), dtype=spec.dtype)
    assert not given, f"not fields of PersonState: {sorted(given)}"
    return PersonState(**values)


def households(count: int, categories: int, **given: Any) -> HouseholdState:
    values: dict[str, Any] = {
        "savings": np.zeros(count),
        "credit_used": np.zeros(count),
        "arrears": np.zeros(count),
        "income": np.zeros(count),
        "spending": np.zeros((count, categories)),
        "situations": np.zeros((count, len(Situation)), dtype=np.int64),
    }
    return HouseholdState(**(values | given))
