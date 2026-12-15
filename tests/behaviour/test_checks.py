"""Each rule catches a broken table, and the repair changes as little as possible."""

from dataclasses import replace
from itertools import product

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from ripple_engine.conventions import Level, Situation, Tenure, TypeKey

from behaviour.checks import (
    RULES,
    in_order,
    in_words,
    none_above_first,
    repair,
    shapes,
    violations,
)
from tests.fixtures.toy.policies import toy_policies

JOB = Situation.MAIN_EARNER_LAID_OFF
EVEN = np.ones(4)


def test_the_toy_policies_fit_together() -> None:
    fine = toy_policies()
    assert violations(fine) == []
    assert shapes(fine) == []
    same, changed = repair(fine, EVEN)
    assert changed == []
    np.testing.assert_allclose(same.cut_share, fine.cut_share)


@pytest.mark.parametrize(("field", "better"), [("cut_share", 0.3), ("reservation", 0.5)])
def test_more_savings_never_means_deeper_cuts_or_accepting_less(field: str, better: float) -> None:
    fine = toy_policies()
    values = getattr(fine, field).copy()
    values[:, JOB] = better
    # The third band breaks the order by 0.2 either way.
    values[2, JOB] += 0.2 if field == "cut_share" else -0.2
    broken = replace(fine, **{field: values})
    found = violations(broken)
    assert {(one.rule.field, one.situation, one.row, one.other) for one in found} == {
        (field, JOB, 2, 1)
    }
    assert "savings" in in_words(found[0], broken.type_keys)
    assert "less than 3 months" in in_words(found[0], broken.type_keys)
    fixed, changed = repair(broken, EVEN)
    assert violations(fixed) == []
    # Both rules pool the odd one with those before it: three equal shares of the difference.
    middle = better + (0.2 if field == "cut_share" else -0.2) / 3
    result = getattr(fixed, field)[:, JOB]
    np.testing.assert_allclose(result[:3], middle)
    np.testing.assert_allclose(result[3], better)
    assert changed == [0, 1, 2]


def by_tenure(move: list[float]) -> tuple[object, np.ndarray]:
    """One type for each tenure, with the same savings."""
    fine, rows = toy_policies(), np.zeros(3, dtype=np.int64)
    keys = fine.type_keys[rows].copy()
    keys[:, TypeKey.TENURE] = [Tenure.RENT, Tenure.OWN_MORTGAGE, Tenure.OWN_OUTRIGHT]
    fields = {
        name: getattr(fine, name)[rows]
        for name in vars(fine)
        if name not in ("company", "type_keys")
    }
    moves = fields["move"].copy()
    moves[:, JOB] = np.array(move)[:, None]
    return replace(fine, type_keys=keys, **fields | {"move": moves}), keys


def test_owners_never_move_more_than_renters() -> None:
    fine, _ = by_tenure([0.3, 0.1, 0.2])  # owners may differ from each other
    assert violations(fine) == []
    broken, keys = by_tenure([0.1, 0.3, 0.05])
    found = violations(broken)
    assert [(one.row, one.other) for one in found] == [(1, 0)]
    assert "rents" in in_words(found[0], keys)
    fixed, changed = repair(broken, np.array([3.0, 1.0, 1.0]))
    np.testing.assert_allclose(fixed.move[:, JOB, Level.CENTRAL], [0.15, 0.15, 0.05])
    assert changed == [0, 1]


def test_problems_within_one_answer_are_found() -> None:
    fine = toy_policies()
    rising = fine.reservation.copy()
    rising[0, JOB, 1] = 1
    spent = fine.spend_share.copy()
    spent[0, Situation.ONE_OFF_PAYMENT] = 0.3
    keys = fine.type_keys.copy()
    keys[:, TypeKey.AGE] = 1
    assert "rises" in shapes(replace(fine, reservation=rising))[0]
    assert "one-off" in shapes(replace(fine, spend_share=spent))[0]
    assert "under 62" in shapes(replace(fine, type_keys=keys))[0]
    keys[:, TypeKey.AGE] = 3
    assert shapes(replace(fine, type_keys=keys)) == []


def test_there_is_one_rule_for_each_pattern() -> None:
    assert [(one.field, one.key) for one in RULES] == [
        ("cut_share", TypeKey.CUSHION),
        ("reservation", TypeKey.CUSHION),
        ("move", TypeKey.TENURE),
    ]


def distance(a: np.ndarray, b: np.ndarray, weight: np.ndarray) -> float:
    return float((weight * (a - b) ** 2).sum())


@given(
    st.lists(st.integers(0, 4), min_size=3, max_size=3),
    st.lists(st.integers(1, 3), min_size=3, max_size=3),
)
def test_no_other_ordered_values_are_closer(values: list[int], weights: list[int]) -> None:
    raw, weight = np.array(values, dtype=float), np.array(weights, dtype=float)
    grid = [np.array(one) for one in product(np.arange(0, 4.25, 0.25), repeat=3)]
    up = in_order(raw, weight, rises=True)
    down = in_order(raw, weight, rises=False)
    first = none_above_first(raw, weight)
    assert (np.diff(up) >= -1e-12).all()
    assert (np.diff(down) <= 1e-12).all()
    assert (first[1:] <= first[0] + 1e-12).all()
    for other in grid:
        away = distance(raw, other, weight) + 1e-9
        if (np.diff(other) >= 0).all():
            assert distance(raw, up, weight) <= away
        if (np.diff(other) <= 0).all():
            assert distance(raw, down, weight) <= away
        if (other[1:] <= other[0]).all():
            assert distance(raw, first, weight) <= away
