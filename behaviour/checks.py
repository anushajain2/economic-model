"""Rules that must hold between similar households, and the smallest change that restores them."""

from collections.abc import Iterator
from dataclasses import dataclass, replace

import numpy as np
from ripple_engine.conventions import (
    AGE_BANDS,
    CUSHION_BANDS,
    FloatArray,
    Level,
    Situation,
    Tenure,
    TypeKey,
)
from ripple_engine.types import IntArray, PolicyArrays

TOLERANCE = 1e-9


@dataclass(frozen=True)
class Rule:
    """Along one key, with everything else the same, a field may only go one way."""

    field: str
    key: TypeKey
    rises: bool
    words: str


RULES = (
    Rule("cut_share", TypeKey.CUSHION, False, "more savings never means deeper cuts"),
    Rule("reservation", TypeKey.CUSHION, True, "more savings never means accepting less sooner"),
    Rule("move", TypeKey.TENURE, False, "homeowners don't move more than renters"),
)


@dataclass(frozen=True)
class Violation:
    rule: Rule
    situation: Situation
    row: int  # the type whose answer is too high or too low
    other: int  # the one it is compared with


def families(keys: IntArray, key: TypeKey) -> Iterator[IntArray]:
    """Rows that differ only in one key, in the order of that key."""
    rows = np.flatnonzero(keys[:, key] >= 0)
    rest = np.delete(keys[rows], key, axis=1)
    _, family = np.unique(rest, axis=0, return_inverse=True)
    for one in range(int(family.max()) + 1 if rows.size else 0):
        group = rows[family == one]
        if group.size > 1:
            yield group[np.argsort(keys[group, key])]


def pairs(keys: IntArray, rule: Rule, family: IntArray) -> Iterator[tuple[int, int]]:
    """Rows the rule compares: the second must be no lower (or no higher) than the first.

    Savings are ordered from little to much. Both kinds of owner are compared with renters, and
    not with each other.
    """
    if rule.key is TypeKey.TENURE:
        renters = family[keys[family, rule.key] == Tenure.RENT]
        owners = family[keys[family, rule.key] != Tenure.RENT]
        yield from ((int(a), int(b)) for a in renters for b in owners)
    else:
        yield from zip(family[:-1].tolist(), family[1:].tolist(), strict=True)


def violations(policies: PolicyArrays) -> list[Violation]:
    """Where central answers break a rule."""
    found = []
    for rule in RULES:
        values = getattr(policies, rule.field)[..., Level.CENTRAL]
        sign = 1 if rule.rises else -1
        for family in families(policies.type_keys, rule.key):
            for first, second in pairs(policies.type_keys, rule, family):
                gap = sign * (values[second] - values[first])
                for situation in Situation:
                    if (gap[situation] < -TOLERANCE).any():
                        found.append(Violation(rule, situation, second, first))
    return found


def shapes(policies: PolicyArrays) -> list[str]:
    """Problems within single rows."""
    found = []
    rising = np.diff(policies.reservation, axis=2) > TOLERANCE
    if rising.any():
        found.append("the lowest pay accepted rises with time out of work")
    once = policies.spend_share[:, Situation.ONE_OFF_PAYMENT, :, Level.CENTRAL].sum(axis=1)
    if (once > 1 + TOLERANCE).any():
        found.append("more than all of a one-off payment is spent")
    age = policies.type_keys[:, TypeKey.AGE]
    young = (age >= 0) & (age < len(AGE_BANDS))
    if (policies.early_claim[young] > 0).any():
        found.append("someone under 62 claims a pension")
    return found


def in_order(values: FloatArray, weight: FloatArray, rises: bool) -> FloatArray:
    """The closest values, by weighted squares, that never fall (or never rise) along axis 0.

    Neighbours that break the order are replaced by their weighted average, again and again.
    values: [n, ...]. weight: [n].
    """
    flat = values.reshape(len(values), -1) * (1 if rises else -1)
    result = np.empty_like(flat)
    for column in range(flat.shape[1]):
        blocks: list[tuple[float, float, int]] = []  # average, weight, length
        for value, size in zip(flat[:, column], weight, strict=True):
            block = (float(value), float(size), 1)
            while blocks and blocks[-1][0] > block[0]:
                average, heavy, length = blocks.pop()
                total = heavy + block[1]
                mean = (average * heavy + block[0] * block[1]) / total
                block = (mean, total, length + block[2])
            blocks.append(block)
        result[:, column] = np.repeat([b[0] for b in blocks], [b[2] for b in blocks])
    ordered: FloatArray = result.reshape(values.shape) * (1 if rises else -1)
    return ordered


def none_above_first(values: FloatArray, weight: FloatArray) -> FloatArray:
    """The closest values, by weighted squares, where none exceeds the first. values: [n, ...]."""
    flat = values.reshape(len(values), -1).copy()
    for column in range(flat.shape[1]):
        ceiling, heavy, pooled = flat[0, column], weight[0], [0]
        for other in 1 + np.argsort(-flat[1:, column], kind="stable"):
            if flat[other, column] <= ceiling:
                break
            total = heavy + weight[other]
            ceiling = (ceiling * heavy + flat[other, column] * weight[other]) / total
            heavy = total
            pooled.append(int(other))
        flat[pooled, column] = ceiling
    found: FloatArray = flat.reshape(values.shape)
    return found


def repair(policies: PolicyArrays, homes: FloatArray) -> tuple[PolicyArrays, list[int]]:
    """Restore every rule with the smallest change, and list the rows that changed.

    homes: households of each type, [B]: common types move least. Low and high answers are put in
    order the same way, so they stay on either side of the central one.
    """
    keys, changed = policies.type_keys, set[int]()
    for rule in RULES:
        values = getattr(policies, rule.field).copy()
        for family in families(keys, rule.key):
            if rule.key is TypeKey.TENURE:
                if keys[family[0], rule.key] != Tenure.RENT:
                    continue
                better = none_above_first(values[family], homes[family])
            else:
                better = in_order(values[family], homes[family], rule.rises)
            moved = np.abs(better - values[family]).reshape(family.size, -1).max(axis=1)
            changed |= set(family[moved > TOLERANCE].tolist())
            values[family] = better
        policies = replace(policies, **{rule.field: np.clip(values, 0, 1)})
    return policies, sorted(changed)


def in_words(violation: Violation, keys: IntArray) -> str:
    """For a second try: what was wrong, without saying what to answer."""
    rule = violation.rule
    if rule.key is TypeKey.CUSHION:
        band = int(keys[violation.other, TypeKey.CUSHION])
        less = f"savings cover less than {CUSHION_BANDS[band]:g} months of fixed costs"
        return f"{rule.words}. Compare with an otherwise identical household whose {less}."
    return f"{rule.words}. Compare with an otherwise identical household that rents."
