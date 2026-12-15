"""Which kinds of household get their own policy."""

from collections import Counter
from dataclasses import dataclass

import numpy as np
from ripple_engine.conventions import (
    AGE_BANDS,
    CUSHION_BANDS,
    NO_INDEX,
    AreaType,
    ChildAge,
    HouseholdKind,
    Tenure,
    TypeKey,
)
from ripple_engine.types import BoolArray, IntArray

FEWEST = 30  # households in the sample behind one policy
# What a type stops caring about, step by step, until enough households share it. Savings always
# matter, because they change during a run and every household must still find a policy.
_OCCUPATION = (TypeKey.OCCUPATION_GROUP,)
_AREA = (*_OCCUPATION, TypeKey.AREA)
_HOME = (*_AREA, TypeKey.TENURE, TypeKey.YOUNGEST_CHILD)
_INCOME = (*_HOME, TypeKey.INCOME_FIFTH, TypeKey.AGE)
_KIND = (*_INCOME, TypeKey.KIND)
STEPS: tuple[tuple[TypeKey, ...], ...] = ((), _OCCUPATION, _AREA, _HOME, _INCOME, _KIND)


@dataclass(frozen=True, eq=False)
class Types:
    """keys: one row per type, -1 for anything, [B, keys]. homes: households in each, [B]."""

    keys: IntArray
    homes: IntArray


def find_types(households: IntArray, fewest: int = FEWEST) -> Types:
    """The types needed so that every household has a policy, whatever its savings become.

    households: complete keys, [H, keys]. A type with fewer than `fewest` households is merged
    into a broader one.
    """
    seen = [Counter(map(tuple, _general(households, step).tolist())) for step in STEPS]
    if fewest > 0 and not all(seen[-1][_anyone(band)] for band in range(len(CUSHION_BANDS) + 1)):
        raise ValueError("no household in the sample has savings in one of the bands")
    wanted: dict[tuple[int, ...], int] = {}
    for combination in np.unique(households, axis=0):
        for band in range(len(CUSHION_BANDS) + 1):
            one = combination.copy()
            one[TypeKey.CUSHION] = band
            for step, count in zip(STEPS, seen, strict=True):
                key = tuple(_general(one[None], step)[0].tolist())
                if count[key] >= fewest or step is STEPS[-1]:
                    wanted[key] = count[key]
                    break
    keys = sorted(wanted)
    return Types(np.array(keys, dtype=np.int64), np.array([wanted[key] for key in keys]))


def _general(keys: IntArray, dropped: tuple[TypeKey, ...]) -> IntArray:
    found = keys.copy()
    found[:, list(dropped)] = NO_INDEX
    return found


def _anyone(band: int) -> tuple[int, ...]:
    return tuple(band if key == TypeKey.CUSHION else NO_INDEX for key in TypeKey)


def members(key: IntArray, households: IntArray) -> BoolArray:
    """Households that fit a type, [H]."""
    fits: BoolArray = ((key < 0) | (households == key)).all(axis=1)
    return fits


def name_of(key: IntArray) -> str:
    """A short name that works as a file name, such as "0.0.1.3.2.0.x.x"."""
    return ".".join("x" if one < 0 else str(one) for one in key.tolist())


_KINDS = {
    HouseholdKind.SINGLE: "one adult without children at home",
    HouseholdKind.COUPLE: "a couple without children at home",
    HouseholdKind.SINGLE_PARENT: "one parent with children",
    HouseholdKind.COUPLE_PARENTS: "a couple with children",
    HouseholdKind.OTHER: "several adults living together",
}
_CHILDREN = {ChildAge.AGE_0_TO_4: "under 5", ChildAge.AGE_5_TO_12: "5 to 12",
             ChildAge.AGE_13_TO_17: "13 to 17"}  # fmt: skip
_FIFTHS = ("lowest fifth", "second fifth", "middle fifth", "fourth fifth", "highest fifth")
_TENURES = {
    Tenure.RENT: "rent",
    Tenure.OWN_MORTGAGE: "own, with a mortgage",
    Tenure.OWN_OUTRIGHT: "own, without a mortgage",
}
_AREAS = {AreaType.CITY: "city", AreaType.SUBURB: "suburb", AreaType.RURAL: "countryside"}


def describe(key: IntArray, groups: tuple[str, ...]) -> dict[str, str]:
    """A type in plain words. Anything it doesn't care about is left out. groups: names of
    occupation groups."""
    said: dict[str, str] = {}
    kind, child, age, fifth, _, tenure, area, group = key.tolist()
    if kind >= 0:
        said["who lives there"] = _KINDS[HouseholdKind(kind)]
    if child > 0:
        said["age of the youngest child"] = _CHILDREN[ChildAge(child - 1)]
    if age >= 0:
        ages = (f"under {AGE_BANDS[0]}", *(f"{low} or over" for low in AGE_BANDS))
        upper = (None, *(f"and under {high}" for high in AGE_BANDS[1:]), None)
        said["age of the main earner"] = " ".join(part for part in (ages[age], upper[age]) if part)
    if fifth >= 0:
        said["income compared with others"] = _FIFTHS[fifth]
    if tenure >= 0:
        said["home"] = _TENURES[Tenure(tenure)]
    if area >= 0:
        said["place"] = _AREAS[AreaType(area)]
    if group >= 0:
        said["main earner's work"] = groups[group]
    return said
