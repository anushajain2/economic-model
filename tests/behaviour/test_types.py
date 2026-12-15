"""Every household finds one policy, whatever its savings become."""

import numpy as np
import pytest
from ripple_engine.conventions import CUSHION_BANDS, TypeKey
from ripple_engine.households import TypeTable, match_rows

from behaviour.types import describe, find_types, members, name_of

BANDS = len(CUSHION_BANDS) + 1


def homes(count: int, **given: int) -> np.ndarray:
    keys = np.zeros((count, len(TypeKey)), dtype=np.int64)
    for name, value in given.items():
        keys[:, TypeKey[name]] = value
    keys[:, TypeKey.CUSHION] = np.arange(count) % BANDS
    return keys


def test_common_types_keep_every_detail_and_rare_ones_lose_the_least_they_can() -> None:
    common = homes(40, OCCUPATION_GROUP=1)
    rare_job = homes(16, OCCUPATION_GROUP=2)  # 4 a band: enough only with other occupations
    rare_place = homes(8, OCCUPATION_GROUP=3, AREA=2)
    found = find_types(np.vstack([common, rare_job, rare_place]), fewest=10)
    table = {tuple(key): count for key, count in zip(found.keys.tolist(), found.homes, strict=True)}
    for band in range(BANDS):
        key = [0, 0, 0, 0, band, 0, 0, 1]
        assert table[tuple(key)] == 10
        key[TypeKey.OCCUPATION_GROUP] = -1
        assert table[tuple(key)] == 14
        key[TypeKey.AREA] = -1
        assert table[tuple(key)] == 16
    assert len(table) == 3 * BANDS


def test_every_household_has_a_policy_at_any_level_of_savings() -> None:
    rng = np.random.default_rng(3)
    sizes = [5, 4, 4, 5, BANDS, 3, 3, 6]
    people = np.column_stack([rng.integers(0, size, 600) for size in sizes])
    found = find_types(people)
    table = TypeTable(match_rows(found.keys, 6), people)
    for months in (0.0, 2.0, 4.0, 50.0):
        rows = table.lookup(np.full(600, months))
        band = np.searchsorted(CUSHION_BANDS, months, side="right")
        assert (found.keys[rows, TypeKey.CUSHION] == band).all()
        at_band = people.copy()
        at_band[:, TypeKey.CUSHION] = band
        fits = (found.keys[rows] < 0) | (found.keys[rows] == at_band)
        assert fits.all()
    everyone = (found.keys[:, [0, 1, 2, 3, 5, 6, 7]] < 0).all(axis=1)
    assert (found.homes[~everyone] >= 30).all()


def test_a_band_without_anyone_is_an_error() -> None:
    people = homes(90)
    people[:, TypeKey.CUSHION] = 0
    with pytest.raises(ValueError, match="one of the bands"):
        find_types(people)


def test_names_and_descriptions() -> None:
    key = np.array([3, 2, 1, 2, 0, 0, 1, -1])
    assert name_of(key) == "3.2.1.2.0.0.1.x"
    said = describe(key, ("office",))
    assert said == {
        "who lives there": "a couple with children",
        "age of the youngest child": "5 to 12",
        "age of the main earner": "30 or over and under 45",
        "income compared with others": "middle fifth",
        "home": "rent",
        "place": "suburb",
    }
    ages = [describe(np.array([-1, 0, a, -1, 0, -1, -1, 0]), ("office",)) for a in (0, 3)]
    assert [one["age of the main earner"] for one in ages] == ["under 30", "62 or over"]
    assert ages[0]["main earner's work"] == "office"
    assert "age of the youngest child" not in ages[0]
    assert members(key, np.array([key, key + 1])).tolist() == [True, False]
