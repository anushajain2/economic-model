"""What people did, measured from small invented survey files in the published layout."""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from ripple_engine.conventions import HouseholdKind

from behaviour import moments as mo

ALONE, PARENTS = HouseholdKind.SINGLE, HouseholdKind.COUPLE_PARENTS


def person(home: int, month: int, work: int, **changes: object) -> dict[str, Any]:
    return {
        "HRHHID": f"{home:015d}", "HRHHID2": "01", "PULINENO": 1, "HRYEAR4": 2023,
        "HRMONTH": month, "PRTAGE": 40, "PESEX": 1, "PEMLR": work, "PRUNEDUR": 20,
        "PESPOUSE": -1, "PECOHAB": -1, "PWSSWGT": 2.0,
    } | changes  # fmt: skip


def survey(rows: list[dict[str, Any]]) -> pd.DataFrame:
    tidy = {code: name for name, code in mo._PEOPLE.items()}
    return pd.DataFrame(rows).rename(columns=tidy)


def test_people_are_followed_for_three_months() -> None:
    rows = [
        person(1, 1, 4), person(1, 4, 1),  # found work
        person(2, 1, 3), person(2, 4, 6),  # gave up
        person(3, 1, 4), person(3, 4, 4),  # still looking
        person(4, 1, 4), person(4, 2, 1),  # not seen three months later
        person(5, 1, 4), person(5, 4, 1, PESEX=2),  # someone else in the same home
        person(6, 1, 4), person(6, 4, 1, PRTAGE=45),  # someone else again
        person(7, 1, 1), person(7, 4, 1),  # had work all along
        person(8, 11, 4), person(8, 2, 1, HRYEAR4=2024),  # into the next year
        person(9, 1, 4, PRTAGE=16), person(9, 4, 1, PRTAGE=16),  # too young to count
    ]  # fmt: skip
    seen = mo.after_three_months(survey(rows))
    assert seen["found"].tolist() == [1, 0, 0, 1]
    assert seen["left"].tolist() == [0, 1, 0, 0]
    assert set(seen["kind"]) == {ALONE}
    assert set(seen["spell"]) == {1}  # 20 weeks: in the second quarter
    assert set(seen["age"]) == {1}
    assert set(seen["weight"]) == {2.0}


def test_the_kind_of_household_comes_from_everyone_in_it() -> None:
    couple = [
        person(1, month, work, PULINENO=line, PESPOUSE=3 - line)
        for month, works in ((1, (4, 1)), (4, (1, 1)))
        for line, work in enumerate(works, 1)
    ]
    child = [person(1, month, -1, PULINENO=3, PRTAGE=7) for month in (1, 4)]
    seen = mo.after_three_months(survey(couple + child))
    assert seen["kind"].tolist() == [PARENTS]


def test_bands() -> None:
    quarters = np.array([0, 1, 2, 3, 4, 9])
    assert mo.spell_band(quarters).tolist() == [0, 1, 2, 2, 3, 3]
    assert mo.age_band(np.array([29, 30, 45, 62])).tolist() == [0, 1, 2, 3]


def test_shares_and_their_margins() -> None:
    cells = (np.repeat([0, 1, 2], [100, 29, 60]),)
    happened = np.concatenate([np.repeat([1.0, 0.0], [20, 80]), np.ones(29), np.zeros(60)])
    share, margin = mo.shares(cells, happened, np.full(189, 7.0), (4,))
    assert share[0] == pytest.approx(0.2)
    assert margin[0] == pytest.approx(1.96 * np.sqrt(0.2 * 0.8 / 100))
    assert np.isnan(share[[1, 3]]).all()  # too few people
    assert np.isnan(margin[[1, 3]]).all()
    assert share[2] == 0
    assert 0 < margin[2] < 0.05  # nobody out of 60 isn't proof of never
    # Uneven weights are worth fewer people: (30 x 1 + 30 x 3)^2 / (30 + 270) = 48.
    weight = np.repeat([1.0, 3.0], 30)
    share, margin = mo.shares((np.zeros(60, dtype=int),), (weight == 3) * 1.0, weight, (1,))
    assert share[0] == pytest.approx(0.75)
    assert margin[0] == pytest.approx(1.96 * np.sqrt(0.75 * 0.25 / 48))


def interviews() -> list[dict[str, Any]]:
    """80 homes with little savings and 80 with a lot, each seen twice. Prices rise 10%."""
    rows = []
    for home in range(160):
        hit, rich = home % 2 == 0, home >= 80
        for visit in (2, 5):
            change = 1.1 * ((0.9 if rich else 0.7) if hit else 1.0) if visit == 5 else 1.0
            lines = {f"{line}{part}": 0.0 for line in (*mo._FLEXIBLE, *mo._FIXED)
                     for part in ("PQ", "CQ")}  # fmt: skip
            lines |= {"FDAWAYPQ": 400.0 * change, "FDAWAYCQ": 200.0 * change}
            lines |= {"SHELTPQ": 1000.0, "SHELTCQ": 2000.0}  # 1,000 a month
            rows.append(
                {"NEWID": f"{home:06d}{visit}", "FINLWT21": 1.0 + home % 3,
                 "INCNONW1": 5 if hit and visit == 5 else None, "INCNONW2": None,
                 "LIQUDYRX": (9000 if rich else 500) if visit == 2 else None} | lines
            )  # fmt: skip
    return rows


def test_the_fall_in_spending_leaves_out_what_happened_to_everyone(tmp_path: Path) -> None:
    pd.DataFrame(interviews()).to_csv(tmp_path / "fmli231.csv", index=False)
    homes = mo.read_homes(tmp_path)
    assert homes["flexible"].iloc[0] == 600
    assert homes["fixed"].iloc[0] == 3000
    fall, margin = mo.spending_after_job_loss(homes, seed=1, draws=20)
    np.testing.assert_allclose(fall[[0, 3]], [0.3, 0.1])
    assert np.isnan(fall[[1, 2]]).all()
    np.testing.assert_allclose(margin[[0, 3]], 0, atol=1e-9)  # all alike, so no doubt


def test_people_out_of_work_from_the_start_are_left_out(tmp_path: Path) -> None:
    rows = interviews()
    for row in rows:
        if row["NEWID"].endswith("2"):
            row["INCNONW2"] = 5
    pd.DataFrame(rows).to_csv(tmp_path / "fmli231.csv", index=False)
    fall, _ = mo.spending_after_job_loss(mo.read_homes(tmp_path), seed=1, draws=2)
    assert np.isnan(fall).all()


def test_the_held_out_year_can_only_be_used_for_checking(tmp_path: Path) -> None:
    rows = [
        person(home, month, work, HRYEAR4=year)
        for year, found in ((2022, 30), (2023, 10))
        for home in range(40)
        for month, work in ((1, 4), (4, 1 if home < found else 4))
    ]
    pd.DataFrame(rows).to_csv(tmp_path / "jan23pub.csv", index=False)
    with pytest.raises(mo.HeldOutYearError):
        mo.for_calibration(tmp_path, None, 1, years=(2022, 2023))
    cell = (ALONE, 1, 1)
    used = mo.for_calibration(tmp_path, None, 1)
    assert used.finding[cell] == pytest.approx(0.25)
    assert used.leaving[cell[1:]] == 0
    assert np.isnan(used.spending_cut).all()
    assert mo.for_checking(tmp_path, 1).finding[cell] == pytest.approx(0.75)
    assert mo.HELD_OUT not in mo.CALIBRATION_YEARS
