"""Reading what happened from raw data."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from behaviour import moments as mo
from reality import measured as seen


def months(**values: list[float]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"series": name, "year": 2021, "month": month + 1, "value": value}
            for name, numbers in values.items()
            for month, value in enumerate(numbers)
        ]
    )


def test_prices_are_averaged_over_quarters() -> None:
    prices = months(A=[1, 2, 3, 4, 5, 6], B=[9] * 5)
    assert seen.quarter_average(prices, "A", (2021, 2)) == 5
    assert seen.rise(prices, "A", (2021, 1), (2021, 2)) == 1.5
    with pytest.raises(seen.MissingDataError, match="B doesn't cover 2021 quarter 2"):
        seen.quarter_average(prices, "B", (2021, 2))


def test_spending_is_added_up_by_category() -> None:
    table = pd.DataFrame(
        {"account": ["Cars", "Shoes", "Hats"] * 2, "year": 2020, "month": [2] * 3 + [4] * 3,
         "value": [100.0, 30.0, 10.0, 50.0, 25.0, 5.0]}
    )  # fmt: skip
    change = seen.spending_changes(
        table, {"vehicles": ("Cars",), "clothing": ("Shoes", "Hats")}, (2020, 2), (2020, 4)
    )
    np.testing.assert_allclose(change, [-0.5, -0.25])
    with pytest.raises(seen.MissingDataError, match="no monthly spending on Boats"):
        seen.spending_changes(table, {"vehicles": ("Boats",)}, (2020, 2), (2020, 4))
    with pytest.raises(seen.MissingDataError, match="month 5 of 2020"):
        seen.spending_changes(table, {"vehicles": ("Cars",)}, (2020, 2), (2020, 5))


def test_jobs_listed_inside_larger_industries_count_once() -> None:
    """72 is too broad, 7225 is inside 722, and manufacturing of cars comes in three parts."""
    listed = {"72": 99.0, "722": 10.0, "7225": 8.0, "722511": 5.0, "721": 4.0,
              "3361": 1.0, "3362": 2.0, "33631": 3.0}  # fmt: skip
    jobs = pd.DataFrame(
        [{"industry": code, "year": 2020, "month": 2, "jobs": n} for code, n in listed.items()]
    )
    found = seen.jobs_by_industry(jobs, (2020, 2), ["721", "722", "3361MV", "GSLG"])
    np.testing.assert_array_equal(found, [4, 10, 6, np.nan])


def test_payments_are_matched_to_interviews(tmp_path: Path) -> None:
    lines = {f"{line}{part}": 0.0 for line in (*mo._FLEXIBLE, *mo._FIXED) for part in ("PQ", "CQ")}
    homes = [
        {"NEWID": record, "QINTRVMO": month, "FINLWT21": 1.0, "INCNONW1": None, "INCNONW2": None,
         "LIQUDYRX": 100.0} | lines | {"FDHOMEPQ": 50.0}
        for record, month in (("0000012", 4), ("0000013", 7), ("0000023", 7))
    ]  # fmt: skip
    pd.DataFrame(homes).to_csv(tmp_path / "fmli203.csv", index=False)
    pd.DataFrame(
        {"NEWID": ["13", "0000013", "0000023"], "CONTCODE": [800, 800, 100],
         "CONTEXPX": [1200, 500, 70]}
    ).to_csv(tmp_path / "cnt20.csv", index=False)  # fmt: skip
    found = seen.read_payments(tmp_path).sort_values(["home", "interview"])
    assert found["payment"].tolist() == [0, 1700, 0]
    assert found["month"].tolist() == [4, 7, 7]
    assert found["flexible"].tolist() == [50, 50, 50]
