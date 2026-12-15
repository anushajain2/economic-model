"""Writes households_expected.csv: 50 invented households and their taxes, worked out by the plain
calculator in law.py. Run it again only if the invented law changes:
`uv run python -m tests.fixtures.toy.make_expected`."""

import csv
from pathlib import Path

import numpy as np

from tests.fixtures.toy.law import FULL, yearly_taxes

PATH = Path(__file__).with_name("households_expected.csv")
GIVEN = ("state", "filing", "children", "pay_1", "pay_2", "unemployment", "other_income")
FOUND = ("federal", "state_tax", "payroll")


def rows() -> list[dict[str, float]]:
    rng = np.random.default_rng(20)
    made: list[dict[str, float]] = []
    for number in range(50):
        filing = number % 3
        pay = np.round(
            rng.choice([0, 6_000, 25_000, 60_000, 150_000], 2) * rng.uniform(0.8, 1.2, 2)
        )
        given = {
            "state": number % 2,
            "filing": filing,
            "children": int(rng.integers(0, 5)),
            "pay_1": float(pay[0]),
            "pay_2": float(pay[1]) if filing == 1 else 0.0,
            "unemployment": float(rng.choice([0, 0, 5_000, 12_000])),
            "other_income": float(rng.choice([0, 0, 400, 30_000])),
        }
        taxes = yearly_taxes(
            FULL,
            int(given["state"]),
            filing,
            int(given["children"]),
            [given["pay_1"], given["pay_2"]],
            given["unemployment"],
            given["other_income"],
        )
        found = zip(FOUND, (taxes["federal"], taxes["state"], taxes["payroll"]), strict=True)
        made.append(given | {name: round(value, 2) for name, value in found})
    return made


if __name__ == "__main__":
    with PATH.open("w", newline="") as file:
        writer = csv.DictWriter(file, GIVEN + FOUND)
        writer.writeheader()
        writer.writerows(rows())
