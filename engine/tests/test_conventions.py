import math

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from ripple_engine import conventions as c


def test_unit_conversions() -> None:
    assert c.annual_to_quarterly(52_000.0) == 13_000.0
    assert c.monthly_to_quarterly(1_000.0) == 3_000.0
    assert c.weekly_to_quarterly(40.0) == 520.0


def test_unit_conversions_accept_arrays_and_leave_them_alone() -> None:
    annual = np.array([52_000.0, 4.0])
    np.testing.assert_array_equal(c.annual_to_quarterly(annual), [13_000.0, 1.0])
    np.testing.assert_array_equal(annual, [52_000.0, 4.0])


@pytest.mark.parametrize(
    ("start", "quarter", "label"),
    [("2027Q1", 0, "2027Q1"), ("2027Q1", 5, "2028Q2"), ("2027Q4", 1, "2028Q1")],
)
def test_quarter_label(start: str, quarter: int, label: str) -> None:
    assert c.quarter_label(start, quarter) == label


@pytest.mark.parametrize("start", ["2027Q5", "2027Q0", "2027", "27Q1", "2027Q1x"])
def test_quarter_label_rejects_bad_start(start: str) -> None:
    with pytest.raises(ValueError, match="start"):
        c.quarter_label(start, 0)


def test_quarter_label_rejects_negative_quarter() -> None:
    with pytest.raises(ValueError, match="quarter"):
        c.quarter_label("2027Q1", -1)


@pytest.mark.parametrize(
    ("gap", "scale", "ok"),
    [
        (0.90, 100.0, True),  # $1 floor applies
        (1.10, 100.0, False),
        (900.0, 1e12, True),  # 1e-9 of a trillion is $1,000
        (1_100.0, 1e12, False),
        (-900.0, 1e12, True),
        (-1.10, -100.0, False),
        (math.nan, 100.0, False),
        (0.0, math.nan, False),
        (5.0, math.inf, False),
    ],
)
def test_money_balances(gap: float, scale: float, ok: bool) -> None:
    assert c.money_balances(gap, scale) is ok


def test_weighted_total() -> None:
    assert c.weighted_total(np.array([2.0, 3.0]), np.array([10.0, 20.0])) == 80.0


def test_weighted_total_rejects_mismatched_shapes() -> None:
    with pytest.raises(ValueError, match="shape"):
        c.weighted_total(np.ones(2), np.ones(1))


# Whole weights and whole-dollar values: magnitudes near the smallest float can't double exactly.
WEIGHTED_RECORDS = st.tuples(st.integers(0, 10**6), st.integers(-(10**9), 10**9))


@given(st.lists(WEIGHTED_RECORDS, min_size=1, max_size=50))
def test_doubling_weights_doubles_totals(records: list[tuple[int, int]]) -> None:
    weights, values = np.array(records, dtype=np.float64).T
    assert c.weighted_total(2 * weights, values) == 2 * c.weighted_total(weights, values)


def test_enumeration_codes_are_fixed() -> None:
    """Codes are stored in data files, so renumbering would silently corrupt them."""
    assert [m.name for m in c.Status] == [
        "EMPLOYED",
        "UNEMPLOYED",
        "RETRAINING",
        "GIG_PART_TIME",
        "OUT_OF_WORKFORCE",
        "RETIRED",
    ]
    assert [m.name for m in c.Tenure] == ["RENT", "OWN_MORTGAGE", "OWN_OUTRIGHT"]
    assert [m.name for m in c.AreaType] == ["CITY", "SUBURB", "RURAL"]
    assert [m.name for m in c.HouseholdKind] == [
        "SINGLE",
        "COUPLE",
        "SINGLE_PARENT",
        "COUPLE_PARENTS",
        "OTHER",
    ]
    assert [m.name for m in c.Sector] == ["HOUSEHOLDS", "FIRMS", "GOVERNMENT", "REST_OF_WORLD"]
    assert [m.name for m in c.Situation] == [
        "MAIN_EARNER_LAID_OFF",
        "SECOND_EARNER_LAID_OFF",
        "HOURS_OR_PAY_CUT",
        "BENEFITS_ENDING",
        "PRICES_FALL",
        "ONE_OFF_PAYMENT",
        "REGULAR_PAYMENT",
        "TAX_CHANGE",
        "LOWER_PAID_OFFER",
        "RETRAINING_AVAILABLE",
    ]
    for enum in (c.Status, c.Tenure, c.AreaType, c.HouseholdKind, c.Sector, c.Situation):
        assert [int(m) for m in enum] == list(range(len(enum)))


def test_trace_id_lowercases_codes() -> None:
    assert c.trace_id("employment", "industry", "111CA", "delta") == (
        "employment.industry.111ca.delta"
    )
    assert c.trace_id("exposure", "occupation", "43-4051") == "exposure.occupation.43-4051"


@pytest.mark.parametrize("parts", [(), ("total",), ("a", ""), ("a", "b.c"), ("a", "b c")])
def test_trace_id_rejects_malformed(parts: tuple[str, ...]) -> None:
    with pytest.raises(ValueError, match="trace id"):
        c.trace_id(*parts)
