import numpy as np
import pandas as pd
import pytest
from ripple_engine.conventions import Status

from pipeline import labour as lab

IND = ["23", "61", "GSLG", "HS"]
OCC = ["11-1011", "25-2021"]
MATRIX = pd.DataFrame(
    {
        "industry": ["236100", "238200", "611100", "999300"],
        "occupation": ["11-1011", "11-1011", "25-2021", "11-1011"],
        "jobs": [30.0, 10.0, 100.0, 20.0],
    }
)


def test_jobs_by_industry_and_occupation() -> None:
    jobs = lab.jobs_by_occupation(MATRIX, IND, OCC)
    assert jobs.tolist() == [[40.0, 0.0], [0.0, 100.0], [20.0, 0.0], [0.0, 0.0]]


def adults(**changes: object) -> pd.DataFrame:
    given = {
        "home": ["0", "1", "1", "2"],
        "person_weight": [1.0, 3.0, 2.0, 9.0],
        "status": [Status.EMPLOYED, Status.EMPLOYED, Status.EMPLOYED, Status.RETIRED],
        "industry": ["6111", "6111", "23", "6111"],
        "employer": [0, 1, 0, 1],
        "occupation": ["11-1011", "11-1011", "", "25-2021"],
        "hours": [400.0, 600.0, 520.0, 0.0],
    }
    return pd.DataFrame(given | changes)


def test_public_workers() -> None:
    assert lab.bea_industry("6111", 1) == "GSLG"
    assert lab.bea_industry("6111", 0) == "61"
    assert lab.bea_industry("6221", 2) == "GFGN"
    assert lab.bea_industry("9211", 2) == "GFGN"
    assert lab.bea_industry("928110P1", 2) == "GFGD"
    assert lab.bea_industry("491", 2) == "GFE"
    assert lab.bea_industry("9211", 1) == "GSLG"


def test_jobs_counted_together_are_shared_by_pay() -> None:
    names = ["23", "GFGD", "GFGN"]
    emp = np.array([[5.0, 0.0], [0.0, 0.0], [30.0, 10.0]])
    shared = lab.share_pooled(emp, np.array([9.0, 3.0, 1.0]), names)
    np.testing.assert_allclose(shared, [[5.0, 0.0], [22.5, 7.5], [7.5, 2.5]])


def test_staff_of_rented_homes_are_counted_under_real_estate() -> None:
    shared = lab.share_pooled(np.array([[6.0], [0.0]]), np.array([5.0, 1.0]), ["ORE", "HS"])
    np.testing.assert_allclose(shared, [[5.0], [1.0]])


def test_people_with_two_jobs_count_once() -> None:
    emp = np.array([[40.0, 10.0]])
    labour = lab.Labour(emp, np.array([[9.0, 6.0]]), np.ones(1), pd.DataFrame(), pd.DataFrame())
    people = lab.jobs_to_people(labour, 40.0)
    np.testing.assert_allclose(people.emp.sum(), 40)
    np.testing.assert_allclose(people.emp * people.wage, emp * labour.wage)


def test_jobs_by_state_follow_the_survey() -> None:
    homes = pd.DataFrame({"home": ["0", "1", "2"], "state": ["39", "06", "06"]})
    emp = np.array([[40.0, 0.0], [0.0, 25.0], [20.0, 75.0], [5.0, 0.0]])
    table = lab.state_jobs(adults(), homes, ["39", "06"], emp, IND)
    np.testing.assert_allclose(table[:, 0], [0.0, 40.0])
    np.testing.assert_allclose(table[:, 1], [25.0, 0.0])
    np.testing.assert_allclose(table[:, 2], [0.0, 95.0])
    np.testing.assert_allclose(table[:, 3], [5 / 6, 25 / 6])  # as everyone is spread


def test_hours() -> None:
    hours = lab.usual_hours(adults(), OCC)
    assert hours[0] == pytest.approx((400 + 3 * 600) / 4)
    assert hours[1] == pytest.approx((400 + 3 * 600 + 2 * 520) / 6)  # nobody working: average


PAY = pd.DataFrame(
    {
        "industry": ["000000", "000000", "236100", "611100"],
        "occupation": ["11-1011", "25-2021", "11-1011", "25-2021"],
        "jobs": [60.0, 100.0, 40.0, 100.0],
        "wage": [10_000.0, 8_000.0, 12_000.0, np.nan],
        "missing": ["", "", "", "*"],
    }
)


def test_missing_pay_is_filled_at_the_industrys_level() -> None:
    table, filled = lab.published_pay(PAY, IND, OCC)
    assert table[0].tolist() == [12_000.0, pytest.approx(9_600.0)]  # this industry pays 1.2x
    assert table[1].tolist() == [10_000.0, 8_000.0]
    assert len(filled) == 7


def test_pay_matches_industry_compensation_and_occupation_bills() -> None:
    emp = np.array([[40.0, 10.0], [5.0, 25.0], [20.0, 75.0], [0.0, 0.0]])
    compensation = np.array([700_000.0, 300_000.0, 1_100_000.0, 0.0])
    built = lab.build_labour(emp, PAY, compensation, IND, OCC)
    cash, _ = lab.published_pay(PAY, IND, OCC)
    bill = built.emp * built.wage
    np.testing.assert_allclose(bill.sum(axis=1), compensation)
    by_job = (emp * cash).sum(axis=0)
    np.testing.assert_allclose(bill.sum(axis=0), by_job * compensation.sum() / by_job.sum())
    np.testing.assert_allclose(
        (bill.sum(axis=1) * built.cash_share)[:3], (emp * cash).sum(axis=1)[:3]
    )
    assert (built.wage > 0).all()
    with pytest.raises(lab.LabourError, match="industries without jobs"):
        lab.build_labour(emp, PAY, compensation + 1, IND, OCC)
    with pytest.raises(lab.LabourError, match="of what employers pay"):
        lab.build_labour(emp, PAY, compensation / 2, IND, OCC)


def test_state_pay_keeps_the_national_level() -> None:
    pay = pd.DataFrame(
        {
            "state": ["39", "06", "39"],
            "occupation": ["11-1011", "11-1011", "25-2021"],
            "jobs": [10.0, 30.0, 5.0],
            "wage": [8_000.0, 12_000.0, 6_000.0],
        }
    )
    table = lab.state_pay(pay, ["39", "06"], OCC, np.array([22_000.0, 9_000.0]))
    assert table[0, 0] == pytest.approx(22_000 * 8 / 11)
    assert table[1, 0] == pytest.approx(22_000 * 12 / 11)
    assert table[1, 1] == pytest.approx(9_000 * 12 / 11)  # not published


def test_turnover_by_the_narrowest_group() -> None:
    rates = pd.DataFrame(
        {
            "industry": ["000000", "230000", "610000", "920000", "000000"],
            "measure": ["quits"] * 4 + ["openings"],
            "rate": [0.02, 0.03, 0.01, 0.005, 0.05],
        }
    )
    np.testing.assert_allclose(lab.turnover(rates, IND, "quits"), [0.09, 0.03, 0.015, 0.06])
    np.testing.assert_allclose(lab.turnover(rates, IND, "openings"), 0.05)
    with pytest.raises(lab.LabourError, match="no national rate"):
        lab.turnover(rates, IND, "hires")


def test_industries_outside_the_pay_survey_have_the_usual_benefits() -> None:
    """Farms aren't surveyed. Here they pay far less than the same jobs pay elsewhere."""
    names, jobs = ["111CA", "23", "61"], np.array([[10.0, 5.0], [40.0, 10.0], [5.0, 100.0]])
    pay = PAY.assign(wage=PAY["wage"].fillna(8_000.0))
    target = np.array([20e3, 700e3, 1_100e3])
    found = lab.build_labour(jobs, pay, target, names, OCC)
    cash, _ = lab.published_pay(pay, names, OCC)
    bill = (jobs * cash).sum(axis=1)
    assert bill[0] > target[0]
    assert found.cash_share[0] == pytest.approx(bill[1:].sum() / target[1:].sum())
    np.testing.assert_allclose(found.cash_share[1:], bill[1:] / target[1:])
    np.testing.assert_allclose((jobs * found.wage).sum(axis=1), target)


def test_part_time_work_lowers_cash_pay_but_not_what_employers_spend() -> None:
    """The pay survey gives full-time pay. Overtime beyond 40 hours a week doesn't raise it."""
    part = lab.paid_hours(adults(hours=[260.0, 260.0, 900.0, 0.0], employer=[0, 0, 0, 0]), IND)
    assert part.tolist() == [1.0, 0.5, pytest.approx((1 * 0.5 + 3 * 0.5 + 2 * 1) / 6), part[2]]
    emp = np.array([[40.0, 10.0], [5.0, 25.0], [20.0, 75.0], [0.0, 0.0]])
    target = np.array([700_000.0, 300_000.0, 1_100_000.0, 0.0])
    full = lab.build_labour(emp, PAY, target, IND, OCC)
    short = lab.build_labour(emp, PAY, target, IND, OCC, part)
    np.testing.assert_allclose(short.wage, full.wage)
    np.testing.assert_allclose(short.cash_share[:3], (full.cash_share * part)[:3])
