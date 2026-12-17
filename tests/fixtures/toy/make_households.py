"""200 made-up households whose jobs, pay and spending add up to the toy economy.

Each of the 12 combinations of state, industry and occupation has 14 households, weighted so
that their workers fill exactly the jobs that output requires. Another 32 households have
nobody in work. Every household spends exactly its income after tax, so nothing drifts: pay is
taxed at a flat rate, and people who have retired also get a public and a private pension.
"""

import numpy as np
from ripple_engine.conventions import NO_INDEX, HouseholdKind, Status, Tenure
from ripple_engine.types import HouseholdArrays

from tests.fixtures.toy import economy as toy
from tests.fixtures.toy import law

N_HOUSEHOLDS = 200
STATE_SHARES = (0.6, 0.4)  # of every industry's jobs

# What $420 of spending buys: rows are categories, columns Farm, Factory and Services.
CATEGORIES = (
    "housing",
    "other_committed",
    "groceries",
    "eating_out",
    "transport",
    "travel_and_entertainment",
    "big_purchases",
    "other_flexible",
)
PURCHASES = np.array(
    [
        [0.0, 0.0, 126.0],
        [0.0, 13.0, 50.0],
        [40.0, 5.0, 5.0],
        [14.0, 4.0, 16.0],
        [0.0, 40.0, 10.0],
        [0.0, 10.0, 24.0],
        [0.0, 28.0, 1.0],
        [6.0, 20.0, 8.0],
    ]
)
BUDGET_SHARES = PURCHASES.sum(axis=1) / PURCHASES.sum()
PCE_TO_INDUSTRY = PURCHASES / PURCHASES.sum(axis=1, keepdims=True)

PUBLIC_PENSION, PRIVATE_PENSION = 3_000.0, 1_000.0  # a quarter, by retired household
CUSHION_MONTHS = (0.5, 2.0, 4.5, 8.0)

# The 14 working households of each cell: kind, status of each adult, children by age band.
_W, _O = Status.EMPLOYED, Status.OUT_OF_WORKFORCE
WORKING = (
    (HouseholdKind.SINGLE, (_W,), (0, 0, 0)),
    (HouseholdKind.SINGLE, (_W,), (0, 0, 0)),
    (HouseholdKind.SINGLE, (_W,), (0, 0, 0)),
    (HouseholdKind.COUPLE, (_W, _W), (0, 0, 0)),
    (HouseholdKind.COUPLE, (_W, _W), (0, 0, 0)),
    (HouseholdKind.COUPLE, (_W, _O), (0, 0, 0)),
    (HouseholdKind.SINGLE_PARENT, (_W,), (1, 0, 0)),
    (HouseholdKind.SINGLE_PARENT, (_W,), (0, 1, 1)),
    (HouseholdKind.COUPLE_PARENTS, (_W, _W), (1, 1, 0)),
    (HouseholdKind.COUPLE_PARENTS, (_W, _W), (0, 2, 0)),
    (HouseholdKind.COUPLE_PARENTS, (_W, _O), (2, 0, 0)),
    (HouseholdKind.COUPLE_PARENTS, (_W, _O), (0, 0, 2)),
    (HouseholdKind.OTHER, (_W, _W), (0, 0, 0)),
    (HouseholdKind.OTHER, (_W, _O), (0, 0, 0)),
)
WORKERS_PER_CELL = sum(status is _W for _, adults, _ in WORKING for status in adults)
NOT_WORKING = (
    (HouseholdKind.SINGLE, (Status.UNEMPLOYED,), (0, 0, 0)),
    (HouseholdKind.SINGLE, (Status.RETIRED,), (0, 0, 0)),
    (HouseholdKind.COUPLE, (Status.RETIRED, Status.RETIRED), (0, 0, 0)),
    (HouseholdKind.COUPLE, (Status.RETIRED, _O), (0, 0, 0)),
)
NOT_WORKING_WEIGHT = 5.0


def exact_output() -> np.ndarray:
    """Output in units, to full precision."""
    return np.linalg.solve(np.eye(3) - toy.A, toy.FINAL_DEMAND)


def make_households(copies: int = 1) -> HouseholdArrays:
    """The households, with money in dollars a quarter.

    copies: how many records share each household's weight. More records make luck matter less.
    """
    jobs = toy.WORKERS_PER_UNIT * exact_output()[:, None]
    rows: list[tuple[int, int, int, float, tuple[HouseholdKind, tuple[Status, ...], object]]] = []
    for state, share in enumerate(STATE_SHARES):
        for industry in range(3):
            for occupation in range(2):
                weight = jobs[industry, occupation] * share / WORKERS_PER_CELL
                rows += [(state, industry, occupation, weight, kind) for kind in WORKING]
    for i in range(N_HOUSEHOLDS - len(rows)):
        kind = NOT_WORKING[i % len(NOT_WORKING)]
        state = int(i // len(NOT_WORKING) % 8 >= 5)  # 5 of every 8 live in the first state
        rows.append((state, i % 3, i % 2, NOT_WORKING_WEIGHT, kind))

    household, status, industry_of, occupation_of, wage = [], [], [], [], []
    rows = [(*row[:3], row[3] / copies, row[4]) for row in rows for _ in range(copies)]
    for h, (_, industry, occupation, _, (_, adults, _)) in enumerate(rows):
        for adult in adults:
            in_labour_force = adult in (Status.EMPLOYED, Status.UNEMPLOYED)
            household.append(h)
            status.append(int(adult))
            industry_of.append(industry if in_labour_force else NO_INDEX)
            occupation_of.append(NO_INDEX if adult is Status.RETIRED else occupation)
            wage.append(toy.HOURLY_WAGE[occupation] * toy.HOURS if in_labour_force else 0.0)

    p_household, p_status = np.array(household), np.array(status)
    p_wage, employed = np.array(wage), p_status == Status.EMPLOYED
    weight = np.array([row[3] for row in rows])
    n = len(rows)
    wages = np.bincount(p_household, weights=p_wage * employed, minlength=n)
    consumption = toy.CONSUMPTION.sum() * toy.DOLLARS_PER_UNIT
    retired = np.bincount(p_household, weights=p_status == Status.RETIRED, minlength=n) > 0
    public, private = PUBLIC_PENSION * retired, PRIVATE_PENSION * retired
    tax = wages * law.CASH_SHARE * law.PAYROLL_RATE
    dividends = consumption - weight @ (wages - tax + public + private)

    # Households without work live on dividends; working ones own less of companies.
    ownership = np.where(wages > 0, 1.0 + np.arange(n) // copies % 3, 12.0)
    equity_share = ownership / (weight @ ownership)
    spending = wages - tax + public + private + dividends * equity_share

    committed = spending * BUDGET_SHARES[:2].sum()
    cushion = np.array([CUSHION_MONTHS[h // copies % 4] for h in range(n)])
    zeros = np.zeros(len(household), dtype=np.int64)
    return HouseholdArrays(
        hh_weight=weight,
        hh_state=np.array([row[0] for row in rows]),
        hh_area=np.arange(n) // copies % 3,
        hh_kind=np.array([int(row[4][0]) for row in rows]),
        hh_tenure=np.arange(n) // copies % len(Tenure),
        hh_children=np.array([row[4][2] for row in rows]),
        hh_income_fifth=1 + np.argsort(np.argsort(spending, kind="stable"), kind="stable") * 5 // n,
        hh_housing_cost=spending * BUDGET_SHARES[0],
        hh_committed_other=spending * BUDGET_SHARES[1],
        hh_flexible_budget=spending * BUDGET_SHARES[2:].sum(),
        hh_budget_shares=np.tile(BUDGET_SHARES, (n, 1)),
        hh_liquid_savings=committed / 3 * cushion,
        hh_credit_available=committed / 3,
        hh_min_debt_payment=np.zeros(n),
        hh_retirement_savings=np.zeros(n),
        hh_equity_share=equity_share,
        hh_business_part=np.ones(n),
        hh_dividend_part=np.zeros(n),
        hh_public_income=np.asarray(public, dtype=np.float64),
        hh_social_security=np.zeros(n),
        hh_private_income=np.asarray(private, dtype=np.float64),
        hh_private_taxed=np.asarray(private, dtype=np.float64),
        hh_private_dividends=np.zeros(n),
        hh_plan_own=np.zeros(n),
        hh_plan_employer=np.zeros(n),
        hh_own_rent=np.zeros(n),
        hh_other_means=np.zeros(n),
        p_household=p_household,
        p_age=np.where(p_status == Status.RETIRED, 70, 30 + 5 * (np.arange(len(household)) % 7)),
        # Adults who share a home without being a couple are single.
        p_marital=np.array([4 * (rows[h][4][0] is HouseholdKind.OTHER) for h in household]),
        p_education=zeros,
        p_status=p_status,
        p_occupation=np.array(occupation_of),
        p_industry=np.array(industry_of),
        p_wage=p_wage,
        p_hours=np.where(employed, toy.HOURS, 0.0),
        p_employer_insurance=employed,
        p_ui_weekly=np.zeros(len(household)),
        p_ui_weeks=zeros,
        p_quarters_out=(p_status == Status.UNEMPLOYED).astype(np.int64),
    )
