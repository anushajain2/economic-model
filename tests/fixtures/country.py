"""An invented country as tidy tables: five industries, three jobs, two states, random people.

Everything is made up, and only the national totals are made to agree with each other.
"""

from typing import Any

import numpy as np
import pandas as pd
from ripple_engine.conventions import Status, Tenure

from pipeline.crosswalks.spending import accounts_names
from pipeline.economy import WAGE_SERIES
from pipeline.parse.bls_ce_pumd import LINES

INDUSTRIES = ("23", "5415", "HS", "61", "GSLG")
JOBS = ("11-1011", "25-2021", "47-2061")
STATES = ("06", "39")
WORKERS = 60_000.0
HOMES = 2_500
QUARTER = 9_000.0  # usual cash pay
PAY = {"11-1011": 14_000.0, "25-2021": 9_000.0, "47-2061": 8_000.0}
MATRIX = {("236100", "47-2061"): 14e3, ("236100", "11-1011"): 2e3, ("541500", "11-1011"): 12e3,
          ("541500", "47-2061"): 3e3, ("611100", "25-2021"): 22e3, ("611100", "11-1011"): 3e3,
          ("999300", "11-1011"): 7e3}  # fmt: skip
PUBLIC_TEACHERS = 0.7
PENSION = 1_500.0
BENEFITS = 1.3  # what employers spend for each dollar of cash pay


def people(seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The main survey: homes and adults, where each home stands for 20."""
    rng = np.random.default_rng(seed)
    homes, adults = [], []
    codes = list(MATRIX)
    odds = np.array(list(MATRIX.values())) / sum(MATRIX.values())
    for one in range(HOMES):
        partner, others = rng.random() < 0.5, int(rng.random() < 0.1)
        children = rng.poisson(0.4, 3) * (rng.random() < 0.5)
        tenure = int(rng.integers(3))
        members = []
        for place in range(1 + partner + others):
            age = int(rng.integers(20, 85))
            working = age < 67 and rng.random() < 0.8
            looking = age < 67 and not working and rng.random() < 0.3
            industry, job = codes[rng.choice(len(codes), p=odds)]
            in_market = working or looking
            # Most others of working age had a job in the last few years.
            has_job = in_market or (age < 67 and rng.random() < 0.6)
            retired = age >= 67
            status = Status.EMPLOYED if working else Status.UNEMPLOYED if looking else (
                Status.RETIRED if retired else Status.OUT_OF_WORKFORCE)  # fmt: skip
            public = industry.startswith("6111") and rng.random() < PUBLIC_TEACHERS
            members.append(
                {
                    "home": str(one),
                    "person_weight": 20.0,
                    "age": age,
                    "head": place == 0,
                    "marital": 0 if partner else 4,
                    "education": int(rng.integers(4)),
                    "status": int(status),
                    "occupation": job.replace("-", "") if has_job else "",
                    "industry": industry.rstrip("0") if has_job else "",
                    "employer": int(public or industry.startswith("9993")) if has_job else 0,
                    "earnings": PAY[job] * rng.lognormal(0, 0.4) if working else 0.0,
                    "hours": 520.0 if working else 0.0,
                    "weeks": 52.0 if working else float(rng.integers(0, 40)),
                    "employer_insurance": working,
                    "medicare": retired,
                    "medicaid": bool(rng.random() < 0.15),
                    "social_security": 5_000.0 if retired else 0.0,
                    "pension": PENSION if retired else 0.0,
                    "interest": 500.0 if retired else -20.0,
                    "other_income": 300.0 if one % 7 == 0 else 0.0,
                }
            )
        adults += members
        n_children = int(children.sum())
        homes.append(
            {
                "home": str(one),
                "weight": 20.0,
                "state": STATES[int(rng.random() < 0.4)],
                "region": int(rng.integers(1, 5)),
                "area": int(rng.integers(3)),
                "kind": _kind(partner, n_children, others),
                "tenure": tenure,
                "partner": partner,
                "children_0_4": int(children[0]),
                "children_5_12": int(children[1]),
                "children_13_17": int(children[2]),
                "housing_cost": float(rng.uniform(2_000, 6_000)),
                "home_value": 0.0 if tenure == Tenure.RENT else float(rng.uniform(1e5, 6e5)),
                "income": sum(m["earnings"] + m["social_security"] for m in members),
            }
        )
    return pd.DataFrame(homes), pd.DataFrame(adults)


def _kind(partner: bool, children: int, others: int) -> int:
    return 4 if others else int(partner) + 2 * int(children > 0)


def donors(seed: int) -> pd.DataFrame:
    """Every kind and tenure, many times over."""
    rng = np.random.default_rng(seed)
    n = 1_500
    return pd.DataFrame(
        {
            "weight": rng.uniform(1, 3, n),
            "kind": np.arange(n) % 5,
            "tenure": np.arange(n) // 5 % 3,
            "income": rng.lognormal(9.6, 0.7, n),
            "children": rng.integers(0, 4, n),
        }
    )


def tables() -> dict[str, pd.DataFrame]:
    homes, adults = people()
    rng = np.random.default_rng(5)
    wealth = donors(1).assign(
        kind=lambda table: table["kind"] % 4,
        age=rng.integers(20, 90, 1_500),
        education=rng.integers(0, 4, 1_500),
        liquid_savings=rng.lognormal(8, 1.5, 1_500),
        card_balance=800.0,
        card_limit=rng.choice([0.0, 5_000.0], 1_500),
        debt_payment=300.0,
        retirement_savings=20_000.0,
        dividends=rng.choice([0.0, 200.0], 1_500),
        interest=50.0,
        business_income=lambda table: 6_300.0 * (np.arange(len(table)) % 11 == 0),
        own_business=lambda table: 1_000.0 * (np.arange(len(table)) % 11 == 0),
    )
    spenders = donors(2).assign(
        region=rng.integers(1, 5, 1_500), record=[str(i) for i in range(1_500)]
    )
    lines = spenders.merge(pd.DataFrame({"line": LINES}), how="cross")
    lines["amount"] = rng.gamma(2, 150, len(lines))
    economy = _economy(float(homes["weight"].sum()))
    occupation_jobs = {job: sum(n for (_, j), n in MATRIX.items() if j == job) for job in JOBS}
    return economy | {
        "survey_homes": homes,
        "survey_adults": adults,
        "wealth_homes": wealth,
        "spending_homes": lines,
        "savings_check": pd.DataFrame(
            {
                "weight": 1.0,
                "kind": np.arange(400) % 5,
                "region": np.arange(400) // 5 % 4 + 1,
                "income": rng.lognormal(9.6, 0.7, 400),
                "savings": rng.lognormal(8, 1.5, 400),
            }
        ),
        "matrix_jobs": pd.DataFrame(
            [
                {"industry": place, "occupation": j, "jobs": n * share}
                for (i, j), n in MATRIX.items()
                for place, share in (
                    [(i, 1 - PUBLIC_TEACHERS), ("999200", PUBLIC_TEACHERS)]
                    if i == "611100"
                    else [(i, 1.0)]
                )
            ]
        ),
        "wages_by_industry": pd.DataFrame(
            [
                {
                    "industry": "000000",
                    "occupation": j,
                    "jobs": occupation_jobs[j],
                    "wage": PAY[j],
                    "missing": "",
                }
                for j in JOBS
            ]
        ),
        "wages_by_state": pd.DataFrame(
            [
                {
                    "state": s,
                    "occupation": j,
                    "jobs": 100.0,
                    "wage": PAY[j] * (1 + 0.2 * (s == "06")),
                    "missing": "",
                }
                for s in STATES
                for j in JOBS
            ]
        ),
        "occupations": pd.DataFrame(
            {"occupation": JOBS, "title": ["Chiefs", "Teachers", "Labour"]}
        ),
        "turnover": pd.DataFrame(
            {"industry": "000000", "measure": ["quits", "openings"], "rate": [0.02, 0.05]}
        ),
        "price_parities": pd.DataFrame(
            {"state": ["06", "39"], "metropolitan": True, "index": [1.12, 0.92]}
        ),
        "consumer_prices": pd.DataFrame(
            {"series": "CUUR0000SA0", "year": [2022, 2023], "month": 13, "value": [100.0, 104.0]}
        ),
        "company_sizes": pd.DataFrame(
            {
                # Construction as a whole, then one part of it that must not count again.
                "industry": ["23"] * 3 + ["236"] * 3,
                "size": ["small", "medium", "large"] * 2,
                "jobs": [50.0, 30.0, 20.0, 5.0, 5.0, 15.0],
            }
        ),
        "ai_use": pd.DataFrame({"sector": ["23", "54"], "share": [0.02, 0.06]}),
        "share_ownership": pd.DataFrame(
            {
                "series": ["FL263064105", "FL893064105"] * 2,
                "year": [2022, 2022, 2023, 2023],
                "value": [50.0, 100.0, 18.0, 100.0],
            }
        ),
        **_work(),
    }


def _work() -> dict[str, pd.DataFrame]:
    onet = [f"{job}.00" for job in JOBS]
    return {
        "tasks": pd.DataFrame(
            {"task": ["1", "2", "3"], "onet_occupation": onet, "statement": "Do"}
        ),
        "task_ratings": pd.DataFrame(
            {"task": ["1", "2", "3"], "onet_occupation": onet, "importance": 4.0,
             "times_a_year": 250.0, "relevance": 1.0}
        ),
        "task_activities": pd.DataFrame(
            {"task": ["1", "2", "3"], "activity": ["4.A.1", "4.A.2", "4.A.2"],
             "title": ["Plan", "Explain", "Explain"]}
        ),
        "job_titles": pd.DataFrame(
            {"onet_occupation": [onet[0], onet[0], "99-9999.00"],
             "title": ["Head", "Boss", "Ghost"]}
        ),
        "related_occupations": pd.DataFrame({"before": onet[:1], "after": onet[1:2]}),
        "leaving_work": pd.DataFrame(
            {"year": 2023, "industry": [5, 10], "public": [False, True],
             "workers": [100.0, 50.0], "to_search": [1.0, 0.5], "lost_job": [0.6, 0.25]}
        ),
        "job_losers": pd.DataFrame(
            {"year": 2023, "industry": [3, 9, 10, 10, -1],
             "public": [False, False, False, True, False],
             "looking": [10.0, 10.0, 4.0, 6.0, 5.0], "lost_job": [5.0, 4.0, 1.0, 3.0, 0.0]}
        ),
        "job_loss_spells": pd.DataFrame(
            {"year": [2023, 2023, 2022], "weeks": [4, 30, 1], "people": [3.0, 1.0, 50.0]}
        ),
        "occupation_moves": pd.DataFrame(
            {"before": ["0010", "0010"], "after": ["0010", "2300"], "people": [9.0, 1.0]}
        ),
        "licences": pd.DataFrame(
            {"census": ["0010", "2300"], "workers": [10.0, 10.0], "licensed": [0.0, 9.0]}
        ),
        "occupation_codes": pd.DataFrame(
            {"census": ["0010", "2300", "6260"], "standard": [j.replace("-", "") for j in JOBS]}
        ),
        "pay_after_spells": pd.DataFrame(
            {"quarters_out": [0, 2], "change": [0.0, -0.08], "people": [50, 40]}
        ),
    }  # fmt: skip


def _economy(homes: float) -> dict[str, pd.DataFrame]:
    """Industry tables whose pay fits the jobs, with one product for each industry."""
    cash = {name: 0.0 for name in INDUSTRIES}
    for (industry, job), count in MATRIX.items():
        name = {"236100": "23", "541500": "5415", "611100": "61", "999300": "GSLG"}[industry]
        public = count * PUBLIC_TEACHERS if name == "61" else 0.0
        cash[name] += (count - public) * PAY[job] * BENEFITS
        cash["GSLG"] += public * PAY[job] * BENEFITS
    pay = np.array([cash[name] for name in INDUSTRIES])
    inputs = np.full((5, 5), 0.06)
    surplus = np.array([0.1, 0.15, 0.6, 0.05, 0.0])  # of output
    output = np.where(pay > 0, pay / (0.69 - surplus), homes * 4_500)
    surplus = np.where(pay > 0, surplus, 0.69)
    flows = inputs * output
    final = output - flows.sum(axis=1)
    names = [name for group in accounts_names().values() for name in group]
    # Consumption: most of what is left of every product, and all of housing.
    consumed = final * np.array([0.6, 0.8, 1.0, 0.9, 0.1])
    housing = names.index("Housing and utilities")
    shares = np.full(len(names), 1.0 / (len(names) - 1))
    shares[housing] = 0.0
    bridge = np.outer(shares, np.where(np.array(INDUSTRIES) == "HS", 0, consumed))
    bridge[housing, 2] = consumed[2]
    government = np.where(np.array(INDUSTRIES) == "GSLG", final - consumed, 0.0)
    rest = final - consumed - government
    spending = consumed.sum()
    surplus_paid = surplus[[0, 1, 3]] @ output[[0, 1, 3]]
    totals = {
        "A191RC": ("Gross domestic product", final.sum()),
        "A4002C": ("Compensation of employees, paid", pay.sum()),
        "A4102C": ("Wages and salaries", pay.sum() / BENEFITS),
        "DPCERC": ("Personal consumption expenditures", spending),
        "B075RC": ("Payable by corporations and other enterprises", 0.06 * surplus_paid),
        "B102RC": ("Payable by corporations and other enterprises", 0.02 * surplus_paid),
        "N3111C": ("Construction", 0.05 * surplus_paid),
        "N3161C": ("Professional, scientific, and technical services", 0.03 * surplus_paid),
        "N3171C": ("Educational services", 0.001 * surplus_paid),
        "N3165C": ("Management of companies and enterprises", 0.01 * surplus_paid),
        "A449RC": ("Net dividends", 0.2 * surplus_paid),
        "B3376C": ("Dividends", 0.036 * surplus_paid),
        "B703RC": ("Personal dividend income", 0.2 * surplus_paid),
        "Y379RC": ("Imputed dividends received by persons", 0.02 * surplus_paid),
        "B1447C": ("Persons", 0.18 * surplus_paid),
        "A041RC": ("Proprietors' income", 0.2 * surplus_paid),
        "B1200C": ("Net profit of partnerships, IRS", 0.12 * surplus_paid),
        "B1138C": ("Persons", 0.02 * spending),
        "W155RC": ("Rental income of persons", 0.01 * spending),
        "Y208RC": ("Actual household contributions", 0.02 * pay.sum()),
        "Y203RC": ("Actual employer contributions", 0.03 * pay.sum()),
        "A063RC": ("Government social benefits to persons", 0.2 * spending),
        "W823RC": ("Social security", 0.09 * spending),
        "W824RC": ("Medicare", 0.02 * spending),
        "W729RC": ("Medicaid", 0.02 * spending),
        "W825RC": ("Unemployment insurance", 0.01 * spending),
        "W811RC": ("Refundable tax credits", 0.01 * spending),
        "TRP600": ("Supplemental Nutrition Assistance Program (SNAP)", 0.005 * spending),
        "TRP700": ("Supplemental security income", 0.005 * spending),
        "B1599C": ("Supplemental security income", 0.001 * spending),
        "B1598C": ("Family assistance", 0.001 * spending),
        "B1600C": ("General assistance", 0.001 * spending),
        "B1601C": ("Energy assistance", 0.001 * spending),
        "B4930C": ("Group health insurance", 0.02 * spending),
        "DIMPRC": ("Financial services furnished without payment", 0.005 * spending),
        "DMPARC": ("Medical products, appliances, and equipment", 0.03 * spending),
        "A074RC": ("Personal current taxes", 0.145 * spending),
        "W071RC": ("Personal current taxes", 0.043 * spending),
    }
    for series, wages in WAGE_SERIES.values():
        totals |= {series: ("Compensation", BENEFITS), wages: ("Wages", 1.0)}
    codes = list(INDUSTRIES)
    return {
        "io_make": _long(np.diag(output), codes, codes, ("industry", "commodity")),
        "io_use": _long(
            np.column_stack([flows, consumed, 0.8 * rest, 0.2 * rest, government]),
            codes,
            [*codes, "F010", "F02E", "F040", "F10C"],
            ("commodity", "buyer"),
        ),
        "io_imports": _long(0 * flows, codes, codes, ("commodity", "buyer")),
        "io_value_added": _long(
            np.column_stack([pay, surplus * output, 0.01 * output]),
            codes,
            ["compensation", "operating_surplus", "production_taxes"],
            ("industry", "kind"),
        ),
        "national_accounts": pd.DataFrame(
            [
                {"series": code, "label": label, "year": year, "value": value}
                for code, (label, value) in totals.items()
                for year in (2021, 2023)
            ]
        ),
        "spending_bridge": _long(bridge, names, codes, ("category", "commodity"))
        .rename(columns={"value": "producers"})
        .assign(transport=0.0, wholesale=0.0, retail=0.0),
    }


def _long(values: Any, rows: list[str], cols: list[str], names: tuple[str, str]) -> pd.DataFrame:
    table = pd.DataFrame(values, index=pd.Index(rows, name=names[0]), columns=cols)
    return table.reset_index().melt(names[0], var_name=names[1], value_name="value")
