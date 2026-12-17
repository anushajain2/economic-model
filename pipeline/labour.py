"""Build jobs, pay, hours and turnover by industry, occupation and state for the base year."""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd
from ripple_engine.conventions import MONTHS_PER_QUARTER, FloatArray, Status

from pipeline.balance import RasResult, large_changes, ras
from pipeline.crosswalks.checks import matched
from pipeline.crosswalks.industries import (
    GOVERNMENT,
    POOLED,
    covering,
    industry_of,
    naics_to_bea,
)
from pipeline.surveys import FEDERAL, PRIVATE

CROSS_INDUSTRY = "000000"
FULL_TIME_HOURS = 520.0  # a quarter of 40-hour weeks, which the pay survey assumes


class LabourError(ValueError):
    """Job and pay tables don't fit together."""


@dataclass(frozen=True, eq=False)
class Labour:
    """Jobs are people; pay is everything the employer spends, in dollars a quarter per job."""

    emp: FloatArray  # [I, O]
    wage: FloatArray  # [I, O]
    cash_share: FloatArray  # [I]
    filled: pd.DataFrame  # cells whose pay wasn't published
    changes: pd.DataFrame  # cells that balancing changed by more than 10%


def jobs_by_occupation(
    matrix: pd.DataFrame,
    industries: Sequence[str],
    occupations: Sequence[str],
    reports: Path | None = None,
) -> FloatArray:
    """Jobs by industry and occupation, [I, O]."""
    table = matched(naics_to_bea(matrix), "bea", "jobs", "jobs_by_industry", reports)
    table["known"] = table["occupation"].where(table["occupation"].isin(list(occupations)), "")
    table = matched(table, "known", "jobs", "jobs_by_occupation", reports)
    wide = table.pivot_table(index="bea", columns="occupation", values="jobs", aggfunc="sum")
    jobs = wide.reindex(index=list(industries), columns=list(occupations)).fillna(0.0)
    result: FloatArray = jobs.to_numpy(dtype=np.float64)
    return result


def share_pooled(
    emp: FloatArray, compensation: FloatArray, industries: Sequence[str]
) -> FloatArray:
    """Split jobs counted together, such as defence and other federal jobs, by pay."""
    shared, place = emp.copy(), {name: i for i, name in enumerate(industries)}
    for group in POOLED:
        rows = [place[name] for name in group if name in place]
        paid = compensation[rows]
        if len(rows) > 1 and paid.sum() > 0:
            shared[rows] = np.outer(paid / paid.sum(), emp[rows].sum(axis=0))
    return shared


def jobs_to_people(labour: "Labour", workers: float) -> "Labour":
    """Count workers once each, with the same total pay. Some hold two jobs, and the jobs leave
    out the self-employed."""
    share = workers / float(labour.emp.sum())
    return replace(labour, emp=labour.emp * share, wage=labour.wage / share)


def published_pay(
    pay: pd.DataFrame, industries: Sequence[str], occupations: Sequence[str]
) -> tuple[FloatArray, pd.DataFrame]:
    """Cash pay by industry and occupation, [I, O], and the cells that had to be filled.

    Where a cell isn't published: the occupation's national pay times the industry's usual
    level, which is its average pay for the jobs that are published over those jobs' national
    pay.
    """
    national = pay[pay["industry"] == CROSS_INDUSTRY].set_index("occupation")["wage"]
    everywhere = national.reindex(list(occupations))
    if everywhere.isna().any():
        fallback = float(national.mean())
        everywhere = everywhere.fillna(fallback)
    detail = naics_to_bea(pay[pay["industry"] != CROSS_INDUSTRY])
    detail = detail[(detail["bea"] != "") & detail["wage"].notna() & (detail["jobs"] > 0)]
    detail = detail.assign(bill=detail["wage"] * detail["jobs"])
    sums = detail.groupby(["bea", "occupation"])[["bill", "jobs"]].sum()
    known = (sums["bill"] / sums["jobs"]).unstack()
    table = known.reindex(index=list(industries), columns=list(occupations))
    jobs = sums["jobs"].unstack().reindex(index=table.index, columns=table.columns)
    usual = (jobs * everywhere).sum(axis=1)
    level = ((jobs * table).sum(axis=1) / usual.where(usual > 0)).fillna(1.0)
    estimate = np.outer(level, everywhere)
    gaps = table.isna().to_numpy()
    i, j = np.nonzero(gaps)
    filled = pd.DataFrame(
        {
            "industry": [industries[k] for k in i],
            "occupation": [occupations[k] for k in j],
            "wage": estimate[i, j],
        }
    )
    result: FloatArray = np.where(gaps, estimate, table.to_numpy(dtype=np.float64))
    return result, filled


def balance_pay(
    emp: FloatArray,
    cash_pay: FloatArray,
    compensation: FloatArray,
    industries: Sequence[str],
    occupations: Sequence[str],
) -> tuple[FloatArray, RasResult, pd.DataFrame]:
    """Pay per job whose totals match each industry's compensation and each occupation's bill.

    Occupation totals are the pay survey's, scaled to national compensation. Benefits and
    employer taxes are part of pay, so every industry's figures rise to include them.
    """
    paid = compensation * (emp.sum(axis=1) > 0)
    unpaid = float(compensation.sum() - paid.sum())
    if unpaid > 0:
        raise LabourError(f"{unpaid:,.0f} of pay is in industries without jobs")
    bill = emp * cash_pay
    scale = compensation.sum() / bill.sum()
    rows = np.divide(paid, bill.sum(axis=1), out=np.zeros_like(paid), where=bill.sum(axis=1) > 0)
    start = bill * rows[:, None]  # each industry's own level of benefits
    result = ras(start, paid, bill.sum(axis=0) * scale)
    wage = np.divide(result.matrix, emp, out=np.zeros_like(emp), where=emp > 0)
    changes = large_changes(start, result.matrix, list(industries), list(occupations), "pay")
    usual = np.divide(result.matrix.sum(axis=0), emp.sum(axis=0), out=np.zeros(emp.shape[1]),
                      where=emp.sum(axis=0) > 0)  # fmt: skip
    return np.where(emp > 0, wage, usual), result, changes


def build_labour(
    emp: FloatArray,
    pay: pd.DataFrame,
    compensation: FloatArray,
    industries: Sequence[str],
    occupations: Sequence[str],
    hours: FloatArray | None = None,
) -> Labour:
    """Jobs and pay that agree with industry compensation.

    hours: paid hours by industry as a share of full-time hours, [I]. The pay survey gives
    full-time pay, which is more than part-time workers take home.
    """
    cash, filled = published_pay(pay, industries, occupations)
    wage, _, changes = balance_pay(emp, cash, compensation, industries, occupations)
    bill, total = (emp * cash).sum(axis=1), (emp * wage).sum(axis=1)
    if hours is not None:
        bill = bill * hours
    share = np.divide(bill, total, out=np.ones_like(bill), where=total > 0)
    gaps = filled["industry"].value_counts().reindex(list(industries)).fillna(0).to_numpy()
    # The pay survey leaves out farms, which pay less than the same jobs elsewhere. Their total
    # is known, and is taken to include the usual share of benefits.
    assumed = (gaps == len(occupations)) & (share > 1)
    share[assumed] = bill[~assumed].sum() / total[~assumed].sum()
    if ((share <= 0) | (share > 1)).any():
        worst = industries[int(share.argmax())]
        raise LabourError(f"{worst}: wages are {share.max():.0%} of what employers pay")
    return Labour(emp, wage, share, filled, changes)


def state_pay(
    pay: pd.DataFrame, states: Sequence[str], occupations: Sequence[str], national: FloatArray
) -> FloatArray:
    """Pay by state and occupation, [S, O], at the same level as national pay including benefits.

    Where a state's figure isn't published: national pay times the state's usual level.
    """
    table = pay.pivot(index="state", columns="occupation", values="wage")
    table = table.reindex(index=list(states), columns=list(occupations))
    jobs = pay.pivot(index="state", columns="occupation", values="jobs")
    jobs = jobs.reindex(index=list(states), columns=list(occupations)).where(table.notna())
    average = (table * jobs).sum() / jobs.sum().where(jobs.sum() > 0)
    relative = table / average
    usual = (relative * jobs).sum(axis=1) / jobs.sum(axis=1).where(jobs.sum(axis=1) > 0)
    level = usual.fillna(1.0).to_numpy()[:, None]
    filled = relative.to_numpy(dtype=np.float64)
    result: FloatArray = np.where(np.isnan(filled), level, filled) * national
    return result


def state_jobs(
    adults: pd.DataFrame, homes: pd.DataFrame, states: Sequence[str], emp: FloatArray,
    industries: Sequence[str],
) -> FloatArray:  # fmt: skip
    """Jobs by state and industry, [S, I]: each industry's jobs, split as the survey's workers."""
    working = adults[adults["status"] == Status.EMPLOYED].merge(
        homes[["home", "state"]], on="home", validate="m:1"
    )
    industry = [
        bea_industry(str(code), int(employer))
        for code, employer in zip(working["industry"], working["employer"], strict=True)
    ]
    counts = working.assign(bea=industry).pivot_table(
        index="state", columns="bea", values="person_weight", aggfunc="sum"
    )
    table = counts.reindex(index=list(states), columns=list(industries)).fillna(0.0).to_numpy()
    everyone = table.sum(axis=1) / table.sum()
    total = table.sum(axis=0)
    shares = np.where(total > 0, table / np.where(total > 0, total, 1.0), everyone[:, None])
    result: FloatArray = shares * emp.sum(axis=1)
    return result


def bea_industry(code: str, employer: int) -> str:
    """The industry of one worker. Public employees of schools and hospitals count as government,
    as in the industry tables."""
    industry = industry_of(code) or ""
    if employer == PRIVATE or (industry in GOVERNMENT and industry != "GSLG"):
        return industry
    return "GFGN" if employer == FEDERAL else "GSLG"


def paid_hours(adults: pd.DataFrame, industries: Sequence[str]) -> FloatArray:
    """Paid hours per worker as a share of full-time hours, [I]. Nobody counts for more than 1.

    Industries without workers in the survey get everyone's share.
    """
    working = adults[(adults["status"] == Status.EMPLOYED) & (adults["hours"] > 0)]
    place = [
        bea_industry(str(code), int(employer))
        for code, employer in zip(working["industry"], working["employer"], strict=True)
    ]
    weight = working["person_weight"]
    paid = weight * (working["hours"] / FULL_TIME_HOURS).clip(upper=1.0)
    shares = paid.groupby(place).sum() / weight.groupby(place).sum()
    everyone = float(paid.sum() / weight.sum())
    return shares.reindex(list(industries)).fillna(everyone).to_numpy(dtype=np.float64)


def usual_hours(adults: pd.DataFrame, occupations: Sequence[str]) -> FloatArray:
    """Average hours a quarter by occupation, [O], from a survey with drawn occupations."""
    working = adults[(adults["status"] == Status.EMPLOYED) & (adults["hours"] > 0)]
    weight = working["person_weight"]
    everyone = float((weight * working["hours"]).sum() / weight.sum())
    by_job = (weight * working["hours"]).groupby(working["occupation"]).sum() / weight.groupby(
        working["occupation"]
    ).sum()
    return by_job.reindex(list(occupations)).fillna(everyone).to_numpy(dtype=np.float64)


def turnover(rates: pd.DataFrame, industries: Sequence[str], measure: str) -> FloatArray:
    """A turnover rate for each industry from the narrowest published group it belongs to, [I].

    Quits happen through the quarter, so three months add up; openings are a count at one time.
    """
    table = rates[rates["measure"] == measure].set_index("industry")["rate"]
    if CROSS_INDUSTRY not in table.index:
        raise LabourError(f"no national rate of {measure}")
    government = {"GFGD": "910000", "GFGN": "910000", "GFE": "910000"}
    government |= {"GSLG": "920000", "GSLE": "920000"}
    codes = [code for code in table.index if code != CROSS_INDUSTRY]
    found = []
    for industry in industries:
        code = government.get(industry) or covering(industry, codes)
        found.append(float(table.get(code or CROSS_INDUSTRY, table[CROSS_INDUSTRY])))
    result = np.array(found)
    return result * MONTHS_PER_QUARTER if measure == "quits" else result
