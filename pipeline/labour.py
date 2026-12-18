"""Build jobs, pay, hours and turnover by industry, occupation and state for the base year."""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd
from ripple_engine.conventions import MONTHS_PER_QUARTER, FloatArray, Status

from pipeline.balance import large_changes
from pipeline.crosswalks.checks import matched
from pipeline.crosswalks.industries import (
    GOVERNMENT,
    POOLED,
    covering,
    industry_of,
    naics_to_bea,
    survey_group,
)
from pipeline.surveys import FEDERAL, PRIVATE

CROSS_INDUSTRY = "000000"


class LabourError(ValueError):
    """Job and pay tables don't fit together."""


@dataclass(frozen=True, eq=False)
class Labour:
    """Jobs are people; pay is everything the employer spends, in dollars a quarter per job."""

    emp: FloatArray  # [I, O]
    wage: FloatArray  # [I, O]
    cash_share: FloatArray  # [I]
    filled: pd.DataFrame  # cells whose pay wasn't published
    changes: pd.DataFrame  # occupations paid over 10% more or less than with even benefits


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


def build_labour(
    emp: FloatArray,
    pay: pd.DataFrame,
    compensation: FloatArray,
    industries: Sequence[str],
    occupations: Sequence[str],
    cash_share: FloatArray,
) -> Labour:
    """Jobs and pay that agree with industry compensation.

    Each industry's published pay is multiplied by one number, so that it adds up to everything
    the industry spends on its workers. Benefits, employer taxes and part-time work are measured
    by industry and not by occupation, so pay within an industry keeps its published pattern.

    cash_share: wages and salaries as a share of compensation, [I]. The pay survey can't give it,
    because it leaves out bonuses and counts part-time workers as if they worked full time.
    """
    cash, filled = published_pay(pay, industries, occupations)
    jobs, published = emp.sum(axis=1), (emp * cash).sum(axis=1)
    total = np.where(jobs > 0, compensation, 0.0)
    if (unpaid := float(compensation.sum() - total.sum())) > 0:
        raise LabourError(f"{unpaid:,.0f} of pay is in industries without jobs")
    level = np.divide(total, published, out=np.zeros_like(total), where=published > 0)
    wage = cash * level[:, None]
    # How far each occupation's total is from one that assumes the same benefits for everyone.
    even, ours = (emp * cash).sum(axis=0) * total.sum() / published.sum(), (emp * wage).sum(axis=0)
    changes = large_changes(even[None], ours[None], ["all"], list(occupations), "pay")
    workers = emp.sum(axis=0)
    usual = np.divide(ours, workers, out=np.zeros_like(ours), where=workers > 0)
    return Labour(emp, np.where(emp > 0, wage, usual), cash_share, filled, changes)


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


def usual_hours(adults: pd.DataFrame, occupations: Sequence[str]) -> FloatArray:
    """Average hours a quarter by occupation, [O], from a survey with drawn occupations."""
    working = adults[(adults["status"] == Status.EMPLOYED) & (adults["hours"] > 0)]
    weight = working["person_weight"]
    everyone = float((weight * working["hours"]).sum() / weight.sum())
    by_job = (weight * working["hours"]).groupby(working["occupation"]).sum() / weight.groupby(
        working["occupation"]
    ).sum()
    return by_job.reindex(list(occupations)).fillna(everyone).to_numpy(dtype=np.float64)


def leaving_work(survey: pd.DataFrame, industries: Sequence[str], year: int) -> FloatArray:
    """Chance that a worker leaves work and looks for another job within a quarter, [I].

    From the monthly survey's group for each private industry, and from all public employees for
    government; all workers where a group has none. Quits straight into another job aren't
    included, since nobody becomes a job-seeker. A quarter is three monthly chances.
    """
    monthly = _by_survey_group(survey, industries, year, ("to_search", "workers"))
    result: FloatArray = 1 - (1 - monthly) ** MONTHS_PER_QUARTER
    return result


def job_loss_share(survey: pd.DataFrame, industries: Sequence[str], year: int) -> FloatArray:
    """Share of the workers in `leaving_work` who lost their job rather than left it, [I].

    Only they can claim unemployment benefit. Grouped as in `leaving_work`.
    """
    return _by_survey_group(survey, industries, year, ("lost_job", "to_search"))


def job_losers_looking(survey: pd.DataFrame, industries: Sequence[str], year: int) -> FloatArray:
    """Share of job-seekers whose last job was in each industry who lost it, [I].

    Grouped as in `leaving_work`. Job-seekers who never had a job are left out.
    """
    experienced = survey[survey["industry"] > 0]
    return _by_survey_group(experienced, industries, year, ("lost_job", "looking"))


def _by_survey_group(
    survey: pd.DataFrame, industries: Sequence[str], year: int, columns: tuple[str, str]
) -> FloatArray:
    """part / whole for each industry: from the monthly survey's group for private industries,
    from all public employees for government, and from everyone where a group has nobody."""
    part, whole = columns
    rows = survey[survey["year"] == year]
    if rows.empty or float(rows[whole].sum()) <= 0:
        raise LabourError(f"the monthly survey counts no {whole.replace('_', ' ')} in {year}")
    totals = rows[[part, whole]].sum()
    everyone = float(totals[part] / totals[whole])
    private = rows[~rows["public"]].groupby("industry")[[part, whole]].sum()
    public = rows[rows["public"]][[part, whole]].sum()
    found = []
    for industry in industries:
        group = survey_group(industry)
        counted = public if group is None else private.reindex([group]).fillna(0).iloc[0]
        size = float(counted[whole])
        found.append(float(counted[part]) / size if size > 0 else everyone)
    return np.array(found)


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
