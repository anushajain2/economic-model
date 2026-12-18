"""Which occupations people move between when they change jobs, which need a licence, how many
workers leave work to look for another job, and how many job-seekers lost their last job."""

from pathlib import Path

import pandas as pd

from pipeline.parse.reading import Columns, open_members, read_csv

_COLUMNS: Columns = {
    "home": "HRHHID",
    "home_2": "HRHHID2",
    "line": "PULINENO",
    "year": "HRYEAR4",
    "month": "HRMONTH",
    "age": "PRTAGE",
    "sex": "PESEX",
    "work": "PEMLR",
    "occupation": ("PTIO1OCD", "PEIO1OCD"),
    "same_employer": "PUIODP1",
    "weight": "PWSSWGT",
    "industry": "PRMJIND1",
    "employer": "PEIO1COW",
    "reason": "PRUNTYPE",  # why a job-seeker is looking
    "spell": "PRUNEDUR",  # weeks they have been looking
    "licence": "PECERT1",
    "by_government": "PECERT2",
    "for_job": "PECERT3",
}
AT_WORK, LOOKING = (1, 2), (3, 4)
NEW_EMPLOYER = 2
GOVERNMENT_EMPLOYERS = (1, 2, 3)  # federal, state and local
JOB_LOSERS = (1, 2, 3)  # laid off, lost the job otherwise, or a temporary job ended
YES = 1
MONTHS = 12
WEIGHT_UNITS = 10_000  # the files write weights without their four decimals


def parse(folder: Path) -> dict[str, pd.DataFrame]:
    parts = []
    for name, file in open_members(folder, "*pub.csv").items():
        table = read_csv(file, _COLUMNS, name, text=("home", "home_2"))
        table["weight"] = table["weight"] / WEIGHT_UNITS
        parts.append(table[table["weight"] > 0])
    everyone = pd.concat(parts, ignore_index=True)
    people = everyone[everyone["occupation"] > 0]
    return {
        "occupation_moves": moves_between(people),
        "licences": licences(people),
        "leaving_work": leaving_work(everyone),
        "job_losers": job_losers(everyone),
        "job_loss_spells": job_loss_spells(everyone),
    }


def _next_month(people: pd.DataFrame) -> pd.DataFrame:
    """Each person seen in two months in a row, with the second month's answers as `*_next`.

    Sex and age must agree, because a home's line number can pass to someone else.
    """
    person = ["home", "home_2", "line"]
    people = people.assign(when=people["year"] * MONTHS + people["month"])
    later = people.assign(when=people["when"] - 1)
    pairs = people.merge(later, on=[*person, "when"], suffixes=("", "_next"))
    aged = pairs["age_next"] - pairs["age"]
    return pairs[(pairs["sex"] == pairs["sex_next"]) & aged.between(0, 1)]


def leaving_work(people: pd.DataFrame) -> pd.DataFrame:
    """Weighted workers, and those of them looking for work a month later, [year, industry group,
    public], and those who lost the job rather than left it. Industry groups are the survey's
    major groups (its column PRMJIND1); public means a government employer. Moves straight to
    another job, and out of the workforce, aren't counted.
    """
    pairs = _next_month(people)
    working = pairs[pairs["work"].isin(AT_WORK)]
    weight = working["weight"].astype(float)
    found = pd.DataFrame(
        {
            "year": working["year"].astype(int),
            "industry": working["industry"].astype(int),
            "public": working["employer"].isin(GOVERNMENT_EMPLOYERS),
            "workers": weight,
            "to_search": weight.where(working["work_next"].isin(LOOKING), 0.0),
            "lost_job": weight.where(
                working["work_next"].isin(LOOKING) & working["reason_next"].isin(JOB_LOSERS), 0.0
            ),
        }
    )
    return found.groupby(["year", "industry", "public"], as_index=False).sum()


def job_losers(people: pd.DataFrame) -> pd.DataFrame:
    """Weighted job-seekers, and those of them who lost their last job, [year, industry group of
    that job, public]. Job-seekers who never had a job have industry group -1."""
    looking = people[people["work"].isin(LOOKING)]
    weight = looking["weight"].astype(float)
    found = pd.DataFrame(
        {
            "year": looking["year"].astype(int),
            "industry": looking["industry"].astype(int),
            "public": looking["employer"].isin(GOVERNMENT_EMPLOYERS),
            "looking": weight,
            "lost_job": weight.where(looking["reason"].isin(JOB_LOSERS), 0.0),
        }
    )
    return found.groupby(["year", "industry", "public"], as_index=False).sum()


def job_loss_spells(people: pd.DataFrame) -> pd.DataFrame:
    """Weighted job-seekers who lost their last job, by year and weeks they have been looking."""
    lost = people[people["work"].isin(LOOKING) & people["reason"].isin(JOB_LOSERS)]
    lost = lost[lost["spell"] > 0]
    found = pd.DataFrame(
        {
            "year": lost["year"].astype(int),
            "weeks": lost["spell"].astype(int),
            "people": lost["weight"].astype(float),
        }
    )
    return found.groupby(["year", "weeks"], as_index=False).sum()


def licences(people: pd.DataFrame) -> pd.DataFrame:
    """Workers by occupation code, and those whose job requires a licence from a government.

    Counts add up every month read, so only their ratio means something.
    """
    working = people[people["work"].isin(AT_WORK)]
    needed = (working[["licence", "by_government", "for_job"]] == YES).all(axis=1)
    found = pd.DataFrame(
        {
            "census": working["occupation"].astype(int).astype(str).str.zfill(4),
            "workers": working["weight"].astype(float),
            "licensed": working["weight"].where(needed, 0.0).astype(float),
        }
    )
    return found.groupby("census", as_index=False).sum()


def moves_between(people: pd.DataFrame) -> pd.DataFrame:
    """Weighted moves by old and new occupation code, staying in one's occupation included.

    A move is someone who was looking for work one month and had a job the next, or who had a
    new employer. Only people seen in two months in a row count.
    """
    pairs = _next_month(people)
    found_work = pairs["work"].isin(LOOKING) & pairs["work_next"].isin(AT_WORK)
    changed = (
        pairs["work"].isin(AT_WORK)
        & pairs["work_next"].isin(AT_WORK)
        & (pairs["same_employer_next"] == NEW_EMPLOYER)
    )
    moves = pairs[found_work | changed]
    found = pd.DataFrame(
        {
            "before": moves["occupation"].astype(int).astype(str).str.zfill(4),
            "after": moves["occupation_next"].astype(int).astype(str).str.zfill(4),
            "people": moves["weight"].astype(float),
        }
    )
    return found.groupby(["before", "after"], as_index=False).sum()
