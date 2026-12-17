"""Map other systems of job codes onto the standard detailed occupations (SOC 2018)."""

import re

import numpy as np
import pandas as pd

from pipeline.crosswalks.checks import CrosswalkError


def onet_to_soc(table: pd.DataFrame, emp_by_onet: pd.Series) -> pd.DataFrame:
    """Add each row's occupation and its share of that occupation's jobs.

    Occupational database codes add two digits to a standard code. Several can share one
    occupation, and each then counts by its jobs, or equally if jobs aren't known.
    """
    codes = pd.Series(sorted(table["onet_occupation"].unique()), name="onet_occupation")
    occupation = codes.str.slice(0, 7)
    jobs = codes.map(emp_by_onet).astype(float)
    known = jobs.groupby(occupation).transform("sum") > 0
    weight = jobs.where(known, 1.0).fillna(0.0)
    share = weight / weight.groupby(occupation).transform("sum")
    added = pd.DataFrame({"onet_occupation": codes, "occupation": occupation, "share": share})
    return table.merge(added, on="onet_occupation", validate="m:1")


# Counsellors that the job tables count together under another detailed code.
_JOINED = {"211011": "21-1018", "211014": "21-1018"}


def candidates(code: str, occupations: list[str]) -> list[str]:
    """Detailed occupations a survey code can stand for. X and Y stand for any digit, and the
    survey sometimes joins several occupations under a code that ends in zero."""
    text = code.strip().replace("-", "").upper()
    if len(text) != 6:
        return []
    pattern = re.compile(text[:2] + "-" + re.sub(r"[XY]", r"\\d", text[2:]))
    exact = [one for one in occupations if pattern.fullmatch(one)]
    if exact:
        return exact
    wider = _JOINED.get(text, f"{text[:2]}-{text[2:5]}0")
    if wider in occupations:
        return [wider]
    stem = text.rstrip("0XY")
    if len(stem) < 3:
        return []
    return [one for one in occupations if one.replace("-", "").startswith(stem)]


def split_code(code: str, jobs: pd.Series) -> pd.Series:
    """Shares of a survey code by detailed occupation, in proportion to jobs. Sum to 1."""
    found = jobs.reindex(candidates(code, list(jobs.index)))
    total = float(found.sum())
    return found / total if total > 0 else pd.Series(1 / len(found), index=found.index)


def census_occ_to_soc(codes: pd.Series, pairs: pd.DataFrame, jobs: pd.Series) -> pd.DataFrame:
    """Shares by detailed occupation for each of the household surveys' own job codes.

    pairs: `census` and `standard` codes seen side by side. Returns census, occupation, share.
    """
    standard = pairs.set_index("census")["standard"]
    rows: list[tuple[str, str, float]] = []
    for code in sorted(codes.unique()):
        if candidates(str(standard.get(code, "")), list(jobs.index)):
            shares = split_code(str(standard[code]), jobs)
            rows += [(code, str(one), float(share)) for one, share in shares.items()]
    return pd.DataFrame(rows, columns=["census", "occupation", "share"])


def draw_occupations(codes: pd.Series, jobs: pd.Series, rng: np.random.Generator) -> pd.Series:
    """One detailed occupation for each person, drawn by jobs where a code covers several.

    Codes that match nothing stay empty.
    """
    drawn = pd.Series("", index=codes.index)
    for code, people in codes.groupby(codes):
        if not str(code).strip():
            continue
        shares = split_code(str(code), jobs) if candidates(str(code), list(jobs.index)) else None
        if shares is not None:
            drawn.loc[people.index] = rng.choice(shares.index, size=len(people), p=shares)
    return drawn


def check_sorted(occupations: list[str]) -> None:
    if occupations != sorted(set(occupations)):
        raise CrosswalkError("occupations must be in order, each once")
