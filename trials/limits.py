"""Where software can't simply take over: hands, people, licences and costly mistakes."""

from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from ripple_engine.conventions import FloatArray
from ripple_engine.types import BoolArray, NonEmpty, Record, SparseMatrix

from pipeline.crosswalks.occupations import census_occ_to_soc, onet_to_soc
from pipeline.tasks import TaskTable

RULES = Path(__file__).parent / "limits.yaml"
_LOWEST, _HIGHEST = 1.0, 5.0  # ends of the rating scale for working conditions


class LimitRules(Record):
    physical: tuple[NonEmpty, ...]
    with_people: tuple[NonEmpty, ...]
    face_to_face: tuple[NonEmpty, ...]
    mistakes: tuple[NonEmpty, ...]


def read_rules(path: Path = RULES) -> LimitRules:
    return LimitRules.model_validate(yaml.safe_load(path.read_text()))


def under(activities: Sequence[str], starts: Sequence[str]) -> BoolArray:
    """Whether each activity belongs to one of the groups, [D]. "4.A.1" doesn't include "4.A.10"."""
    return np.array([any(f"{a}.".startswith(f"{s}.") for s in starts) for a in activities])


def ratings(context: pd.DataFrame, names: Sequence[str], occupations: Sequence[str]) -> FloatArray:
    """Working conditions by occupation, from 0 (doesn't apply) to 1 (applies in full), [O, names].

    Occupations nobody rated get the average of those that share the longest start of their code.
    """
    if absent := set(names) - set(context["element"]):
        raise ValueError(f"nobody rated {sorted(absent)}")
    rated = onet_to_soc(context, pd.Series(dtype=float))
    table = rated.pivot_table(index="occupation", columns="element", values="value")[list(names)]
    table = (table - _LOWEST) / (_HIGHEST - _LOWEST)
    rows = []
    for code in occupations:
        for length in (7, 6, 5, 4, 2, 0):
            alike = table[table.index.str[:length] == code[:length]]
            if len(alike):
                rows.append(alike.mean().to_numpy(dtype=np.float64))
                break
    found: FloatArray = np.nan_to_num(np.array(rows))
    return found


def licensed_share(
    licences: pd.DataFrame, codes: pd.DataFrame, occupations: Sequence[str], jobs: pd.Series
) -> FloatArray:
    """Share of each occupation's workers whose job requires a government licence, [O].

    codes: the survey's own job codes and the standard ones. jobs: by occupation, to split codes
    that cover several. Occupations the survey doesn't show get the share of those that share
    the longest start of their code.
    """
    parts = census_occ_to_soc(licences["census"], codes, jobs).merge(licences, on="census")
    parts["workers"] *= parts["share"]
    parts["licensed"] *= parts["share"]
    table = parts.groupby("occupation")[["workers", "licensed"]].sum()
    table = table[table["workers"] > 0]
    found = []
    for code in occupations:
        alike = table
        for length in (7, 6, 5, 4, 2):
            near = table[table.index.str[:length] == code[:length]]
            if len(near):
                alike = near
                break
        found.append(float(alike["licensed"].sum() / alike["workers"].sum()))
    return np.array(found)


def limit_discount(
    tasks: TaskTable,
    context: pd.DataFrame,
    occupations: Sequence[str],
    licensed: FloatArray,
    rules: LimitRules,
    params: Mapping[str, float],
) -> SparseMatrix:
    """Share of the measured saving that each task loses in each job, b, [T, O].

    1 - b = (1 - face to face) x (1 - licence) x (1 - mistakes), where each term is a parameter
    times how strongly it applies. Physical activities aren't here: their saving is zero.
    """
    people = ratings(context, rules.face_to_face, occupations).mean(axis=1)
    risk = ratings(context, rules.mistakes, occupations).max(axis=1)
    work = tasks.weights
    with_people = under(tasks.activities, rules.with_people)[tasks.activity][work.rows]
    kept = np.where(with_people, 1 - params["limits.face_to_face"] * people[work.cols], 1.0)
    kept = kept * (1 - params["limits.licence"] * licensed[work.cols])
    kept = kept * (1 - params["limits.mistakes"] * risk[work.cols])
    return SparseMatrix(work.rows, work.cols, 1 - kept, work.shape)
