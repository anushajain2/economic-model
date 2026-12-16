"""How each occupation's time splits across tasks, which activities tasks belong to, where
software can't take over, and which other jobs people move to or can retrain for."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from ripple_engine.adoption import task_time_weights
from ripple_engine.conventions import SPELL_QUARTERS, FloatArray
from ripple_engine.types import IntArray, SparseMatrix

from pipeline.crosswalks.checks import matched
from pipeline.crosswalks.occupations import census_occ_to_soc, onet_to_soc


@dataclass(frozen=True, eq=False)
class TaskTable:
    """Tasks in a fixed order. weights: share of each occupation's time, [T, O]."""

    tasks: tuple[str, ...]
    statements: tuple[str, ...]
    activities: tuple[str, ...]
    titles: tuple[str, ...]
    weights: SparseMatrix
    activity: IntArray  # [T]
    without_tasks: tuple[str, ...]  # occupations the database doesn't describe


def build_tasks(
    tables: dict[str, pd.DataFrame], occupations: Sequence[str], jobs: pd.Series
) -> TaskTable:
    """Time weights: importance times how often, as a share of the occupation's total.

    A task that belongs to several activities is split equally between them, as one task each.
    Occupations the database doesn't describe borrow the tasks of the closest described ones,
    those that share the longest start of their code.
    """
    rated = tables["task_ratings"].merge(
        tables["tasks"][["task", "statement"]], on="task", validate="1:1"
    )
    missing = set(tables["task_ratings"]["task"]) - set(tables["tasks"]["task"])
    if missing:
        raise ValueError(f"{len(missing)} rated tasks have no statement")
    linked = rated.merge(tables["task_activities"], on="task", validate="1:m")
    linked = onet_to_soc(linked, pd.Series(dtype=float))
    ways = linked.groupby("task")["activity"].transform("size")
    codes = sorted(linked["onet_occupation"].unique())
    place = linked["onet_occupation"].map({code: i for i, code in enumerate(codes)}).to_numpy()
    time = task_time_weights(
        linked["importance"].to_numpy(),
        (linked["times_a_year"] / ways).to_numpy(),
        place,
        len(codes),
    )
    linked = linked.assign(time=time * linked["share"]).sort_values(["task", "activity"])
    linked = linked.reset_index(drop=True)

    described = {str(code): rows.index.to_numpy() for code, rows in linked.groupby("occupation")}
    rows, cols, values, borrowed = [], [], [], []
    for column, occupation in enumerate(occupations):
        sources = [occupation] if occupation in described else _closest(occupation, described)
        if occupation not in described:
            borrowed.append(occupation)
        weight = np.array([float(jobs.get(code, 0.0)) for code in sources])
        weight = weight if weight.sum() > 0 else np.ones(len(sources))
        for code, part in zip(sources, weight / weight.sum(), strict=True):
            index = described[code]
            share = linked["time"].to_numpy()[index]
            rows.append(index)
            cols.append(np.full(index.size, column))
            values.append(part * share / share.sum())
    activities = linked.drop_duplicates("activity").sort_values("activity")
    number = {code: i for i, code in enumerate(activities["activity"])}
    return TaskTable(
        tasks=tuple(linked["task"] + "." + linked["activity"].str.lower()),
        statements=tuple(linked["statement"]),
        activities=tuple(activities["activity"]),
        titles=tuple(activities["title"]),
        weights=SparseMatrix(
            np.concatenate(rows),
            np.concatenate(cols),
            np.concatenate(values),
            (len(linked), len(occupations)),
        ),
        activity=linked["activity"].map(number).to_numpy(dtype=np.int64),
        without_tasks=tuple(borrowed),
    )


def job_titles(table: pd.DataFrame, occupations: Sequence[str]) -> dict[str, list[str]]:
    """Everyday titles of each occupation, in order. Occupations without any are left out."""
    codes = table["onet_occupation"].str.slice(0, 7)
    known = table[codes.isin(list(occupations))]
    return {
        str(code): sorted(set(titles.astype(str)))
        for code, titles in known["title"].groupby(codes[known.index])
    }


def _closest(code: str, described: dict[str, IntArray]) -> list[str]:
    for length in (6, 5, 4, 2):
        if found := [other for other in sorted(described) if other[:length] == code[:length]]:
            return found
    raise ValueError(f"nothing is known about occupations like {code}")


def activity_hours(table: TaskTable, jobs: FloatArray, hours: FloatArray) -> FloatArray:
    """Hours a quarter spent on each activity in the whole economy, [D]."""
    work = table.weights
    by_task = work.values * (jobs * hours)[work.cols]
    return np.bincount(
        table.activity[work.rows], weights=by_task, minlength=len(table.activities)
    ).astype(np.float64)


# --- moving between occupations ---


def transitions(
    moves: pd.DataFrame, codes: pd.DataFrame, occupations: Sequence[str], jobs: pd.Series
) -> SparseMatrix:
    """Where people who change jobs go, [from, to]. Rows sum to 1.

    Both ends of a move are split over the detailed occupations their survey code covers. People
    who keep the same survey code are taken to stay in their own occupation. An occupation
    nobody was seen leaving keeps its people.
    """
    shares = census_occ_to_soc(pd.concat([moves["before"], moves["after"]]), codes, jobs)
    matched(
        moves.assign(code=moves["before"].where(moves["before"].isin(shares["census"]), "")),
        "code",
        "people",
        "job_moves",
    )
    number = {code: i for i, code in enumerate(occupations)}
    table = np.zeros((len(occupations), len(occupations)))
    parts = {code: rows for code, rows in shares.groupby("census")}
    for before, after, people in moves.itertuples(index=False):
        if before not in parts or after not in parts:
            continue
        start = [number[one] for one in parts[before]["occupation"]]
        weight = people * parts[before]["share"].to_numpy()
        if before == after:
            table[start, start] += weight
        else:
            end = [number[one] for one in parts[after]["occupation"]]
            table[np.ix_(start, end)] += np.outer(weight, parts[after]["share"])
    total = table.sum(axis=1)
    alone = np.flatnonzero(total == 0)
    table[alone, alone] = 1.0
    return sparse(table / table.sum(axis=1, keepdims=True))


def retraining_neighbours(related: pd.DataFrame, occupations: Sequence[str]) -> SparseMatrix:
    """Occupations that retraining opens up, [from, to], each equally likely. Rows sum to 1."""
    number = {code: i for i, code in enumerate(occupations)}
    table = np.zeros((len(occupations), len(occupations)))
    for before, after in related.itertuples(index=False):
        start, end = number.get(str(before)[:7]), number.get(str(after)[:7])
        if start is not None and end is not None and start != end:
            table[start, end] = 1.0
    total = table.sum(axis=1, keepdims=True)
    return sparse(np.divide(table, total, out=np.zeros_like(table), where=total > 0))


def sparse(table: FloatArray) -> SparseMatrix:
    rows, cols = np.nonzero(table)
    return SparseMatrix(rows, cols, table[rows, cols], (table.shape[0], table.shape[1]))


def pay_drop(spells: pd.DataFrame) -> FloatArray:
    """Fall in pay on finding a job, by quarters out of work from 0, as a fraction.

    It never shrinks as time passes, because people out longer include those with worse offers
    earlier. Lengths nobody was followed for keep the last measured fall.
    """
    measured = spells.set_index("quarters_out")["change"]
    found, last = [], 0.0
    for quarter in range(SPELL_QUARTERS + 1):
        last = max(last, -float(measured.get(quarter, -last)))
        found.append(min(last, 1.0))
    return np.array(found)
