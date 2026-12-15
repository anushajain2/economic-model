"""Which work activities to test first."""

from dataclasses import dataclass

import numpy as np
from ripple_engine.conventions import FloatArray
from ripple_engine.types import BoolArray, IntArray

from pipeline.tasks import TaskTable


@dataclass(frozen=True, eq=False)
class Plan:
    order: IntArray  # activities to test, most hours first
    share_of_hours: float  # of all hours that aren't physical, covered by these


def choose_activities(hours: FloatArray, physical: BoolArray, budget: int) -> Plan:
    """The `budget` activities with the most hours in the whole economy, physical ones aside.

    hours: a quarter, [D].
    """
    order = np.argsort(-hours, kind="stable")
    order = order[~physical[order]][:budget]
    total = float(hours[~physical].sum())
    return Plan(order, float(hours[order].sum()) / total if total > 0 else 0.0)


def choose_tasks(tasks: TaskTable, activity: int, hours: FloatArray, count: int) -> IntArray:
    """Real tasks to build samples from: one from each of the occupations that spend most time on
    the activity, then their next ones if there are too few occupations. hours: by job, [O]."""
    work = tasks.weights
    here = tasks.activity[work.rows] == activity
    rows, cols = work.rows[here], work.cols[here]
    time = work.values[here] * hours[cols]
    chosen: list[int] = []
    left = np.argsort(-time, kind="stable")
    while left.size and len(chosen) < count:
        seen: set[int] = set()
        later = []
        for entry in left:
            if int(rows[entry]) in chosen:
                continue
            if cols[entry] in seen or len(chosen) >= count:
                later.append(entry)
                continue
            seen.add(int(cols[entry]))
            chosen.append(int(rows[entry]))
        left = np.array(later, dtype=np.int64)
    return np.array(chosen, dtype=np.int64)
