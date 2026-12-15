"""Savings from grades, agreement between graders, and what is tested first."""

import math
from datetime import date

import numpy as np
import pytest
from ripple_engine.types import SparseMatrix

from pipeline.tasks import TaskTable
from trials.aggregate import (
    Results,
    collect,
    cost_per_hour_saved,
    level_system,
    measure,
    savings,
    time_saved,
)
from trials.grading.agreement import agreement, rank_correlation, to_review, weighted_kappa
from trials.models import Attempt, Grade, HumanBaseline, Rating, Usage, WorkSample
from trials.priority import choose_activities, choose_tasks

DAY = date(2026, 12, 1)


def sample(name: str, activity: str = "a1") -> WorkSample:
    return WorkSample(
        id=name, activity_id=activity, task_ids=("t1",), occupations=("11-1011",),
        work_order="Write a note.", input_files=("notes.txt",), grading_guide="Be clear.",
        drafted_by="model", status="approved", reviewer="Sam",
    )  # fmt: skip


def attempt(name: str, of: str, system: str = "x", cost: float = 1.0) -> Attempt:
    return Attempt(
        id=name, sample_id=of, system_id=system, system_version="x-1", run_on=DAY,
        wall_seconds=60, usage=Usage(), cost_usd=cost, output_files=(), transcript="",
        end_reason="done",
    )  # fmt: skip


def grade(
    target: str, rating: Rating, check: float = 0, fix: float = 0, who: str = "person:a"
) -> Grade:
    kind, name = who.split(":")
    return Grade(
        target_id=target, grader_id=name, grader_kind="human" if kind == "person" else "llm",
        rating=rating, check_minutes=check, fix_minutes=fix,
    )  # fmt: skip


def person(of: str, minutes: float, name: str = "p") -> HumanBaseline:
    return HumanBaseline(
        id=f"{of}.{name}", sample_id=of, worker_occupation="clerk", minutes=minutes,
        output_files=(),
    )  # fmt: skip


@pytest.mark.parametrize(
    ("success", "redo", "wasted", "expected"),
    [(0.8, 0.25, 0.1, 0.58), (0.0, 0.5, 0.1, -0.1), (1.0, 0.0, 0.3, 1.0)],
)
def test_time_saved(success: float, redo: float, wasted: float, expected: float) -> None:
    found = time_saved(np.array([success]), np.array([redo]), np.array([wasted]))
    assert found[0] == pytest.approx(expected)


def test_cost_counts_failures_and_is_infinite_when_nothing_is_saved() -> None:
    assert cost_per_hour_saved(2.0, 0.5, 4.0) == pytest.approx(1.0)
    assert cost_per_hour_saved(2.0, 0.0, 4.0) == math.inf
    assert cost_per_hour_saved(2.0, -0.1, 4.0) == math.inf


def test_savings_follow_from_grades_and_times() -> None:
    """Ten attempts at an hour's work: 8 are usable and take 15 minutes to check and fix, 2 are
    not and waste 6. That is p = 0.8, r = 0.25 and k = 0.1."""
    attempts = [attempt(f"t{i}", "s") for i in range(10)]
    grades = [grade(f"t{i}", "small_fixes", 5, 10) for i in range(8)]
    grades += [grade("t8", "failed", 6, 0), grade("t9", "major_rework", 6, 40)]
    people = [person("s", 50), person("s", 70, "q")]
    found = collect(("a1",), ("x",), [sample("s")], people, attempts, grades, {})
    assert savings(found, found.weight, 1, 1)[0, 0] == pytest.approx(0.58)
    measured = measure(found, np.array([10.0]), 1, seed=1, draws=200)
    low, central, high = measured.saving[0]
    assert central == pytest.approx(0.58)
    assert low < central < high
    assert measured.cost_per_hour[0] == pytest.approx(1 / 0.58)
    again = measure(found, np.array([10.0]), 1, seed=1, draws=200)
    np.testing.assert_array_equal(again.saving, measured.saving)


def test_people_outrank_the_ai_grader_which_counts_only_where_it_is_trusted() -> None:
    attempts = [attempt("t1", "s"), attempt("t2", "s")]
    grades = [
        grade("t1", "failed"), grade("t1", "as_is", who="person:b"),
        grade("t1", "as_is", who="ai:m"), grade("t2", "as_is", who="ai:m"),
    ]  # fmt: skip
    args = (("a1",), ("x",), [sample("s")], [person("s", 60)], attempts, grades)
    found = collect(*args, {"a1": True})
    assert savings(found, found.weight, 1, 1)[0, 0] == pytest.approx((0.5 + 1) / 2)
    for trusted in ({"a1": False}, {}):
        with pytest.raises(ValueError, match="1 attempts need a person's grade, such as t2"):
            collect(*args, trusted)
    with pytest.raises(ValueError, match="nobody has done sample s"):
        collect(("a1",), ("x",), [sample("s")], [], attempts, grades, {"a1": True})


def test_one_system_sets_the_level_for_everything() -> None:
    """The second system is better at the activity with most hours, but it skipped the third."""
    table = np.array([[0.9, 0.1], [0.2, 0.5], [0.9, np.nan]])
    assert level_system(table, np.array([1.0, 9.0, 1e6])) == 1
    assert level_system(table, np.array([9.0, 1.0, 1.0])) == 0
    with pytest.raises(ValueError, match="every system"):
        level_system(np.array([[np.nan, 0.5]]), np.array([1.0]))


def test_the_level_is_not_the_best_of_each_activity() -> None:
    n = 4
    results = Results(
        activity=np.array([0, 0, 1, 1]), system=np.array([0, 1, 0, 1]), sample=np.arange(n),
        weight=np.ones(n), usable=np.ones(n), redo=np.array([0.1, 0.5, 0.6, 0.4]),
        check=np.zeros(n), cost=np.ones(n), hours=np.ones(n),
    )  # fmt: skip
    found = measure(results, np.array([1.0, 1.0, 5.0]), 2, seed=1, draws=10)
    assert found.system == 0
    np.testing.assert_allclose(found.saving[:2, 1], [0.9, 0.4])
    np.testing.assert_allclose(found.spread[:2], [[0.5, 0.9], [0.4, 0.6]])
    assert np.isnan(found.saving[2]).all()


def test_range_is_wider_when_samples_differ() -> None:
    def spread(values: list[float]) -> float:
        n = len(values)
        zeros = np.zeros(n, dtype=np.int64)
        results = Results(
            zeros, zeros, np.arange(n), np.ones(n), np.ones(n), np.array(values), np.zeros(n),
            np.ones(n), np.ones(n),
        )  # fmt: skip
        low, _, high = measure(results, np.ones(1), 1, seed=3, draws=300).saving[0]
        return float(high - low)

    assert spread([0.3] * 6) == pytest.approx(0)
    assert spread([0.2, 0.4] * 3) < spread([0.0, 0.6] * 3)


def test_kappa_against_a_hand_calculation() -> None:
    """Ratings 0,0,1,3 and 0,1,1,3 differ by a quarter of a step. By chance they would differ by
    (shares 1/2, 1/4, 0, 1/4 against 1/4, 1/2, 0, 1/4) 1.3125 steps."""
    one, two = np.array([0, 0, 1, 3]), np.array([0, 1, 1, 3])
    chance = 1 / 2 * (1 / 2 + 3 / 4) + 1 / 4 * (1 / 4 + 2 / 4) + 1 / 4 * (3 / 4 + 2 * 1 / 2)
    assert weighted_kappa(one, two) == pytest.approx(1 - 0.25 / chance)
    assert weighted_kappa(one, one) == 1
    assert weighted_kappa(np.zeros(3, int), np.zeros(3, int)) == 1
    assert weighted_kappa(np.array([0, 3]), np.array([3, 0])) < 0


def test_rank_correlation_uses_order_only() -> None:
    assert rank_correlation(np.array([1.0, 2, 3]), np.array([1.0, 10, 11])) == pytest.approx(1)
    assert rank_correlation(np.array([1.0, 2, 3]), np.array([3.0, 2, 1])) == pytest.approx(-1)
    assert math.isnan(rank_correlation(np.ones(3), np.arange(3.0)))


def _grades(machine: list[Rating]) -> list[Grade]:
    people: list[Rating] = ["as_is", "failed", "small_fixes", "major_rework"] * 3
    found = []
    for i, one in enumerate(people):
        found.append(grade(f"t{i}", one, i, who="person:a"))
        found.append(grade(f"t{i}", one if i else "small_fixes", i, who="person:b"))
        found.append(grade(f"t{i}", machine[i % len(machine)], i, who="ai:m"))
    return found


def test_the_ai_grader_is_trusted_only_where_it_agrees_with_people() -> None:
    group = {f"t{i}": "writing" for i in range(12)}
    good = agreement(_grades(["as_is", "failed", "small_fixes", "major_rework"]), group)[0]
    assert (good.people_pairs, good.mixed_pairs, good.trusted) == (12, 12, True)
    assert good.mixed == 1 > good.people > 0.8
    assert good.minutes == pytest.approx(1)
    kind = agreement(_grades(["as_is"]), group)[0]
    assert not kind.trusted
    few = [one for one in _grades(["as_is", "failed"]) if one.target_id in ("t0", "t1")]
    assert not agreement(few, group)[0].trusted


def test_poorly_rated_people_are_looked_at() -> None:
    grades = [grade("p1", "major_rework"), grade("p2", "small_fixes"), grade("t1", "failed")]
    assert to_review(grades, frozenset({"p1", "p2"})) == ["p1"]


def test_activities_with_most_hours_come_first_and_physical_ones_never() -> None:
    hours = np.array([5.0, 100, 20, 25])
    plan = choose_activities(hours, np.array([False, True, False, False]), 2)
    assert plan.order.tolist() == [3, 2]
    assert plan.share_of_hours == pytest.approx(0.9)


def test_samples_come_from_different_jobs() -> None:
    """Job 0 has the three biggest tasks, and jobs 1 and 2 have one each."""
    weights = SparseMatrix(
        np.array([0, 1, 2, 3, 4, 5]), np.array([0, 0, 0, 1, 2, 2]),
        np.array([0.3, 0.4, 0.2, 0.5, 0.1, 0.9]), (6, 3),
    )  # fmt: skip
    tasks = TaskTable(
        tuple("abcdef"), tuple("abcdef"), ("a1", "a2"), ("One", "Two"), weights,
        np.array([0, 0, 0, 0, 0, 1]), (),
    )  # fmt: skip
    hours = np.array([100.0, 10, 10])
    assert choose_tasks(tasks, 0, hours, 3).tolist() == [1, 3, 4]
    assert choose_tasks(tasks, 0, hours, 4).tolist() == [1, 3, 4, 0]
    assert sorted(choose_tasks(tasks, 0, hours, 9).tolist()) == [0, 1, 2, 3, 4]
