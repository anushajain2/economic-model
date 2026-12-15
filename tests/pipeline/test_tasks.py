import numpy as np
import pandas as pd
import pytest

from pipeline import tasks as t
from pipeline.crosswalks.checks import CrosswalkError

OCC = ["11-1011", "11-1021", "15-1252"]
JOBS = pd.Series({"11-1011": 100.0, "11-1021": 300.0, "15-1252": 50.0})
TABLES = {
    "tasks": pd.DataFrame(
        {
            "task": ["1", "2", "3", "4", "5"],
            "onet_occupation": [
                "11-1011.00",
                "11-1011.00",
                "11-1011.03",
                "15-1252.00",
                "15-1252.00",
            ],
            "statement": ["Plan", "Meet", "Plan more", "Code", "Test"],
        }
    ),
    "task_ratings": pd.DataFrame(
        {
            "task": ["1", "2", "3", "4", "5"],
            "onet_occupation": [
                "11-1011.00",
                "11-1011.00",
                "11-1011.03",
                "15-1252.00",
                "15-1252.00",
            ],
            "importance": [4.0, 2.0, 3.0, 5.0, 5.0],
            "times_a_year": [250.0, 50.0, 10.0, 250.0, 250.0],
            "relevance": [1.0] * 5,
        }
    ),
    "task_activities": pd.DataFrame(
        {
            "task": ["1", "2", "3", "4", "4", "5"],
            "activity": ["4.A.1", "4.A.2", "4.A.1", "4.A.1", "4.A.3", "4.A.3"],
            "title": [
                "Plan work",
                "Hold meetings",
                "Plan work",
                "Plan work",
                "Write code",
                "Write code",
            ],
        }
    ),
}


def dense(matrix: t.SparseMatrix) -> np.ndarray:
    table = np.zeros(matrix.shape)
    table[matrix.rows, matrix.cols] = matrix.values
    return table


def test_task_time() -> None:
    """Importance x frequency is 1,000 and 100, and two job descriptions share 11-1011."""
    table = t.build_tasks(TABLES, OCC, JOBS)
    assert table.tasks == ("1.4.a.1", "2.4.a.2", "3.4.a.1", "4.4.a.1", "4.4.a.3", "5.4.a.3")
    assert table.activities == ("4.A.1", "4.A.2", "4.A.3")
    weights = dense(table.weights)
    np.testing.assert_allclose(weights.sum(axis=0), 1.0)
    np.testing.assert_allclose(weights[:, 0], [0.5 * 10 / 11, 0.5 / 11, 0.5, 0, 0, 0])
    np.testing.assert_allclose(weights[:, 2], [0, 0, 0, 0.25, 0.25, 0.5])
    assert table.activity.tolist() == [0, 1, 0, 0, 2, 2]


def test_undescribed_occupations_borrow_from_the_closest() -> None:
    table = t.build_tasks(TABLES, OCC, JOBS)
    weights = dense(table.weights)
    np.testing.assert_allclose(weights[:, 1], weights[:, 0])
    assert table.without_tasks == ("11-1021",)
    with pytest.raises(ValueError, match="like 99-0000"):
        t.build_tasks(TABLES, [*OCC, "99-0000"], JOBS)


def test_every_rated_task_needs_a_statement() -> None:
    broken = TABLES | {"tasks": TABLES["tasks"][1:]}
    with pytest.raises(ValueError, match="1 rated tasks"):
        t.build_tasks(broken, OCC, JOBS)


def test_hours_by_activity_cover_everyones_time() -> None:
    table = t.build_tasks(TABLES, OCC, JOBS)
    hours = t.activity_hours(table, JOBS.to_numpy(), np.array([520.0, 520.0, 400.0]))
    assert hours.sum() == pytest.approx(400 * 520 + 50 * 400)
    assert hours[2] == pytest.approx(50 * 400 * 3 / 4)


CODES = pd.DataFrame({"census": ["0010", "1021"], "standard": ["1110XX", "151252"]})


def test_moves_between_occupations() -> None:
    moves = pd.DataFrame(
        {"before": ["0010", "0010"], "after": ["0010", "1021"], "people": [6.0, 2.0]}
    )
    table = dense(t.transitions(moves, CODES, OCC, JOBS))
    np.testing.assert_allclose(table[:2], [[0.75, 0.0, 0.25], [0.0, 0.75, 0.25]])
    assert table[2].tolist() == [0.0, 0.0, 1.0]  # nobody was seen leaving
    unknown = pd.concat([moves, pd.DataFrame({"before": ["77"], "after": ["77"], "people": [1.0]})])
    with pytest.raises(CrosswalkError, match="job_moves"):
        t.transitions(unknown, CODES, OCC, JOBS)


def test_moves_split_over_the_occupations_a_code_covers() -> None:
    moves = pd.DataFrame({"before": ["1021"], "after": ["0010"], "people": [8.0]})
    table = dense(t.transitions(moves, CODES, OCC, JOBS))
    np.testing.assert_allclose(table[2], [0.25, 0.75, 0.0])


def test_retraining_opens_related_occupations() -> None:
    related = pd.DataFrame(
        {
            "before": ["11-1011.00", "11-1011.03", "11-1011.00", "11-1011.00"],
            "after": ["11-1021.00", "15-1252.00", "11-1011.03", "99-0000.00"],
        }
    )
    table = dense(t.retraining_neighbours(related, OCC))
    assert table.tolist() == [[0.0, 0.5, 0.5], [0.0] * 3, [0.0] * 3]


def test_the_fall_in_pay_never_shrinks_with_time() -> None:
    spells = pd.DataFrame({"quarters_out": [0, 1, 3], "change": [0.01, -0.05, -0.03]})
    assert t.pay_drop(spells).tolist() == [0.0, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05]
