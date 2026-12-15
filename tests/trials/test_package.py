"""Limits, reasoned estimates and the numbers the model reads."""

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from ripple_engine.conventions import ActivityStatus
from ripple_engine.types import SparseMatrix

from pipeline.build import BaseYearData
from pipeline.laws import Licensing, read_laws
from pipeline.parse.onet_db import CONTEXT
from pipeline.tasks import TaskTable
from tests.fixtures import country
from tests.fixtures.fake_ai import FakeAI, gives
from tests.pipeline.test_build import build
from tests.pipeline.test_laws import toy_files, write
from trials.aggregate import Measured
from trials.limits import (
    LimitRules,
    licensed_share,
    limit_discount,
    ratings,
    read_rules,
    under,
)
from trials.package import (
    Anchor,
    ReleaseError,
    ai_cost_share,
    check_anchors,
    exposure_arrays,
    hourly_pay,
    join,
    read_anchors,
)
from trials.reasoned import facts_for, reason_saving, siblings, widen

NAN = math.nan
JOBS = ("11-1011", "25-2021", "47-2061")
PARAMS = {"limits.face_to_face": 0.8, "limits.licence": 0.3, "limits.mistakes": 0.2}
RULES = LimitRules(
    physical=("4.A.3.a",), with_people=("4.A.4.a.8",), face_to_face=("Meeting", "Public"),
    mistakes=("Error", "Safety"),
)  # fmt: skip


def test_groups_match_whole_parts_of_a_code() -> None:
    codes = ("4.A.3.a.1.I01.D01", "4.A.3.b.4.I01.D01", "4.A.3.ab.1", "4.A.3.a")
    assert under(codes, ["4.A.3.a"]).tolist() == [True, False, False, True]


def test_committed_rules_name_conditions_we_parse() -> None:
    rules = read_rules()
    assert set(rules.face_to_face) | set(rules.mistakes) <= set(CONTEXT)
    assert under(("4.A.4.a.5.I01.D02", "4.A.2.a.4.I05.D03"), rules.physical).tolist() == [
        True,
        False,
    ]


def test_jobs_without_ratings_borrow_from_their_closest_relatives() -> None:
    """1 doesn't apply and 5 applies in full. Two versions of a job are averaged."""
    rows = [
        ("11-1011.00", "Meeting", 5.0), ("11-1011.03", "Meeting", 3.0),
        ("47-2061.00", "Meeting", 1.0), ("11-1011.00", "Error", 2.0),
        ("47-2061.00", "Error", 4.0),
    ]  # fmt: skip
    given = pd.DataFrame(rows, columns=["onet_occupation", "element", "value"])
    found = ratings(given, ("Meeting", "Error"), ("11-1011", "11-1021", "47-2061", "99-9999"))
    expected = [[0.75, 0.25], [0.75, 0.25], [0, 0.75], [0.375, 0.5]]
    np.testing.assert_allclose(found, expected)
    with pytest.raises(ValueError, match="nobody rated"):
        ratings(given, ["Sunshine"], JOBS)


def test_licences_count_where_people_live(tmp_path: Path) -> None:
    laws = [one for one in read_laws(write(tmp_path, toy_files())) if isinstance(one, Licensing)]
    changed = [
        one.model_copy(update={"occupations": ("25-2021",) if one.state == "06" else ()})
        for one in laws
    ]
    found = licensed_share(changed, country.STATES, JOBS, np.array([300.0, 100.0]))
    np.testing.assert_allclose(found, [0, 0.75, 0])
    with pytest.raises(ValueError, match="no licensing law for 39"):
        licensed_share(changed[:1] if changed[0].state == "06" else changed[1:],
                       country.STATES, JOBS, np.ones(2))  # fmt: skip


def small_tasks() -> TaskTable:
    """Job 0 spends half its time with the public and half writing. Job 1 only writes."""
    weights = SparseMatrix(
        np.array([0, 1, 1]), np.array([0, 0, 1]), np.array([0.5, 0.5, 1.0]), (2, 2)
    )
    codes = ("4.A.4.a.8.I01.D01", "4.A.2.b.2.I01.D01")
    return TaskTable(("t0", "t1"), ("Greet", "Write"), codes, ("Greeting", "Writing"), weights,
                     np.array([0, 1]), ())  # fmt: skip


def test_limits_take_turns(monkeypatch: pytest.MonkeyPatch) -> None:
    """Job 0 always meets people, half its workers are licensed, and mistakes are serious."""
    scores = {"Meeting": [1.0, 0], "Public": [0.5, 0], "Error": [0.25, 0], "Safety": [1.0, 0]}
    monkeypatch.setattr(
        "trials.limits.ratings", lambda _c, names, _o: np.array([scores[n] for n in names]).T
    )
    found = limit_discount(
        small_tasks(), pd.DataFrame(), JOBS[:2], np.array([0.5, 0]), RULES, PARAMS
    )
    kept = (1 - 0.3 * 0.5) * (1 - 0.2 * 1.0)
    np.testing.assert_allclose(found.values, [1 - (1 - 0.8 * 0.75) * kept, 1 - kept, 0], atol=1e-12)


# --- reasoned estimates ---


CODES = ("4.A.2.a.1.I01.D01", "4.A.2.a.1.I01.D02", "4.A.2.a.1.I02.D01", "4.A.2.b.1.I01.D01")


def test_siblings_come_from_the_nearest_branch() -> None:
    assert siblings(0, CODES, np.array([1, 2, 3])).tolist() == [1]
    assert siblings(0, CODES, np.array([2, 3])).tolist() == [2]
    assert siblings(0, CODES, np.array([3])).tolist() == [3]
    with pytest.raises(ValueError, match="no tested activity"):
        siblings(0, CODES, np.array([], dtype=np.int64))


def test_range_is_as_wide_as_the_widest_sibling() -> None:
    np.testing.assert_allclose(widen(np.array([0.4, 0.5, 0.6]), 0.4), [0.3, 0.5, 0.7])
    np.testing.assert_allclose(widen(np.array([0.2, 0.5, 0.8]), 0.4), [0.2, 0.5, 0.8])
    np.testing.assert_allclose(widen(np.array([0.9, 0.95, 1.0]), 0.3), [0.7, 0.95, 1.0])


SAVING = np.array([[NAN] * 3, [0.2, 0.41, 0.6], [0.1, 0.3, 0.35], [NAN] * 3])
GOOD = {"reasoning": "Like work where AI saves 0.41.", "low": 0.3, "central": 0.35, "high": 0.4}


def test_reasoned_estimates_rest_on_tested_activities() -> None:
    near = np.array([1, 2])
    facts = facts_for(0, ("Plan", "Write", "Edit", "Sell"), ("Plan a day.",), near, SAVING)
    thinker = FakeAI(gives(GOOD))
    found, _ = reason_saving(thinker, facts, near, SAVING)
    assert found is not None
    np.testing.assert_allclose(found, [0.15, 0.35, 0.55])
    request = str(thinker.sent[0])
    assert "Write: 0.41 (range 0.2 to 0.6)" in request
    assert "Plan a day." in request


@pytest.mark.parametrize(
    "change",
    [
        {"reasoning": "Studies show it saves 0.41."},
        {"reasoning": "It saves 0.77 in most offices."},
        {"low": 0.5},
        {"high": 1.4},
    ],
)
def test_estimates_that_break_the_rules_are_refused(change: dict[str, object]) -> None:
    near = np.array([1, 2])
    facts = facts_for(0, ("Plan", "Write", "Edit", "Sell"), (), near, SAVING)
    found, answer = reason_saving(FakeAI(gives(GOOD | change)), facts, near, SAVING)
    assert found is None
    assert answer.problem


# --- packaging ---


def measured() -> Measured:
    saving = np.array([[0.4, 0.5, 0.6], [NAN] * 3, [NAN] * 3, [-0.2, -0.1, 0.0]])
    return Measured(0, saving, np.array([2.0, NAN, NAN, math.inf]), np.full((4, 2), NAN))


def test_every_activity_gets_a_saving() -> None:
    physical = np.array([False, False, True, False])
    estimate = np.array([0.1, 0.2, 0.3])
    saving, status, cost = join(measured(), {1: estimate}, physical, {1: np.array([0, 3])})
    np.testing.assert_allclose(
        saving, [[0.4, 0.5, 0.6], [0.1, 0.2, 0.3], [0, 0, 0], [-0.2, -0.1, 0]]
    )
    kinds = ActivityStatus
    assert status.tolist() == [kinds.TESTED, kinds.REASONED, kinds.PHYSICAL, kinds.TESTED]
    assert cost.tolist() == [2.0, 2.0, math.inf, math.inf]
    with pytest.raises(ReleaseError, match="neither tested nor reasoned"):
        join(measured(), {}, physical, {})


def test_ai_cost_is_weighted_by_the_hours_it_saves() -> None:
    """Job 0 saves 0.5 x 0.5 at $2 and 0.5 x 0.2 x half at $8, on pay of $20 an hour."""
    weights = SparseMatrix(
        np.array([0, 1, 2]), np.array([0, 0, 1]), np.array([0.5, 0.5, 1.0]), (3, 2)
    )
    limits = SparseMatrix(weights.rows, weights.cols, np.array([0, 0.5, 0]), (3, 2))
    found = ai_cost_share(
        weights, np.array([0, 1, 2]), np.array([0.5, 0.2, -0.1]), limits,
        np.array([2.0, 8.0, math.inf]), np.array([20.0, 30.0]),
    )  # fmt: skip
    assert found[0] == pytest.approx((0.25 * 2 + 0.05 * 8) / 0.3 / 20)
    assert found[1] == 1


@pytest.fixture(scope="module")
def base(tmp_path_factory: pytest.TempPathFactory) -> BaseYearData:
    return build(tmp_path_factory.mktemp("laws"))


def test_package_fits_the_engine(base: BaseYearData) -> None:
    tasks = base.tasks
    n = len(tasks.activities)

    def limits(value: float) -> SparseMatrix:
        work = tasks.weights
        return SparseMatrix(work.rows, work.cols, np.full(work.values.size, value), work.shape)

    saving = np.tile([0.1, 0.2, 0.3], (n, 1))
    found = exposure_arrays(
        base, [limits(0.0), limits(0.0), limits(0.4)], saving, np.zeros(n, dtype=np.int64),
        np.full(n, 3.0),
    )  # fmt: skip
    assert found.limit_discount_low.values.max() == 0
    assert found.limit_discount_high.values.min() == 0.4
    np.testing.assert_array_equal(
        np.column_stack([found.kappa_low, found.kappa, found.kappa_high]), base.kappa
    )
    assert (found.kappa_low < found.kappa).any()
    np.testing.assert_allclose(found.H, np.tile([0.1, 0.2, 0.3], (3, 1)), rtol=1e-9)
    pay = hourly_pay(base)
    np.testing.assert_allclose(found.ai_cost_share, 3 / pay)
    bill = (base.labour.emp * base.labour.wage).sum()
    assert (pay * base.labour.emp.sum(axis=0) * base.labour.hours).sum() == pytest.approx(bill)


ANCHOR = Anchor(occupation="11-1011", title="Chief", low=0.1, high=0.3, reason="Plain sense.")


def test_anchors_stop_a_release() -> None:
    titles = ("Chief Executives", "Teachers", "Labourers")
    check_anchors([ANCHOR], JOBS, titles, np.array([0.2, 0, 0]))
    with pytest.raises(ReleaseError, match=r"Chief: 0.50, expected 0.1 to 0.3"):
        check_anchors([ANCHOR], JOBS, titles, np.array([0.5, 0, 0]))
    with pytest.raises(ReleaseError, match="11-1011 is Teachers, not Chief"):
        check_anchors([ANCHOR], JOBS, ("Teachers", "", ""), np.array([0.2, 0, 0]))
    with pytest.raises(ReleaseError, match="isn't among"):
        check_anchors([ANCHOR], JOBS[1:], titles[1:], np.zeros(2))


def test_committed_anchors_make_sense() -> None:
    for anchor in read_anchors():
        assert anchor.low < anchor.high
