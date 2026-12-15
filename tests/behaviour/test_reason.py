"""What households can answer, three runs of each question, and the numbers that come out."""

from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError
from ripple_engine.conventions import CategoryGroup, Level, Situation

from behaviour.actions import ACTIONS, ANSWERS, DEEPEST_CUT
from behaviour.package import Question, household_tables
from behaviour.reason import (
    Notebook,
    Reasoned,
    household_request,
    middle,
    reason_household,
    spread,
)
from tests.behaviour.answers import household
from tests.fixtures.fake_ai import FakeAI, gives

JOB = Situation.MAIN_EARNER_LAID_OFF
FACTS = {"savings": 4200.0, "months of fixed costs that savings cover": 1.5}
YOUNG = np.array([0, 0, 0, 0, 1, 0, 0, 0])
OLD = np.array([0, 0, 3, 0, 1, 0, 0, 0])


def test_each_situation_explains_every_field_it_asks_for() -> None:
    for situation, shape in ANSWERS.items():
        shape.model_validate(household(situation))
        for field in set(shape.model_fields) - {"reasoning"}:
            assert f'"{field}"' in ACTIONS[shape], (situation, field)
    assert Situation.TAX_CHANGE not in ANSWERS


@pytest.mark.parametrize(
    ("changes", "problem"),
    [
        ({"reservation": [0.8, 0.9] + [0.7] * 6}, "can't rise"),
        ({"stop_search": [0.1] * 7}, "at least 8"),
        ({"move": 1.2}, "less than or equal to 1"),
        ({"reasoning": ""}, "reasoning"),
        ({"hope": 1}, "hope"),
    ],
)
def test_impossible_answers_are_refused(changes: dict[str, object], problem: str) -> None:
    with pytest.raises(ValidationError, match=problem):
        ANSWERS[JOB].model_validate(household(JOB, **changes))


def test_nobody_stops_a_whole_kind_of_spending_or_spends_a_payment_twice() -> None:
    ANSWERS[JOB].model_validate(household(JOB, cut=DEEPEST_CUT))
    with pytest.raises(ValidationError):
        ANSWERS[JOB].model_validate(household(JOB, cut=1.0))
    once = Situation.ONE_OFF_PAYMENT
    with pytest.raises(ValidationError, match="more than 1"):
        ANSWERS[once].model_validate(household(once, spend_share=[0.6, 0.5, 0, 0]))
    regular = Situation.REGULAR_PAYMENT
    ANSWERS[regular].model_validate(household(regular, spend_share=[1, 1, 1, 1]))


def ask(ai: FakeAI, key: np.ndarray = YOUNG, problem: str = "") -> Reasoned:
    return reason_household(ai, "a.b", key, JOB, FACTS, "Laid off.", problem)[0]


def test_three_runs_with_the_facts_and_nothing_else() -> None:
    ai = FakeAI(gives(household(JOB)))
    found, usage = reason_household(ai, "a.b", YOUNG, JOB, FACTS, "Laid off.")
    assert len(found.runs) == len(usage) == 3
    assert not found.needs_review
    request = household_request(FACTS, JOB, "Laid off.")
    assert {turns[0].text for _, turns, _ in ai.sent} == {request}  # type: ignore[union-attr]
    assert "4200.0" in request
    assert "{" not in request.split("Choose a value")[1]
    assert all(tools == () for _, _, tools in ai.sent)
    ask(ai, problem="more savings")
    assert "more savings" in ai.sent[-1][1][0].text  # type: ignore[union-attr]


def test_outside_evidence_and_unknown_numbers_need_a_person() -> None:
    for text in ("Studies show families cut back.", "They have 37 days left."):
        found = ask(FakeAI(gives(household(JOB, reasoning=text))))
        assert found.needs_review
        assert found.runs == ()
        assert len(found.problems) == 3
    fine = "Savings cover 1.5 months, so they cut 20% from eating out at first."
    assert not ask(FakeAI(gives(household(JOB, reasoning=fine)))).needs_review
    reviewed = ask(FakeAI(gives(household(JOB, reasoning=text)))).model_copy(
        update={"reviewed_by": "Ana"}
    )
    assert not reviewed.needs_review


def test_one_bad_answer_gets_one_more_try() -> None:
    bad, good = gives(household(JOB, move=3)), gives(household(JOB))
    ai = FakeAI(bad, good, good, good)
    found, usage = reason_household(ai, "a.b", YOUNG, JOB, FACTS, "Laid off.")
    assert (len(found.runs), len(usage)) == (3, 4)


def test_only_people_of_62_and_over_claim_early() -> None:
    ai = FakeAI(gives(household(JOB, early_claim=0.3)))
    assert "under 62" in ask(ai).problems[0]
    assert not ask(ai, OLD).needs_review


def test_the_middle_of_three_runs_and_their_range(tmp_path: Path) -> None:
    runs = [
        ANSWERS[JOB].model_validate(household(JOB, cut=cut, move=move, reasoning=f"Run {name}"))
        for name, cut, move in (("a", 0.1, 0.0), ("b", 0.3, 0.1), ("c", 0.25, 0.4))
    ]
    np.testing.assert_allclose(spread(runs, "move"), [0.0, 0.1, 0.4])
    cut = spread(runs, "cut_share")
    assert cut.shape == (6, 4, 3)
    np.testing.assert_allclose(cut[CategoryGroup.GROCERIES, 2], [0.1, 0.25, 0.3])
    assert middle(runs).reasoning == "Run b"
    with pytest.raises(ValueError, match="no usable answer"):
        spread([], "move")

    book = Notebook(tmp_path)
    assert not book.has("x")
    book.save(Reasoned(name="x", runs=tuple(runs)))
    assert book.read("x", ANSWERS[JOB]).runs == tuple(runs)


def test_answers_land_in_their_own_row_and_situation() -> None:
    once = Situation.ONE_OFF_PAYMENT
    asked = [Question(1, JOB, "j"), Question(0, once, "o")]
    plans = ([0.6, 0.0, 0.4, 0], [0.0, 0.6, 0.4, 0], [0.6, 0.6 - 0.2, 0, 0])
    given = {
        "j": [household(JOB, retrain=x) for x in (0.1, 0.2, 0.6)],
        "o": [household(once, spend_share=plan) for plan in plans],
    }

    def read(name: str, shape: type) -> Reasoned:
        return Reasoned(name=name, runs=tuple(shape.model_validate(one) for one in given[name]))

    found = household_tables(2, asked, read)
    np.testing.assert_allclose(found["retrain"][1, JOB], [0.1, 0.2, 0.6])
    assert found["retrain"].sum() == pytest.approx(0.9)
    np.testing.assert_allclose(found["cut_share"][1, JOB], 0.2)
    assert (found["reservation"][0] == 1).all()
    spent = found["spend_share"][0, once]
    # The middle plan would be 0.6 + 0.4 + 0.4 of the payment.
    np.testing.assert_allclose(spent[:, Level.CENTRAL], np.array([0.6, 0.4, 0.4, 0]) / 1.4)
    assert (spent[:, Level.LOW] <= spent[:, Level.CENTRAL]).all()

    def unfinished(name: str, shape: type) -> Reasoned:
        return Reasoned(name=name, runs=())

    with pytest.raises(ValueError, match="review j first"):
        household_tables(2, asked, unfinished)
