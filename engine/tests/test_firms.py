import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from ripple_engine import firms as f
from ripple_engine.scenario import Companies, CompanyShares
from ripple_engine.types import ContractError

TABLE = np.repeat(
    np.array([[0.3, 0.3, 0.4, 0.5, 0.1, 0.1, 0.2], [0.1, 0.5, 0.4, 0.2, 0.3, 0.4, 0.0]])[
        :, :, None
    ],
    3,
    axis=2,
)
share = st.floats(0.0, 1.0)


def test_presets_move_every_industry_halfway() -> None:
    lean = f.company_policy(TABLE, Companies(behaviour="lean"))
    np.testing.assert_allclose(lean.freed, [[0.65, 0.15, 0.2], [0.55, 0.25, 0.2]])
    np.testing.assert_allclose(lean.saved, [[0.25, 0.05, 0.05], [0.1, 0.15, 0.2]])
    grow = f.company_policy(TABLE, Companies(behaviour="grow"))
    np.testing.assert_allclose(grow.freed, [[0.15, 0.15, 0.7], [0.05, 0.25, 0.7]])
    np.testing.assert_allclose(grow.saved, [[0.75, 0.05, 0.05], [0.6, 0.15, 0.2]])
    np.testing.assert_allclose(grow.tax_response, [0.2, 0.0])


def test_freezing_hiring_changes_only_layoffs() -> None:
    own = f.company_policy(TABLE, Companies(behaviour="reasoned_default"))
    freeze = f.company_policy(TABLE, Companies(behaviour="freeze_hiring"))
    np.testing.assert_allclose(freeze.freed[:, 0], 0)
    np.testing.assert_allclose(freeze.freed[:, 1], own.freed[:, 0] + own.freed[:, 1])
    np.testing.assert_allclose(freeze.freed[:, 2], own.freed[:, 2])
    np.testing.assert_allclose(freeze.saved, own.saved)


def test_custom_shares_replace_every_industry() -> None:
    shares = CompanyShares(
        layoffs=0.2, freezes=0.3, redeployment=0.5, prices=0.4, raises=0.1, investment=0.2
    )
    policy = f.company_policy(TABLE, Companies(behaviour="custom", custom=shares))
    np.testing.assert_allclose(policy.freed, [[0.2, 0.3, 0.5]] * 2)
    np.testing.assert_allclose(policy.saved, [[0.4, 0.1, 0.2]] * 2)
    np.testing.assert_allclose(policy.share_cut, 0.5)


@pytest.mark.parametrize(
    ("freed", "saved"), [([0.3, 0.3, 0.3], [0.1] * 3), ([1.0, 0.0, 0.0], [0.5, 0.4, 0.2])]
)
def test_impossible_shares_are_rejected(freed: list[float], saved: list[float]) -> None:
    with pytest.raises(ContractError, match="sum to"):
        f.CompanyPolicy(np.array([freed]), np.array([saved]), np.zeros(1))
    with pytest.raises(ValueError, match="sum to"):
        if sum(freed) < 1:
            f.split_freed_hours(np.ones((1, 1)), np.array([freed]), np.ones((1, 1)))
        else:
            f.savings_decisions(np.ones(1), np.array([saved]), np.ones(1))


def test_savings_count_the_ai_tax_and_can_be_negative() -> None:
    hours, pay, cost = np.array([[100.0]]), np.array([[20.0]]), np.array([0.5])
    assert f.savings(hours, pay, cost, 1.0)[0] == pytest.approx(1000)
    assert f.savings(hours, pay, cost, 1.5 * 1.1)[0] == pytest.approx(2000 * (1 - 0.825))
    assert f.savings(hours, pay, cost, 3.0)[0] == pytest.approx(-1000)


def test_loss_making_industries_pay_no_dividends() -> None:
    paid, kept = f.payouts(np.array([100.0, -50.0]), np.array([0.4, 0.4]))
    assert paid.tolist() == [40.0, 0.0]
    assert kept.tolist() == [60.0, -50.0]


# --- choosing people ---


@given(st.integers(0, 2**32), st.floats(0, 60), st.floats(0, 60))
def test_a_higher_target_keeps_everyone_already_chosen(seed: int, one: float, two: float) -> None:
    rng = np.random.default_rng(seed)
    cell = rng.integers(-1, 2, 30)
    weights, order, last = rng.uniform(1, 5, 30), rng.random(30), rng.random(30)
    low, high = (
        f.choose_people(cell, np.array([target, 7.0]), weights, order, last)
        for target in sorted((one, two))
    )
    assert not (low & ~high).any()
    assert not high[cell == -1].any()
    taken = weights[high & (cell == 1)].sum()
    assert abs(taken - min(7.0, weights[cell == 1].sum())) <= 5


def test_choosing_from_nobody() -> None:
    none = f.choose_people(np.array([-1, -1]), np.array([5.0]), np.ones(2), np.ones(2), np.ones(2))
    assert not none.any()
