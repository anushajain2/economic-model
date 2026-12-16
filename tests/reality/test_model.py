"""What the model says about past events, on invented data that can be checked by hand."""

from dataclasses import replace

import numpy as np
import pytest
from ripple_engine.conventions import FloatArray, Situation

from reality import model
from tests.fixtures.toy import economy as toy
from tests.fixtures.toy.snapshot import toy_snapshot

SNAPSHOT = toy_snapshot()


def imports(share: float) -> FloatArray:
    return np.full(3, share)


def test_one_price_held_where_it_was_measured_spreads_to_buyers() -> None:
    """Factory prices rise 10%. With no other cause and full adjustment, Farm buys 0.1 of Factory
    per dollar, nothing of Services and 0.1 of itself, so it rises 0.1 x 0.1 / (1 - 0.1).
    Services buys 0.1 of Factory and 0.2 of itself, so it rises 0.1 x 0.1 / (1 - 0.2).
    """
    p, foreign = model.prices_after(SNAPSHOT, toy.FACTORY, 0.1, 0.1, 1.0, 1)
    # Farm also buys nothing from Services, and Services nothing from Farm.
    np.testing.assert_allclose(p - 1, [0.01 / 0.9, 0.1, 0.01 / 0.8])
    np.testing.assert_allclose(foreign, [1, 1.1, 1])


def test_prices_move_part_of_the_way_each_quarter() -> None:
    one, _ = model.prices_after(SNAPSHOT, toy.FACTORY, 0.1, 0.1, 0.5, 1)
    two, _ = model.prices_after(SNAPSHOT, toy.FACTORY, 0.1, 0.1, 0.5, 2)
    full, _ = model.prices_after(SNAPSHOT, toy.FACTORY, 0.1, 0.1, 1.0, 1)
    others = [toy.FARM, toy.SERVICES]
    np.testing.assert_allclose((one - 1)[others], 0.5 * (full - 1)[others])
    np.testing.assert_allclose((two - 1)[others], 0.75 * (full - 1)[others])
    assert one[toy.FACTORY] == pytest.approx(1.1)


def test_a_tariff_raises_costs_only_through_imports() -> None:
    """A tenth of every input comes from abroad, so a 20% tariff on Factory goods adds
    0.2 x 0.1 x 0.1 to a dollar of Services, before anything passes between industries."""
    untouched, _ = model.prices_after(SNAPSHOT, toy.FACTORY, 0.2, None, 1.0, 1)
    np.testing.assert_allclose(untouched, 1)
    economy = replace(SNAPSHOT.economy, A_dom=0.9 * toy.A, import_share=imports(0.1))
    p, _ = model.prices_after(replace(SNAPSHOT, economy=economy), toy.FACTORY, 0.2, None, 1.0, 1)
    cost = 0.2 * 0.1 * toy.A[toy.FACTORY]
    np.testing.assert_allclose(p - 1, np.linalg.solve(np.eye(3) - 0.9 * toy.A.T, cost))


def test_content_counts_what_suppliers_use() -> None:
    """Wherever it was made: a tenth comes from abroad here."""
    economy = replace(SNAPSHOT.economy, A_dom=0.9 * toy.A, import_share=imports(0.1))
    share = model.content(replace(SNAPSHOT, economy=economy), toy.FACTORY)
    total = np.linalg.inv(np.eye(3) - toy.A)[toy.FACTORY]
    np.testing.assert_allclose(share, SNAPSHOT.bridge.pce_to_industry @ total)


def test_jobs_fall_with_what_people_stop_buying() -> None:
    """If households buy 10% less of everything, output falls by L x 10% of consumption."""
    change = np.full(SNAPSHOT.bridge.category_group.size, -0.1)
    lost = np.linalg.inv(np.eye(3) - toy.A) @ (0.1 * toy.CONSUMPTION)
    np.testing.assert_allclose(
        model.jobs_after_spending_falls(SNAPSHOT, change), -lost / toy.OUTPUT, rtol=1e-4
    )


def test_spending_on_imports_costs_no_jobs_here() -> None:
    """A tenth of inputs and of what is bought here comes from abroad, so only 0.9 x the fall in
    consumption reaches makers at home."""
    economy = replace(SNAPSHOT.economy, A_dom=0.9 * toy.A, import_share=imports(0.1))
    change = np.full(SNAPSHOT.bridge.category_group.size, -0.1)
    chain = np.linalg.inv(np.eye(3) - 0.9 * toy.A)
    lost = chain @ (0.09 * toy.CONSUMPTION)
    home = 0.9 * (toy.CONSUMPTION + toy.INVESTMENT + toy.GOVERNMENT) + toy.EXPORTS
    found = model.jobs_after_spending_falls(replace(SNAPSHOT, economy=economy), change)
    np.testing.assert_allclose(found, -lost / (chain @ home), rtol=1e-4)


def test_machines_take_cash_work_while_branches_grow() -> None:
    """Clerks spend 0.4 of their time on the one task about cash. Layoffs and hiring freezes take
    the companies' share of it, and a quarter more branches need a quarter more of the rest."""
    tasks = list(SNAPSHOT.meta.tasks)
    tasks[1] = tasks[1].model_copy(update={"label": "Cash checks and pay out Money"})
    meta = SNAPSHOT.meta.model_copy(update={"tasks": tuple(tasks)})
    bank = replace(SNAPSHOT, meta=meta)
    assert model.cash_share(bank, toy.CLERKS) == pytest.approx(0.4)
    assert model.cash_share(bank, toy.CRAFTS) == 0
    table = SNAPSHOT.policies.company[toy.SERVICES, :, 1]
    cut = table[0] + table[1]
    found = model.jobs_after_machines(bank, toy.SERVICES, toy.CLERKS, 0.25)
    assert found == pytest.approx(1.25 * (1 - 0.4 * cut) - 1)


def test_payments_are_spent_as_each_kind_of_household_would() -> None:
    share = np.array([0.8, 0.6, 0.4, 0.2])  # by cushion, the only thing toy types differ in
    spend = SNAPSHOT.policies.spend_share.copy()
    spend[:, Situation.ONE_OFF_PAYMENT] = share[:, None, None]
    snapshot = replace(SNAPSHOT, policies=replace(SNAPSHOT.policies, spend_share=spend))
    found, homes = model.spent_of_payment(snapshot)
    np.testing.assert_allclose(found[homes > 0], share[homes > 0])
    assert homes.sum() == pytest.approx(SNAPSHOT.households.hh_weight.sum())
