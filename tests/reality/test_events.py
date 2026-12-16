"""The pass rules, on an invented economy dressed up as the events need it."""

from dataclasses import replace
from typing import Any

import numpy as np
import pandas as pd
import pytest
from ripple_engine.conventions import Situation
from ripple_engine.types import Codes, Snapshot

from pipeline.crosswalks.spending import accounts_names
from reality import events, model
from reality import measured as seen
from tests.fixtures.toy import economy as toy
from tests.fixtures.toy.snapshot import toy_snapshot

CATEGORIES = ("housing", "medical_care", "groceries", "eating_out", "fuel", "transport_services",
              "vehicles", "clothing")  # fmt: skip
PARAMS = {"prices.adjustment_speed": 0.5}


def renamed(codes: Codes, *names: str) -> Codes:
    assert len(codes) == len(names)
    return tuple(
        one.model_copy(update={"code": name, "label": name.title()})
        for one, name in zip(codes, names, strict=True)
    )


@pytest.fixture(scope="module")
def snapshot() -> Snapshot:
    """Farm becomes banking, Factory refining and Services making appliances."""
    plain = toy_snapshot()
    meta = plain.meta.model_copy(
        update={
            "industries": renamed(plain.meta.industries, "521CI", "324", "335"),
            "occupations": renamed(plain.meta.occupations, "43-3071", "51-8093"),
            "spending_categories": renamed(plain.meta.spending_categories, *CATEGORIES),
        }
    )
    economy = replace(plain.economy, import_share=np.full(3, 0.1), A_dom=0.9 * toy.A)
    return replace(plain, meta=meta, economy=economy)


def series(name: str, levels: dict[tuple[int, int], float]) -> list[dict[str, Any]]:
    """Monthly values that stay level within each quarter."""
    return [
        {"series": name, "year": year, "month": 3 * quarter - back, "value": value}
        for (year, quarter), value in levels.items()
        for back in range(3)
    ]


def petrol_tables(
    snapshot: Snapshot, scale: float = 1.0, speed: float = 0.5, inflation: float = 0.04
) -> dict[str, pd.DataFrame]:
    """Prices that follow the model, times `scale`, on top of inflation everywhere."""
    consumer, producer = [], []
    facts = events.facts()
    for start, end in (("start", "end"), ("earlier_start", "earlier_end")):
        first, last = (tuple(facts["petrol"][one]) for one in (start, end))
        producer += series("PCU324110324110", {first: 100, last: 130})
        quarters = events._quarters(facts["petrol"][start], facts["petrol"][end])
        p, abroad = model.prices_after(snapshot, 1, 0.3, 0.3, speed, quarters)
        rises = model.category_rises(snapshot, p, abroad)
        weight = model.spending(snapshot) * [c not in ("groceries", "eating_out", "fuel")
                                             for c in CATEGORIES]  # fmt: skip
        usual = weight @ rises / weight.sum()
        consumer += series(events.CORE, {first: 100, last: 100 * (1 + inflation)})
        for name, code in facts["consumer_prices"].items():
            more = scale * (rises[CATEGORIES.index(name)] - usual)
            consumer += series(code, {first: 100, last: 100 * (1 + inflation + more)})
    return {"consumer_prices": pd.DataFrame(consumer), "producer_prices": pd.DataFrame(producer)}


def test_petrol_passes_when_prices_follow_the_model(snapshot: Snapshot) -> None:
    found = events.petrol(snapshot, petrol_tables(snapshot), PARAMS)
    assert found.passed
    assert len(found.rows) == 3
    for row in found.rows:
        assert row.model == pytest.approx(row.measured)
    assert events.petrol(snapshot, petrol_tables(snapshot, scale=1.9), PARAMS).passed
    assert not events.petrol(snapshot, petrol_tables(snapshot, scale=2.1), PARAMS).passed
    assert not events.petrol(snapshot, petrol_tables(snapshot, scale=-1.0), PARAMS).passed


def test_the_speed_of_prices_comes_from_the_earlier_rise(snapshot: Snapshot) -> None:
    tables = petrol_tables(snapshot, speed=0.4)
    assert events.price_speed(snapshot, tables, 0.25, 1.0) == pytest.approx(0.4)
    # What happened in 2022 has no say in it.
    for table in tables.values():
        table.loc[table["year"] == 2022, "value"] *= 1.5
    assert events.price_speed(snapshot, tables, 0.25, 1.0) == pytest.approx(0.4)


def test_order_and_size_both_count() -> None:
    a = np.array([0.3, 0.2, 0.1])
    assert events.same_order(a, a * 5)
    assert not events.same_order(a, a[::-1])
    assert events.within_factor(a, 2 * a)
    assert not events.within_factor(a, 2.01 * a)
    assert not events.within_factor(a, -a)
    assert not events.within_factor(a, np.zeros(3))


@pytest.mark.parametrize(("actual", "passed"), [(1.02, True), (1.5, False), (0.98, False)])
def test_a_tariff_is_a_tenth_of_appliances(snapshot: Snapshot, actual: float, passed: bool) -> None:
    """A tenth of appliances are imported and cost 20% more, so prices rise 2% and a little."""
    levels = {(2017, 4): 100.0, (2018, 3): 100 * actual}
    tables = {"consumer_prices": pd.DataFrame(series("CUUR0000SS30021", levels))}
    found = events.washing_machines(snapshot, tables, PARAMS)
    assert 0.02 < found.rows[0].model < 0.03
    assert found.rows[0].measured == pytest.approx(actual - 1)
    assert found.passed is passed


def lockdown_tables(change: float, lost: dict[str, float]) -> dict[str, pd.DataFrame]:
    names = [name for category in CATEGORIES for name in accounts_names()[category]]
    spending = [
        {"account": name, "year": 2020, "month": month, "value": value}
        for name in names
        for month, value in ((2, 100.0), (4, 100 * (1 + change)))
    ]
    jobs = [
        {"industry": code, "year": 2020, "month": month, "jobs": value}
        for code, share in lost.items()
        for month, value in ((2, 1000.0), (4, 1000 * (1 - share)))
    ]
    return {"monthly_spending": pd.DataFrame(spending), "monthly_jobs": pd.DataFrame(jobs)}


def test_lockdown_needs_the_same_industries_and_sizes(snapshot: Snapshot) -> None:
    change = np.full(len(CATEGORIES), -0.2)
    share = -model.jobs_after_spending_falls(snapshot, change)
    codes = ("5221", "324", "335")  # in the order of the industries
    exact = dict(zip(codes, share, strict=True))
    found = events.lockdown(snapshot, lockdown_tables(-0.2, exact), PARAMS)
    assert found.passed
    for row in found.rows:
        assert row.model == pytest.approx(row.measured)
    # Banks and refineries lose almost the same, so swapping them is close but out of order.
    swapped = exact | {"5221": exact["324"], "324": exact["5221"]}
    assert not events.lockdown(snapshot, lockdown_tables(-0.2, swapped), PARAMS).passed
    bigger = {code: 1.3 * value for code, value in exact.items()}
    assert events.lockdown(snapshot, lockdown_tables(-0.2, bigger), PARAMS).passed
    bigger = {code: 1.4 * value for code, value in exact.items()}
    assert not events.lockdown(snapshot, lockdown_tables(-0.2, bigger), PARAMS).passed


def test_tellers_are_judged_on_direction(snapshot: Snapshot) -> None:
    branches = pd.DataFrame({"year": [1999, 2008], "branches": [100.0, 120.0]})
    for tellers, passed in ((110.0, True), (60.0, False)):
        jobs = pd.DataFrame({"year": [1999, 2008], "tellers": [100.0, tellers]})
        tables = {"bank_branches": branches, "bank_tellers": jobs}
        found = events.tellers(snapshot, tables, PARAMS)
        assert found.rows[0].model == pytest.approx(0.2)  # no toy task is about cash
        assert found.passed is passed
    with pytest.raises(seen.MissingDataError, match="same two years"):
        events.tellers(snapshot, tables | {"bank_branches": branches.head(1)}, PARAMS)


def test_missing_tables_are_named(snapshot: Snapshot) -> None:
    with pytest.raises(seen.MissingDataError, match="monthly_spending"):
        events.lockdown(snapshot, {}, PARAMS)


# --- payments ---


def survey(shares: tuple[float, ...], seed: int = 1, noise: float = 50.0) -> pd.DataFrame:
    """Homes seen twice. Each spends its cushion's share of a payment, and everyone's spending
    falls by 1,000 in the meantime."""
    rng = np.random.default_rng(seed)
    rows = []
    for home in range(1600):
        band = home % 4
        paid = (0.0, 1200.0, 2400.0)[int(rng.integers(3))]
        about = {"home": str(home), "weight": 1.0 + home % 3, "no_work": False, "fixed": 3000.0,
                 "savings": (500.0, 2000.0, 4500.0, 9000.0)[band]}  # fmt: skip
        later = 4000 + shares[band] * paid + float(rng.normal(0, noise))
        # People asked in August got less and had gone back to spending more.
        august = home % 8 > 3
        if august:
            later += 1500 - shares[band] * paid / 2
            paid /= 2
        month = 7 + august
        rows.append(
            about | {"interview": 2, "month": month - 3, "payment": 0.0, "flexible": 5000.0}
        )
        rows.append(about | {"interview": 3, "month": month, "payment": paid, "flexible": later})
    return pd.DataFrame(rows)


SHARES = (0.65, 0.5, 0.35, 0.2)


def test_spending_of_a_payment_is_found_behind_what_happened_to_everyone() -> None:
    share, low, high = seen.spent_of_payment(survey(SHARES), seed=1, draws=100)
    np.testing.assert_allclose(share[1:], SHARES, atol=0.02)
    assert share[0] == pytest.approx(np.mean(SHARES), abs=0.02)
    assert (low < share).all()
    assert (share < high).all()


def test_too_few_homes_give_no_answer() -> None:
    share = seen.spent_of_payment(survey(SHARES).head(300), seed=1, draws=5)[0]
    assert np.isfinite(share[0])
    assert np.isnan(share[1:]).all()


def spending_like(snapshot: Snapshot, shares: tuple[float, ...]) -> Snapshot:
    spend = snapshot.policies.spend_share.copy()
    spend[:, Situation.ONE_OFF_PAYMENT] = np.array(shares)[:, None, None]
    return replace(snapshot, policies=replace(snapshot.policies, spend_share=spend))


def test_payments_need_the_right_total_and_order(snapshot: Snapshot) -> None:
    homes = survey(SHARES, noise=1500.0)
    _, weight = model.spent_of_payment(snapshot)
    middle = seen.spent_of_payment(homes, 1, 100)[0][0]

    def alike(shares: tuple[float, ...]) -> tuple[float, ...]:
        """Shift the shares so that their average is the one measured."""
        gap = middle - float(np.array(shares) @ weight / weight.sum())
        return tuple(one + gap for one in shares)

    assert events.payments(spending_like(snapshot, alike(SHARES)), homes, draws=100).passed
    backwards = alike(SHARES[::-1])
    assert not events.payments(spending_like(snapshot, backwards), homes, draws=100).passed
    too_much = tuple(one + 0.2 for one in alike(SHARES))
    assert not events.payments(spending_like(snapshot, too_much), homes, draws=100).passed
