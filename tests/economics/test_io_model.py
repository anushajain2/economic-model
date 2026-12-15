"""Hand-worked input-output results on the toy economy, and rules that hold in any economy."""

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from ripple_engine import io_model as io
from ripple_engine.accounts import Ledger, flow_matrix
from ripple_engine.conventions import FloatArray, Sector

from tests.fixtures.toy import economy as toy

pytestmark = pytest.mark.economics

L = io.leontief_inverse(toy.A)
PER_UNIT = toy.WORKERS_PER_UNIT.sum(axis=1)
PASSES = np.array([True, True])


def toy_demand(consumption: FloatArray = toy.CONSUMPTION) -> io.RealDemand:
    return io.RealDemand(consumption, toy.GOVERNMENT, toy.INVESTMENT, toy.EXPORTS)


def test_io_1_output_and_jobs() -> None:
    f_dom = io.domestic_final_demand(toy_demand(), toy.NO_IMPORTS)
    np.testing.assert_allclose(f_dom, toy.FINAL_DEMAND, atol=1e-12)
    output = io.solve_output(L, f_dom)
    np.testing.assert_allclose(output, toy.OUTPUT, atol=5e-5)
    jobs = io.labour_needed(toy.WORKERS_PER_UNIT, output)
    np.testing.assert_allclose(jobs.sum(axis=1), toy.JOBS_BY_INDUSTRY, atol=5e-3)
    np.testing.assert_allclose(jobs.sum(axis=0), toy.JOBS_BY_OCCUPATION, atol=5e-3)
    assert jobs.sum() == pytest.approx(2516.33, abs=5e-3)


def test_io_2_base_prices_are_one() -> None:
    np.testing.assert_allclose(io.price_change(toy.A, toy.VALUE_ADDED), 1.0, atol=1e-12)


def test_io_3_a_cost_cut_spreads_along_the_supply_chain() -> None:
    change = io.price_change(toy.A, np.array([0.0, 0.0, -0.1]))
    np.testing.assert_allclose(change, [-0.0018, -0.0163, -0.1270], atol=5e-5)
    assert change[toy.SERVICES] < -0.1  # Services also buys from itself


def test_io_4_a_fall_in_demand_costs_suppliers_jobs_too() -> None:
    change = io.solve_output(L, np.array([0.0, 0.0, -30.0]))
    np.testing.assert_allclose(change, [-1.0889, -4.9002, -38.1125], atol=5e-5)
    np.testing.assert_allclose(change * PER_UNIT, [-2.18, -7.35, -152.45], atol=5e-3)


def test_io_5_half_speed_closes_half_the_gap_each_quarter() -> None:
    target = np.array([1.0, 0.9, 0.8])
    first = io.adjust_prices(np.ones(3), target, speed=0.5)
    second = io.adjust_prices(first, target, speed=0.5)
    np.testing.assert_allclose(first, [1.0, 0.95, 0.9], atol=1e-12)
    np.testing.assert_allclose(second, [1.0, 0.925, 0.85], atol=1e-12)


def test_io_6_automation_cuts_clerks_only() -> None:
    adoption = np.array([0.0, 0.0, 0.5])
    cut = np.array([0.0, 0.0, 0.6])
    per_unit = io.labour_coefficients(toy.WORKERS_PER_UNIT, toy.AI_SAVING, adoption, cut, PASSES)
    assert per_unit[toy.SERVICES, toy.CLERKS] == pytest.approx(2.73)
    change = io.labour_needed(per_unit - toy.WORKERS_PER_UNIT, toy.OUTPUT)
    assert change[toy.SERVICES, toy.CLERKS] == pytest.approx(-112.21, abs=5e-3)
    assert np.count_nonzero(change) == 1


# --- rules for any economy ---

shares = st.floats(0.0, 1.0)
money = st.floats(0.0, 1e6)
prices = st.floats(0.2, 3.0)


def vector(values: st.SearchStrategy[float]) -> st.SearchStrategy[FloatArray]:
    return st.lists(values, min_size=3, max_size=3).map(np.array)


@st.composite
def economies(draw: st.DrawFn) -> dict[str, FloatArray]:
    """Inputs that use up at most 90% of output, with any share of them imported."""
    raw = np.array([draw(vector(shares)) for _ in range(3)])
    total = raw * draw(st.floats(0.0, 0.9)) / max(1.0, float(raw.sum(axis=0).max()))
    imported = total * draw(vector(shares))[:, None]
    return {"total": total, "domestic": total - imported, "imported": imported}


@given(economies(), vector(st.floats(-0.05, 0.0)))
def test_lower_costs_never_raise_prices(economy: dict[str, FloatArray], dv: FloatArray) -> None:
    change = io.price_change(economy["domestic"], dv)
    assert (change <= 0).all()
    # Own cost passes through in full, and imported inputs only ever dampen the rest.
    assert (change <= dv + 1e-12).all()
    assert (change >= io.price_change(economy["total"], dv) - 1e-12).all()


@given(
    economies(),
    st.lists(money, min_size=2, max_size=2).map(np.array),
    vector(money),
    vector(money),
    vector(money),
    vector(shares),
    vector(prices),
    vector(prices),
    st.floats(0.0, 2.0),
)
def test_every_dollar_spent_reaches_a_seller(
    economy: dict[str, FloatArray],
    spending: FloatArray,
    government: FloatArray,
    investment: FloatArray,
    exports: FloatArray,
    base_share: FloatArray,
    p: FloatArray,
    import_price: FloatArray,
    response: float,
) -> None:
    bridge = np.array([[0.7, 0.2, 0.1], [0.0, 0.5, 0.5]])
    inputs = io.Inputs(economy["domestic"], economy["imported"])
    share = io.import_shares(base_share, p, import_price, response)
    p_k = io.consumer_prices(p, bridge, share, import_price)
    demand = io.RealDemand(
        io.household_demand(spending, p_k, bridge), government, investment, exports
    )
    output = io.solve_output(
        io.leontief_inverse(inputs.domestic), io.domestic_final_demand(demand, share)
    )
    sales = io.nominal_sales(output, inputs, demand, share, p, import_price)
    size = float(p @ output) + float(spending.sum()) + 1.0

    # Households: what they spend is what sellers at home and abroad receive.
    received = sales.consumption.sum() + sales.consumption_imported.sum()
    assert received == pytest.approx(spending.sum(), abs=1e-9 * size)

    # Every industry sells exactly what it makes.
    sold = (
        sales.intermediate.sum(axis=1)
        + sales.consumption
        + sales.government
        + sales.investment
        + sales.exports
    )
    np.testing.assert_allclose(sold, p * output, atol=1e-9 * size)

    # The ledger holds the same money.
    matrix = flow_matrix(io.post_sales(Ledger(quarter=0), sales))
    assert matrix[:, Sector.HOUSEHOLDS].sum() == pytest.approx(-spending.sum(), abs=1e-9 * size)
    np.testing.assert_allclose(matrix.sum(axis=1), 0.0, atol=1e-9 * size)


def test_value_added_equals_final_demand() -> None:
    output = io.solve_output(L, toy.FINAL_DEMAND)
    np.testing.assert_allclose((toy.A * output).sum(axis=1) + toy.FINAL_DEMAND, output)
    np.testing.assert_allclose((toy.A * output).sum(axis=0) + toy.VALUE_ADDED * output, output)
    assert toy.VALUE_ADDED @ output == pytest.approx(600.0)


def test_value_added_equals_final_demand_minus_imports() -> None:
    share = np.full(3, toy.IMPORT_VARIANT_SHARE)
    inputs = io.Inputs(0.9 * toy.A, 0.1 * toy.A)
    output = io.solve_output(
        io.leontief_inverse(inputs.domestic), io.domestic_final_demand(toy_demand(), share)
    )
    imports = (inputs.imported * output).sum() + 0.1 * (600.0 - toy.EXPORTS.sum())
    assert toy.VALUE_ADDED @ output == pytest.approx(600.0 - imports)
