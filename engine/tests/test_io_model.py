import numpy as np
import pytest
from ripple_engine import io_model as io
from ripple_engine.accounts import Ledger, flow_matrix, net_lending
from ripple_engine.conventions import Sector

from tests.fixtures.toy import economy as toy

ONES = np.ones(3)


def test_leontief_inverse() -> None:
    np.testing.assert_allclose(
        io.leontief_inverse(toy.A),
        [[1.1434, 0.2904, 0.0363], [0.1452, 1.3067, 0.1633], [0.0181, 0.1633, 1.2704]],
        atol=5e-5,
    )


# --- prices ---


def test_no_cost_change_means_no_price_change() -> None:
    assert (io.price_change(toy.A, np.zeros(3)) == 0).all()


def test_foreign_suppliers_do_not_pass_on_us_savings() -> None:
    """With every input imported, only an industry's own cost moves its price."""
    dv = np.array([0.0, 0.0, -0.1])
    np.testing.assert_array_equal(io.price_change(np.zeros((3, 3)), dv), dv)


def test_adjust_prices_stops_on_an_implausible_target() -> None:
    with pytest.raises(io.ImplausiblePriceError, match="1"):
        io.adjust_prices(ONES, np.array([1.0, 0.009, 1.0]), speed=0.5)


@pytest.mark.parametrize("speed", [-0.1, 1.1])
def test_adjust_prices_rejects_impossible_speeds(speed: float) -> None:
    with pytest.raises(ValueError, match="speed"):
        io.adjust_prices(ONES, ONES, speed)


# --- imports and consumer prices ---


def test_import_share_rises_with_the_home_price() -> None:
    """A 1% rise in the home price raises the share by 1% of itself: 0.20 to 0.202."""
    base = np.array([0.2, 0.2, 0.0])
    share = io.import_shares(base, np.array([1.01, 1.0, 2.0]), ONES, response=1.0)
    np.testing.assert_allclose(share, [0.202, 0.2, 0.0])


def test_import_share_falls_when_imports_get_dearer() -> None:
    share = io.import_shares(np.full(3, 0.2), ONES, np.full(3, 1.25), response=1.0)
    np.testing.assert_allclose(share, 0.16)


def test_import_share_never_passes_one() -> None:
    share = io.import_shares(np.full(3, 0.8), np.full(3, 2.0), ONES, response=1.0)
    np.testing.assert_array_equal(share, 1.0)


def test_consumer_prices_blend_home_and_foreign_prices() -> None:
    """Half Factory, half Services, 10% imported at 1: 0.5(0.9x0.98+0.1) + 0.5(0.9x0.87+0.1)."""
    p = np.array([1.0, 0.98, 0.87])
    bridge = np.array([[0.0, 0.5, 0.5], [1.0, 0.0, 0.0]])
    p_k = io.consumer_prices(p, bridge, np.full(3, 0.1), ONES)
    np.testing.assert_allclose(p_k, [0.9325, 1.0])


# --- demand and output ---


def test_household_demand_in_base_year_dollars() -> None:
    """$100 at a price of 0.8 buys 125 units, split 60/40."""
    demand = io.household_demand(np.array([100.0]), np.array([0.8]), np.array([[0.6, 0.4, 0.0]]))
    np.testing.assert_allclose(demand, [75.0, 50.0, 0.0])


def test_exports_are_never_treated_as_imported() -> None:
    demand = io.RealDemand(
        consumption=np.full(3, 50.0),
        government=np.full(3, 30.0),
        investment=np.full(3, 20.0),
        exports=np.full(3, 10.0),
    )
    np.testing.assert_allclose(io.domestic_final_demand(demand, np.full(3, 0.1)), 100.0)


# --- labour ---


def test_labour_coefficient() -> None:
    per_unit = io.labour_coefficients(
        np.array([[4.0, 4.0]]),
        np.array([0.3, 0.3]),
        np.array([0.5]),
        np.array([0.6]),
        np.array([True, False]),
    )
    np.testing.assert_allclose(per_unit, [[3.64, 4.0]])  # the second fails the cost test


def test_demand_gap() -> None:
    layoffs, openings = io.demand_gap(
        needed=np.array([[8.0, 12.0, 5.0]]), employed=np.array([[10.0, 10.0, 5.0]])
    )
    np.testing.assert_array_equal(layoffs, [[2.0, 0.0, 0.0]])
    np.testing.assert_array_equal(openings, [[0.0, 2.0, 0.0]])


def test_only_a_fall_in_demand_costs_jobs() -> None:
    """Groups of 10 needing 8: no fall, a fall of 1 and a fall of 5. Then 12 people where 10
    were needed and now 7: the fall of 3 goes, the 2 hired beyond need stay for now."""
    employed = np.array([[10.0, 10.0, 10.0, 12.0]])
    needed = np.array([[8.0, 8.0, 8.0, 7.0]])
    before = np.array([[8.0, 9.0, 13.0, 10.0]])
    found = io.demand_layoffs(employed, needed, before)
    np.testing.assert_array_equal(found, [[0.0, 1.0, 2.0, 3.0]])


# --- AI purchases ---


def test_ai_supplier_mix_follows_output_among_suppliers() -> None:
    mix = io.ai_supplier_mix(np.array([False, True, True]), np.array([50.0, 10.0, 30.0]))
    np.testing.assert_allclose(mix, [0.0, 0.25, 0.75])
    with pytest.raises(ValueError, match="supplies AI"):
        io.ai_supplier_mix(np.array([False, False, False]), ONES)


def test_ai_purchases_are_split_between_home_and_abroad() -> None:
    """Farm buys 0.02 of AI per unit, all from Services, a quarter of it imported."""
    before = io.Inputs(0.9 * toy.A, 0.1 * toy.A)
    after = io.with_ai_inputs(
        before,
        ai_per_output=np.array([0.02, 0.0, 0.0]),
        supplier_mix=np.array([0.0, 0.0, 1.0]),
        import_share=np.array([0.0, 0.0, 0.25]),
    )
    expected = np.zeros((3, 3))
    expected[toy.SERVICES, toy.FARM] = 1.0
    np.testing.assert_allclose(after.domestic - before.domestic, 0.015 * expected, atol=1e-15)
    np.testing.assert_allclose(after.imported - before.imported, 0.005 * expected, atol=1e-15)


def test_no_ai_changes_nothing() -> None:
    before = io.Inputs(0.9 * toy.A, 0.1 * toy.A)
    after = io.with_ai_inputs(before, np.zeros(3), np.array([0.0, 0.0, 1.0]), np.zeros(3))
    np.testing.assert_array_equal(after.domestic, before.domestic)
    np.testing.assert_array_equal(after.imported, before.imported)


# --- payments ---


def test_post_sales_on_the_toy_economy() -> None:
    """No imports, base prices: firms receive 420 from households, 50 from government and 40
    from abroad; 90 of investment stays among firms."""
    demand = io.RealDemand(toy.CONSUMPTION, toy.GOVERNMENT, toy.INVESTMENT, toy.EXPORTS)
    inputs = io.Inputs(toy.A, np.zeros((3, 3)))
    output = io.solve_output(io.leontief_inverse(toy.A), toy.FINAL_DEMAND)
    sales = io.nominal_sales(output, inputs, demand, toy.NO_IMPORTS, ONES, ONES)
    ledger = io.post_sales(Ledger(quarter=0), sales)
    net = net_lending(ledger)
    assert net[Sector.HOUSEHOLDS] == pytest.approx(-420.0)
    assert net[Sector.GOVERNMENT] == pytest.approx(-50.0)
    assert net[Sector.FIRMS] == pytest.approx(510.0)
    assert net[Sector.REST_OF_WORLD] == pytest.approx(-40.0)
    between_firms = {p.kind: p for p in ledger.postings if p.payee is Sector.FIRMS}
    assert between_firms["investment"].paid == pytest.approx(90.0)
    assert between_firms["intermediate"].paid == pytest.approx(output.sum() - 600.0)
    for posting in ledger.postings:
        assert posting.detail is not None


def test_imports_are_paid_to_the_rest_of_the_world() -> None:
    """A tenth of 420, 50 and 90 imported, at a foreign price of 2."""
    demand = io.RealDemand(toy.CONSUMPTION, toy.GOVERNMENT, toy.INVESTMENT, toy.EXPORTS)
    inputs = io.Inputs(np.zeros((3, 3)), np.zeros((3, 3)))
    share, foreign = np.full(3, 0.1), np.full(3, 2.0)
    sales = io.nominal_sales(toy.OUTPUT, inputs, demand, share, ONES, foreign)
    abroad = flow_matrix(io.post_sales(Ledger(quarter=0), sales))[:, Sector.REST_OF_WORLD]
    assert abroad.sum() == pytest.approx(84.0 + 10.0 + 18.0 - 40.0)


def test_input_payments_name_the_right_buyers_and_sellers() -> None:
    """Industry 0 makes 10 units, buying 0.3 of industry 1's product per unit at home and 0.2
    abroad, at a home price of 2 and a foreign price of 5: 6 at home and 10 abroad."""
    domestic, imported = np.zeros((3, 3)), np.zeros((3, 3))
    domestic[1, 0], imported[1, 0] = 0.3, 0.2
    none = np.zeros(3)
    sales = io.nominal_sales(
        output=np.array([10.0, 0.0, 0.0]),
        inputs=io.Inputs(domestic, imported),
        demand=io.RealDemand(none, none, none, none),
        import_share=none,
        p=np.array([3.0, 2.0, 1.0]),
        import_price=np.array([4.0, 5.0, 1.0]),
    )
    postings = [p for p in io.post_sales(Ledger(quarter=0), sales).postings if p.paid > 0]
    assert [(p.kind, p.payee) for p in postings] == [
        ("intermediate", Sector.FIRMS),
        ("intermediate", Sector.REST_OF_WORLD),
    ]
    for posting, amount in zip(postings, (6.0, 10.0), strict=True):
        assert posting.paid == pytest.approx(amount)
        assert posting.detail is not None
        np.testing.assert_allclose(posting.detail["paid"], [amount, 0.0, 0.0])
        np.testing.assert_allclose(posting.detail["received"], [0.0, amount, 0.0])
