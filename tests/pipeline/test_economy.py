"""The toy economy taken apart into published-style tables and put back together."""

from typing import Any

import numpy as np
import pandas as pd
import pytest
from ripple_engine.conventions import FinalDemand
from ripple_engine.io_model import leontief_inverse

from pipeline import economy as e
from pipeline.crosswalks.industries import INDUSTRIES
from tests.fixtures.toy import economy as toy
from tests.fixtures.toy.make_households import exact_output

NAMES = list(toy.INDUSTRIES)
USES = {
    "F010": toy.CONSUMPTION,
    "F02E": toy.INVESTMENT,
    "F06C": toy.GOVERNMENT,
    "F040": toy.EXPORTS,
}
X = exact_output()


def long(values: Any, rows: list[str], cols: list[str], names: tuple[str, str]) -> pd.DataFrame:
    table = pd.DataFrame(values, index=pd.Index(rows, name=names[0]), columns=cols)
    return table.reset_index().melt(names[0], var_name=names[1], value_name="value")


def tables(make: Any = None, extra_imports: float = 0.0) -> dict[str, pd.DataFrame]:
    """make: industry x commodity, every row adding to output. Goods called Other are made by
    nobody: industries buy `extra_imports` of them, and imports offset them."""
    make = np.diag(X) if make is None else make
    commodities = [f"C{i}" for i in range(make.shape[1])]
    share = make / make.sum(axis=0)
    # Find commodity flows whose industry version is the toy table.
    inverse = np.linalg.inv(share)
    use = np.vstack([inverse @ (toy.A * X), np.full(3, extra_imports)])
    final = np.vstack([inverse @ np.array(list(USES.values())).T, np.zeros(4)])
    rows = [*commodities, "Other"]
    imports = np.vstack([0.2 * use[:3], use[3:]])
    added = toy.VALUE_ADDED * X - extra_imports
    return {
        "io_make": long(make, NAMES, commodities, ("industry", "commodity")),
        "io_use": pd.concat(
            [
                long(use, rows, NAMES, ("commodity", "buyer")),
                long(final, rows, list(USES), ("commodity", "buyer")),
                long([[0.0]] * 3 + [[-3 * extra_imports]], rows, ["F050"], ("commodity", "buyer")),
            ]
        ),
        "io_imports": long(imports, rows, NAMES, ("commodity", "buyer")),
        "io_value_added": long(
            np.array([0.6 * added, 0.3 * added, 0.1 * added]).T,
            NAMES,
            ["compensation", "operating_surplus", "production_taxes"],
            ("industry", "kind"),
        ),
    }


MIXED = np.array([[170.0, 13.0, 0.0], [5.0, 300.0, 20.0], [0.0, 1.0, 400.0]])
MIXED = MIXED * (X / MIXED.sum(axis=1))[:, None]


@pytest.mark.parametrize("make", [None, MIXED], ids=["one product each", "shared products"])
def test_toy_economy_comes_back(make: Any) -> None:
    economy = e.build_economy(tables(make), NAMES)
    np.testing.assert_allclose(economy.flows / economy.output, toy.A, atol=1e-12)
    np.testing.assert_allclose(economy.output, X)
    final = economy.final_demand
    np.testing.assert_allclose(final.sum(axis=1), toy.FINAL_DEMAND)
    np.testing.assert_allclose(final[:, FinalDemand.CONSUMPTION], toy.CONSUMPTION, atol=1e-9)
    assert economy.va.sum() == pytest.approx(600)
    assert final.sum() == pytest.approx(600)
    np.testing.assert_allclose(economy.imported, 0.2 * economy.flows, atol=1e-12)


def test_goods_nobody_makes_here_are_imports() -> None:
    given = tables(extra_imports=2.0)
    other = given["io_imports"]["commodity"] == "Other"
    given["io_imports"].loc[other, "value"] = 1.5  # some came from stocks, but none was made here
    economy = e.build_economy(given, NAMES)
    assert economy.flows.sum() == pytest.approx((toy.A * X).sum() + 6)
    assert economy.imported.sum() == pytest.approx(0.2 * (toy.A * X).sum() + 6)
    assert economy.final_demand[:, FinalDemand.IMPORTS].sum() == pytest.approx(-6)
    economy.check()


def test_order_of_industries_is_kept_and_builds_repeat() -> None:
    names = NAMES[::-1]
    economy = e.build_economy(tables(), names)
    np.testing.assert_allclose(economy.output, X[::-1])
    again = e.build_economy(tables(), names)
    assert economy.flows.tobytes() == again.flows.tobytes()


def test_rounding_is_settled_exactly() -> None:
    given = tables()
    given["io_use"]["value"] = given["io_use"]["value"].round(2)
    settled = e.settle_rounding(e.build_economy(given, NAMES))
    np.testing.assert_allclose(
        settled.flows.sum(axis=1) + settled.final_demand.sum(axis=1), X, rtol=1e-14
    )
    np.testing.assert_allclose(settled.flows.sum(axis=0) + settled.va.sum(axis=1), X, rtol=1e-14)
    assert settled.va.sum() == pytest.approx(settled.final_demand.sum(), rel=1e-14)


@pytest.mark.parametrize(
    ("table", "row", "complaint"),
    [
        ("io_use", {"commodity": "C0", "buyer": "Farm", "value": 50.0}, "miss output"),
        ("io_value_added", {"industry": "Farm", "kind": "compensation", "value": 0.0}, "costs"),
        ("io_imports", {"commodity": "C0", "buyer": "Farm", "value": 1e4}, None),
        ("io_use", {"commodity": "C0", "buyer": "Z99", "value": 1.0}, "known kind"),
        ("io_make", {"industry": "Mine", "commodity": "C0", "value": 1.0}, "Mine"),
    ],
)
def test_tables_that_do_not_fit_are_errors(
    table: str, row: dict[str, Any], complaint: str | None
) -> None:
    given = tables()
    keys = [name for name in row if name != "value"]
    changed = pd.concat([given[table], pd.DataFrame([row])])
    given[table] = changed.drop_duplicates(keys, keep="last")
    if complaint is None:
        economy = e.build_economy(given, NAMES)  # capped at what the industry uses
        assert (economy.imported <= economy.flows + 1e-9).all()
        return
    with pytest.raises(e.EconomyError, match=complaint):
        e.build_economy(given, NAMES)


def test_engine_arrays_reproduce_output() -> None:
    """Imports cover 20% of inputs and some stock building, so home output still meets demand."""
    given = tables()
    flows = 0.2 * (toy.A * X).sum(axis=1) + 5  # of which 5 go into stock
    offsets = long(
        np.append(-flows, 0.0)[:, None],
        ["C0", "C1", "C2", "Other"],
        ["F050"],
        ("commodity", "buyer"),
    )
    given["io_use"] = pd.concat([given["io_use"].query("buyer != 'F050'"), offsets])
    more = long(
        np.append(flows, 0.0)[:, None],
        ["C0", "C1", "C2", "Other"],
        ["F030"],
        ("commodity", "buyer"),
    )
    given["io_use"] = pd.concat([given["io_use"], more])
    economy = e.settle_rounding(e.build_economy(given, NAMES))
    arrays = e.economy_arrays(economy, (np.zeros(3), np.zeros(3)), np.zeros(3))
    use = arrays.final_demand
    at_home = use[:, [0, 1, 2, 5]].sum(axis=1)
    demand = (1 - arrays.import_share) * at_home + use[:, FinalDemand.EXPORTS]
    np.testing.assert_allclose(leontief_inverse(arrays.A_dom) @ demand, X)
    assert (arrays.import_share > 0).all()


def test_goods_passing_through_are_taken_out_of_exports() -> None:
    economy = e.build_economy(tables(), NAMES)
    final = economy.final_demand.copy()
    final[0, FinalDemand.EXPORTS] += 200
    final[0, FinalDemand.IMPORTS] -= 200
    bent = e.Economy(**{**vars(economy), "final_demand": final})
    assert e.import_share_of_demand(bent)[0] > 1
    fixed = e.shrink_exports_passed_through(bent)
    share = e.import_share_of_demand(fixed)
    assert share[0] == pytest.approx(1.0)
    np.testing.assert_allclose(fixed.final_demand.sum(axis=1), final.sum(axis=1))


def test_corporate_tax_shares_match_the_tax_paid() -> None:
    economy = e.build_economy(tables(), NAMES)
    surplus = economy.va[:, 1]
    groups, holding = {("Farm", "Factory"): 15.0}, (("Services",), 3.0)
    # 14 of the 18 was paid here, 10.5 of it to the federal government.
    corporate, state = e.corporate_taxes(economy, groups, holding, (10.5, 3.5), 0.2)
    assert 0.2 * corporate @ surplus == pytest.approx(10.5)
    assert state @ surplus == pytest.approx(3.5)
    # Farm and Factory are one group; Services pays only its part of the holding companies' tax.
    assert corporate[0] == pytest.approx(corporate[1])
    assert state[2] == pytest.approx(3 / surplus.sum() * 3.5 / 18)
    np.testing.assert_allclose(corporate, 15 * state)
    with pytest.raises(e.EconomyError, match="Factory is in no tax group"):
        e.corporate_taxes(economy, {("Farm",): 15.0}, holding, (10.5, 3.5), 0.2)
    with pytest.raises(e.EconomyError, match="more federal corporate tax"):
        e.corporate_taxes(economy, groups, holding, (2_100.0, 7.0), 0.2)


def test_owners_get_what_the_national_accounts_say_they_were_paid() -> None:
    economy = e.build_economy(tables(), NAMES)
    surplus = economy.va[:, 1]
    taxed = (np.full(3, 0.5), np.full(3, 0.02))
    payout = e.payout_share(economy, taxed, 60.0, 0.2)
    assert payout @ (surplus * (1 - 0.2 * 0.5 - 0.02)) == pytest.approx(60)
    with pytest.raises(e.EconomyError, match="more than"):
        e.payout_share(economy, taxed, 900.0, 0.2)


def test_corporate_tax_by_group_of_industries() -> None:
    rows = [
        ("N3111C", "Construction", 2023, 5.0),
        ("N3111C", "Construction", 2022, 50.0),
        ("N3161C", "Professional, scientific, and technical services", 2023, 3.0),
        ("N3165C", "Management of companies and enterprises", 2023, 2.0),
    ]
    accounts = pd.DataFrame(rows, columns=["series", "label", "year", "value"])
    found = e.corporate_tax_by_group({"national_accounts": accounts}, ["23", "5415"], 2023)
    groups, holding = found
    assert groups == {("23",): 5.0, ("5415",): 3.0}
    assert holding == (("55",), 2.0)
    renamed = accounts.replace("Construction", "Something else")
    with pytest.raises(e.EconomyError, match="not construction"):
        e.corporate_tax_by_group({"national_accounts": renamed}, ["23"], 2023)


def test_national_totals() -> None:
    accounts = pd.DataFrame(
        {
            "series": ["A191RC", "A191RC", "A063RC"],
            "label": ["Gross domestic product", "Gross domestic product", "Something else"],
            "year": [2022, 2023, 2023],
            "value": [1.0, 2.0, 3.0],
        }
    )
    tables_ = {"national_accounts": accounts}
    assert e.national(tables_, "gdp", 2023) == 2.0
    with pytest.raises(e.EconomyError, match="no DPCERC"):
        e.national(tables_, "spending", 2023)
    with pytest.raises(e.EconomyError, match="'Something else', not social benefits"):
        e.national(tables_, "social_benefits", 2023)


def test_wages_are_the_published_part_of_pay() -> None:
    """Every industry has a pair of series, and those of homes and real estate are the same."""
    assert set(e.WAGE_SERIES) == set(INDUSTRIES)
    rows = [("N4012C", 200.0), ("N4112C", 170.0), ("N4065C", 50.0), ("N4165C", 45.0)]
    accounts = pd.DataFrame(rows, columns=["series", "value"]).assign(year=2023, label="")
    tables = {"national_accounts": accounts}
    assert e.wage_share(tables, ["23", "HS", "ORE"], 2023).tolist() == [0.85, 0.9, 0.9]
    with pytest.raises(e.EconomyError, match="have no N40"):
        e.wage_share(tables, ["23", "22"], 2023)
    accounts["value"] = accounts["value"].iloc[::-1].to_numpy()
    with pytest.raises(e.EconomyError, match="more than all pay"):
        e.wage_share(tables, ["23", "ORE"], 2023)


def test_net_sales_of_scrap_come_out_of_stock() -> None:
    """An industry that sells more of something than it uses has a negative input. It is a sale."""
    given = tables()
    use = given["io_use"]
    cell = (use["commodity"] == "C0") & (use["buyer"] == "Services")
    before = float(use.loc[cell, "value"].iloc[0])
    moved = before + 3.0  # Services goes from using C0 to selling 3 of it
    use.loc[cell, "value"] -= moved
    use.loc[(use["commodity"] == "C0") & (use["buyer"] == "F010"), "value"] += moved
    added = given["io_value_added"]
    pay = (added["industry"] == "Services") & (added["kind"] == "compensation")
    added.loc[pay, "value"] += moved
    given["io_imports"].loc[
        (given["io_imports"]["commodity"] == "C0") & (given["io_imports"]["buyer"] == "Services"),
        "value",
    ] = 0.0
    economy = e.build_economy(given, NAMES)
    farm, services = NAMES.index("Farm"), NAMES.index("Services")
    assert economy.flows[farm, services] == 0
    assert economy.final_demand[farm, FinalDemand.INVENTORIES] == pytest.approx(-3)
    sold = economy.flows.sum(axis=1) + economy.final_demand.sum(axis=1)
    spent = economy.flows.sum(axis=0) + economy.va.sum(axis=1)
    np.testing.assert_allclose(sold, X)
    np.testing.assert_allclose(spent, X)


def test_totals_may_miss_by_the_published_rounding_and_no_more() -> None:
    given = tables()
    added = given["io_value_added"]
    added.loc[0, "value"] += 2.0
    with pytest.raises(e.EconomyError, match="miss output"):
        e.build_economy(given, NAMES)
    with pytest.raises(e.EconomyError, match="miss output"):
        e.build_economy(given, NAMES, rounding=1.9)
    e.build_economy(given, NAMES, rounding=2.1)


def test_resold_goods_count_as_equipment_and_not_as_scrap_makers_products() -> None:
    """Farm makes 2 of scrap, which Factory buys. Investors also sell 10 of old equipment: 7 to
    households and 3 to Factory. Only the scrap is Farm's."""
    plain, given = e.build_economy(tables(), NAMES), tables()
    given["io_make"] = pd.concat(
        [
            given["io_make"],
            pd.DataFrame({"industry": ["Farm"], "commodity": [e.RESOLD], "value": [2.0]}),
        ]
    )
    resold = {"Factory": 5.0, "F010": 7.0, "F02E": -10.0}
    given["io_use"] = pd.concat(
        [
            given["io_use"],
            pd.DataFrame({"commodity": e.RESOLD, "buyer": list(resold), "value": resold.values()}),
        ]
    )
    added = given["io_value_added"]
    for industry, more in (("Farm", 2.0), ("Factory", -5.0)):
        cell = (added["industry"] == industry) & (added["kind"] == "compensation")
        added.loc[cell, "value"] += more
    found = e.build_economy(given, NAMES)
    farm, factory = NAMES.index("Farm"), NAMES.index("Factory")
    equipment = np.array(toy.INVESTMENT) / np.sum(toy.INVESTMENT)
    scrap = np.zeros((3, 3))
    scrap[farm, factory] = 2.0
    np.testing.assert_allclose(found.output - plain.output, [2.0, 0, 0], atol=1e-9)
    np.testing.assert_allclose(
        found.flows - plain.flows, scrap + np.outer(equipment, np.eye(3)[factory] * 3), atol=1e-9
    )
    change = found.final_demand - plain.final_demand
    np.testing.assert_allclose(change[:, FinalDemand.CONSUMPTION], 7 * equipment, atol=1e-9)
    np.testing.assert_allclose(change[:, FinalDemand.INVESTMENT], -10 * equipment, atol=1e-9)
    np.testing.assert_allclose(found.commodity_shares[e.RESOLD], equipment)


def test_a_little_home_made_does_not_make_foreign_goods_home_made() -> None:
    """Government makes 1 of the row for goods bought abroad, an accounting entry."""
    plain, given = e.build_economy(tables(extra_imports=2.0), NAMES), tables(extra_imports=2.0)
    given["io_make"] = pd.concat(
        [
            given["io_make"],
            pd.DataFrame({"industry": ["Services"], "commodity": [e.ABROAD], "value": [1.0]}),
        ]
    )
    given["io_use"] = pd.concat(
        [
            given["io_use"][
                ~((given["io_use"]["commodity"] == e.ABROAD) & (given["io_use"]["buyer"] == "F040"))
            ],
            pd.DataFrame({"commodity": [e.ABROAD], "buyer": ["F040"], "value": [1.0]}),
        ]
    )
    added = given["io_value_added"]
    cell = (added["industry"] == "Services") & (added["kind"] == "compensation")
    added.loc[cell, "value"] += 1.0
    found = e.build_economy(given, NAMES)
    np.testing.assert_allclose(found.flows, plain.flows, atol=1e-9)
    np.testing.assert_allclose(found.imported, plain.imported, atol=1e-9)
    services = NAMES.index("Services")
    assert found.final_demand[services, FinalDemand.EXPORTS] == pytest.approx(
        plain.final_demand[services, FinalDemand.EXPORTS] + 1
    )


def test_home_services_on_imports_are_sold_like_exports() -> None:
    """Carriers and customs duties add to the value of imports, so their imports are positive."""
    economy = e.settle_rounding(e.build_economy(tables(), NAMES))
    final = economy.final_demand.copy()
    final[0, FinalDemand.IMPORTS] += 30.0
    final[0, FinalDemand.CONSUMPTION] -= 30.0
    bent = e.Economy(**{**vars(economy), "final_demand": final})
    assert e.import_share_of_demand(bent)[0] < 0
    fixed = e.settle_trade(bent)
    assert e.import_share_of_demand(fixed)[0] == pytest.approx(0, abs=1e-12)
    np.testing.assert_allclose(fixed.final_demand.sum(axis=1), final.sum(axis=1))
    kept = [FinalDemand.CONSUMPTION, FinalDemand.INVESTMENT, FinalDemand.GOVERNMENT]
    np.testing.assert_allclose(fixed.final_demand[:, kept], final[:, kept])
    both = [FinalDemand.EXPORTS, FinalDemand.IMPORTS]
    np.testing.assert_allclose(fixed.final_demand[:, both].sum(), final[:, both].sum())
