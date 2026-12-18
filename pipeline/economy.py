"""Build the base-year economy from make, use and import tables.

The published tables list goods and services by buyer. Each industry is taken to supply every
commodity in the share of it that it makes, which turns them into industry-by-industry tables
and leaves every total as it was.
"""

import itertools
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
from ripple_engine.conventions import (
    QUARTERS_PER_YEAR,
    FinalDemand,
    FloatArray,
    ValueAdded,
)
from ripple_engine.types import EconomyArrays

from pipeline.crosswalks.industries import GOVERNMENT, INDUSTRIES

# Published columns of final demand, by the first letters of their codes.
FINAL_USES = {
    "F010": FinalDemand.CONSUMPTION,
    "F02": FinalDemand.INVESTMENT,
    "F030": FinalDemand.INVENTORIES,
    "F040": FinalDemand.EXPORTS,
    "F050": FinalDemand.IMPORTS,
    "F06": FinalDemand.GOVERNMENT,
    "F07": FinalDemand.GOVERNMENT,
    "F10": FinalDemand.GOVERNMENT,
}
BALANCE_TOLERANCE = 1e-4  # share of an industry's output
# Dollars a quarter. Each published cell is rounded to a million a year, so a total of about
# 80 of them can miss by several million.
PUBLISHED_ROUNDING = 10e6 / QUARTERS_PER_YEAR

# Two rows of the tables aren't products of an industry: scrap and used goods, and goods and
# services bought abroad that nobody here makes.
RESOLD, ABROAD = "Used", "Other"
EQUIPMENT, EXPORTS = "F02E", "F040"

# National accounts series, and a word each published label must contain. The word guards
# against a code that has come to mean something else.
NATIONAL = {
    "gdp": ("A191RC", "gross domestic product"),
    "compensation": ("A4002C", "compensation of employees"),
    "wages": ("A4102C", "wages and salaries"),
    "spending": ("DPCERC", "personal consumption"),
    # What owners are paid (tables 7.10 and 7.14).
    "net_dividends": ("A449RC", "dividends"),  # of companies here, less what they receive
    "dividends_abroad": ("B3376C", "dividends"),  # received by the rest of the world
    "personal_dividends": ("B703RC", "personal dividend income"),
    "plan_dividends": ("Y379RC", "dividends received by persons"),  # by their retirement plans
    "direct_dividends": ("B1447C", "persons"),  # all others
    "proprietors_income": ("A041RC", "proprietors"),
    "business_tax_returns": ("B1200C", "net profit"),  # of the same businesses
    # What people draw from savings and put into plans (tables 7.9, 7.11 and 7.20).
    "interest": ("B1138C", "persons"),  # paid in cash
    "rent": ("W155RC", "rental income"),  # of homes and land that people let
    "plans_own": ("Y208RC", "household contributions"),
    "plans_employer": ("Y203RC", "employer contributions"),
    # Benefits (table 3.12).
    "social_benefits": ("A063RC", "social benefits"),
    "social_security": ("W823RC", "social security"),
    "medicare": ("W824RC", "medicare"),
    "medicaid": ("W729RC", "medicaid"),
    "unemployment_benefits": ("W825RC", "unemployment"),
    "tax_credits": ("W811RC", "tax credits"),
    "snap": ("TRP600", "nutrition assistance"),
    "ssi": ("TRP700", "supplemental security income"),
    "state_ssi": ("B1599C", "supplemental security income"),
    "family_aid": ("B1598C", "family assistance"),
    "general_aid": ("B1600C", "general assistance"),
    "energy_aid": ("B1601C", "energy assistance"),
    # Health care that isn't in the benefits (tables 6.11D and 2.4.5).
    "free_banking": ("DIMPRC", "without payment"),
    "employer_care": ("B4930C", "group health insurance"),
    "medicines": ("DMPARC", "medical products"),  # and equipment
    # Income tax (tables 3.2 and 3.3).
    "federal_tax": ("A074RC", "personal current taxes"),
    "state_tax": ("W071RC", "personal current taxes"),
    # Corporate income tax paid to governments here (tables 3.2 and 3.3).
    "federal_corporate_tax": ("B075RC", "corporations"),
    "state_corporate_tax": ("B102RC", "corporations"),
}

# Corporate income tax by the industry of the company (table 6.18D), a word each published label
# must contain, and the industries each line covers.
CORPORATE_TAX: dict[str, tuple[str, tuple[str, ...]]] = {
    "N3103C": ("agriculture", ("111CA", "113FF")),
    "N3106C": ("mining", ("211", "212", "213")),
    "N3110C": ("utilities", ("22",)),
    "N3111C": ("construction", ("23",)),
    "N3113C": (
        "durable",
        ("321", "327", "331", "332", "333", "334", "335", "3361MV", "3364OT", "337", "339"),
    ),
    "N3125C": ("nondurable", ("311FT", "313TT", "315AL", "322", "323", "324", "325", "326")),
    "N3134C": ("wholesale", ("42",)),
    "N3137C": ("retail", ("441", "445", "452", "4A0")),
    "N3138C": ("transportation", ("481", "482", "483", "484", "485", "486", "487OS", "493")),
    "N3147C": ("information", ("511", "512", "513", "514")),
    "N3191C": ("finance", ("521CI", "523", "524", "525")),
    "N3158C": ("real estate", ("ORE", "532RL")),
    "N3161C": ("professional", ("5411", "5415", "5412OP")),
    "N3168C": ("administrative", ("561", "562")),
    "N3171C": ("educational", ("61",)),
    "N3172C": ("health", ("621", "622", "623", "624")),
    "N3177C": ("arts", ("711AS", "713")),
    "N3180C": ("accommodation", ("721", "722")),
    "N3183C": ("other services", ("81",)),
}
# Holding companies own companies in every industry, so their tax is spread over all of them.
HOLDING_COMPANIES = ("N3165C", "management", ("55",))


# National accounts series of everything employers spend on their workers, and of the wages and
# salaries in it, by industry (tables 6.2D and 6.3D). Where the accounts don't separate two
# industries, such as defence and other federal staff, both use the same pair.
_WAGES = {
    "113FF": "006", "211": "008", "212": "009", "213": "010", "22": "011", "23": "012",
    "321": "015", "327": "016", "331": "017", "332": "018", "333": "019", "334": "020",
    "335": "021", "3361MV": "022", "3364OT": "023", "337": "024", "339": "025", "311FT": "027",
    "313TT": "029", "315AL": "030", "322": "032", "323": "033", "324": "034", "325": "035",
    "326": "036", "42": "037", "441": "041", "445": "042", "452": "043", "4A0": "044",
    "481": "046", "482": "047", "483": "048", "484": "049", "485": "050", "486": "051",
    "487OS": "052", "493": "053", "511": "055", "512": "056", "513": "057", "514": "058",
    "521CI": "060", "523": "061", "524": "062", "525": "063", "HS": "065", "ORE": "065",
    "532RL": "066", "5411": "068", "5415": "069", "5412OP": "070", "55": "071", "561": "073",
    "562": "074", "61": "075", "621": "077", "622": "078", "623": "079", "624": "080",
    "711AS": "082", "713": "083", "721": "085", "722": "086", "81": "087", "111CA": "005",
}  # fmt: skip
WAGE_SERIES = {code: (f"N4{n}C", f"N4{int(n) + 100}C") for code, n in _WAGES.items()} | {
    "GFGD": ("B568RC", "A4178C"),
    "GFGN": ("B568RC", "A4178C"),
    "GFE": ("A4081C", "B4181C"),
    "GSLG": ("B251RC", "A4183C"),
    "GSLE": ("B4086C", "B4186C"),
}


class EconomyError(ValueError):
    """The published tables don't fit together."""


@dataclass(frozen=True, eq=False)
class Economy:
    """Industry tables in dollars a quarter. Rows are suppliers and columns are buyers."""

    industries: tuple[str, ...]
    flows: FloatArray  # [I, I]
    imported: FloatArray  # the part of flows that comes from abroad, [I, I]
    va: FloatArray  # [I, value added]
    final_demand: FloatArray  # [I, final demand]
    output: FloatArray  # [I]
    commodity_shares: pd.DataFrame  # industry x commodity

    def check(self, rounding: float = 0.0) -> None:
        """Every industry sells what it makes, spends what it earns, and GDP agrees both ways.

        rounding: dollars a quarter by which a total may miss in any case.
        """
        allowed = np.maximum(BALANCE_TOLERANCE * self.output, rounding)
        sold = self.flows.sum(axis=1) + self.final_demand.sum(axis=1)
        spent = self.flows.sum(axis=0) + self.va.sum(axis=1)
        for name, total in (("sales", sold), ("costs", spent)):
            gap = np.abs(total - self.output)
            if (gap > allowed).any():
                worst = int((gap / allowed).argmax())
                missed = gap[worst] / self.output[worst]
                raise EconomyError(f"{self.industries[worst]}: {name} miss output by {missed:.2%}")
        both = self.va.sum(), self.final_demand.sum()
        if abs(both[0] - both[1]) > max(BALANCE_TOLERANCE * both[0], rounding):
            raise EconomyError(f"value added is {both[0]:,.0f} but final demand is {both[1]:,.0f}")
        if (self.imported > self.flows + 1).any() or (self.imported < -1).any():
            raise EconomyError("an industry imports more of an input than it uses")


def build_economy(
    tables: dict[str, pd.DataFrame],
    industries: Sequence[str] = tuple(INDUSTRIES),
    rounding: float = 0.0,
) -> Economy:
    """Industry-by-industry tables in a fixed order of industries.

    rounding: how far the tables' totals may miss, in dollars a quarter.
    """
    names = list(industries)
    make = _wide(tables["io_make"], "industry", "commodity")
    if unknown := sorted(set(make.index) ^ set(names)):
        raise EconomyError(f"industries don't match: {', '.join(unknown)}")
    use = _wide(tables["io_use"], "commodity", "buyer")
    imports = _wide(tables["io_imports"], "commodity", "buyer")
    commodities = sorted(set(make.columns) | set(use.index))
    make = make.reindex(index=names, columns=commodities, fill_value=0.0)
    use = use.reindex(index=commodities, fill_value=0.0)
    imports = imports.reindex(index=commodities, fill_value=0.0)

    made = make.sum(axis=0)
    shares = make.divide(made.where(made > 0, 1.0), axis=1)
    # What little of the two special rows is made here goes to the industries that make it. The
    # rest is resold or bought abroad, and adds up to nothing.
    own = pd.DataFrame(0.0, index=[RESOLD, ABROAD], columns=use.columns)
    for commodity, sold_to in ((RESOLD, names), (ABROAD, [EXPORTS])):
        if made.get(commodity, 0.0) > 0:
            row = use.loc[commodity, sold_to]
            own.loc[commodity, sold_to] = row * made[commodity] / row.sum()
            use.loc[commodity] -= own.loc[commodity]
    makers = shares.reindex(columns=own.index, fill_value=0.0).to_numpy()
    home_made = (made > 0) & (made.index != ABROAD)
    # Goods nobody here makes are bought abroad. They join the products of the industries whose
    # other products are imported most. Their imports already offset them in final demand.
    bought = imports.loc[home_made, names].sum(axis=1)
    mix = shares.loc[:, home_made] @ bought
    if (~home_made).any():
        if mix.sum() <= 0:
            mix = make.sum(axis=1)
        for commodity in made.index[~home_made]:
            shares[commodity] = mix / mix.sum()

    if RESOLD in shares:  # old equipment, mostly, so it is shared out like new equipment
        new = shares.drop(columns=RESOLD) @ use[EQUIPMENT].drop(RESOLD)
        shares[RESOLD] = new / new.sum()

    by_commodity = shares.to_numpy()
    flows = by_commodity @ use[names].to_numpy() + makers @ own[names].to_numpy()
    foreign = imports[names].where(home_made, use[names])
    imported = by_commodity @ foreign.to_numpy()
    final = np.zeros((len(names), len(FinalDemand)))
    for column in use.columns.difference(names):
        match = next((kind for start, kind in FINAL_USES.items() if column.startswith(start)), None)
        if match is None:
            raise EconomyError(f"{column} isn't a known kind of final demand")
        final[:, match] += by_commodity @ use[column].to_numpy() + makers @ own[column].to_numpy()

    added = _wide(tables["io_value_added"], "industry", "kind").reindex(names)
    va = np.zeros((len(names), len(ValueAdded)))
    for kind in (
        ValueAdded.COMPENSATION,
        ValueAdded.OPERATING_SURPLUS,
        ValueAdded.PRODUCTION_TAXES,
    ):
        va[:, kind] = added[kind.name.lower()].to_numpy()
    # A negative input is a net sale, of scrap for example. It comes out of stock, and the
    # income from it leaves value added, so every total stays as it was.
    sales = np.minimum(flows, 0.0)
    flows = flows - sales
    final[:, FinalDemand.INVENTORIES] += sales.sum(axis=1)
    va[:, ValueAdded.OTHER] += sales.sum(axis=0)
    economy = Economy(
        industries=tuple(names),
        flows=flows,
        imported=np.minimum(np.maximum(imported, 0.0), flows),
        va=va,
        final_demand=final,
        output=make.sum(axis=1).to_numpy(),
        commodity_shares=shares,
    )
    economy.check(rounding)
    return economy


def _wide(table: pd.DataFrame, rows: str, columns: str) -> pd.DataFrame:
    return table.pivot(index=rows, columns=columns, values="value").fillna(0.0).astype(float)


def settle_rounding(economy: Economy) -> Economy:
    """Put what rounding leaves over into inventories and into "other" value added, so both
    balances hold exactly."""
    final, va = economy.final_demand.copy(), economy.va.copy()
    final[:, FinalDemand.INVENTORIES] += economy.output - (
        economy.flows.sum(axis=1) + final.sum(axis=1)
    )
    va[:, ValueAdded.OTHER] += economy.output - (economy.flows.sum(axis=0) + va.sum(axis=1))
    return Economy(
        economy.industries,
        economy.flows,
        economy.imported,
        va,
        final,
        economy.output,
        economy.commodity_shares,
    )


def import_share_of_demand(economy: Economy) -> FloatArray:
    """Share of each product sold to households, government and investors that is imported.

    1 - (output - inputs sold at home - exports) / demand at home, which makes home output meet
    demand exactly.
    """
    use = economy.final_demand
    at_home = use.sum(axis=1) - use[:, FinalDemand.EXPORTS] - use[:, FinalDemand.IMPORTS]
    inputs = (economy.flows - economy.imported).sum(axis=1)
    supplied = economy.output - inputs - use[:, FinalDemand.EXPORTS]
    share = np.zeros_like(at_home)
    sells = np.abs(at_home) > 0
    share[sells] = 1 - supplied[sells] / at_home[sells]
    return share


def settle_trade(economy: Economy) -> Economy:
    """Trade as the model needs it, with every industry's total sales unchanged.

    Customs duties and home carriers are part of the published value of imports, so where they
    outweigh the imports of a service its imports are positive. They are sales by home
    industries that home demand doesn't decide, so they join exports.
    """
    final = economy.final_demand.copy()
    extra = np.maximum(final[:, FinalDemand.IMPORTS] + economy.imported.sum(axis=1), 0.0)
    final[:, FinalDemand.IMPORTS] -= extra
    final[:, FinalDemand.EXPORTS] += extra
    return shrink_exports_passed_through(replace(economy, final_demand=final))


def shrink_exports_passed_through(economy: Economy) -> Economy:
    """Take out of exports, and of imports, goods that only pass through the country.

    Some products' exports and inputs exceed what is made here. The excess was imported and
    sent on, so it is part of neither home output nor home demand.
    """
    final = economy.final_demand.copy()
    share = import_share_of_demand(economy)
    use = final
    at_home = use.sum(axis=1) - use[:, FinalDemand.EXPORTS] - use[:, FinalDemand.IMPORTS]
    excess = np.maximum(share - 1, 0) * np.maximum(at_home, 0)
    excess = np.minimum(excess, np.maximum(use[:, FinalDemand.EXPORTS], 0))
    final[:, FinalDemand.EXPORTS] -= excess
    final[:, FinalDemand.IMPORTS] += excess
    return Economy(
        economy.industries,
        economy.flows,
        economy.imported,
        economy.va,
        final,
        economy.output,
        economy.commodity_shares,
    )


def national(tables: dict[str, pd.DataFrame], name: str, year: int) -> float:
    """One of the `NATIONAL` totals, in dollars a quarter."""
    series, word = NATIONAL[name]
    return _series(tables, series, word, name.replace("_", " "), year)


def _series(tables: dict[str, pd.DataFrame], series: str, word: str, name: str, year: int) -> float:
    table = tables["national_accounts"]
    row = table[(table["series"] == series) & (table["year"] == year)]
    if len(row) != 1:
        raise EconomyError(f"the national accounts have no {series} for {year}")
    if word not in row["label"].iloc[0].lower():
        raise EconomyError(f"{series} is {row['label'].iloc[0]!r}, not {name}")
    return float(row["value"].iloc[0])


def corporate_tax_by_group(
    tables: dict[str, pd.DataFrame], industries: Sequence[str], year: int
) -> tuple[dict[tuple[str, ...], float], tuple[tuple[str, ...], float]]:
    """Corporate income tax of each group of `industries` in `CORPORATE_TAX`, and of holding
    companies with their industry. Dollars a quarter, including tax paid abroad."""
    groups = {
        tuple(code for code in members if code in industries): _series(
            tables, series, word, word, year
        )
        for series, (word, members) in CORPORATE_TAX.items()
        if set(members) & set(industries)
    }
    series, word, members = HOLDING_COMPANIES
    return groups, (members, _series(tables, series, word, "holding companies", year))


def wage_share(tables: dict[str, pd.DataFrame], industries: Sequence[str], year: int) -> FloatArray:
    """Wages and salaries as a share of everything employers spend on their workers, [I]."""
    table = tables["national_accounts"]
    value = table[table["year"] == year].set_index("series")["value"]
    missing = {one for code in industries for one in WAGE_SERIES[code]} - set(value.index)
    if missing:
        raise EconomyError(f"the national accounts have no {min(missing)} for {year}")
    pairs = [WAGE_SERIES[code] for code in industries]
    shares = np.array([value[wages] / value[pay] for pay, wages in pairs])
    if not ((shares > 0) & (shares <= 1)).all():
        raise EconomyError(f"{industries[int(shares.argmax())]}: wages are more than all pay")
    return shares


def corporate_taxes(
    economy: Economy,
    groups: Mapping[tuple[str, ...], float],
    holding: tuple[tuple[str, ...], float],
    paid: tuple[float, float],
    corporate_rate: float,
) -> tuple[FloatArray, FloatArray]:
    """Share of each industry's operating surplus taxed at the federal corporate rate, and state
    and local corporate tax per dollar of it. [I] each.

    groups: corporate tax of each group of industries; within a group, each industry pays the
    same per dollar of surplus. holding: the industry of holding companies and their tax, which
    is spread over all private industries. paid: (federal, state and local) tax actually paid;
    the groups are scaled to their sum, which leaves out tax paid abroad. Homes and government
    pay none.
    """
    surplus = np.maximum(economy.va[:, ValueAdded.OPERATING_SURPLUS], 0)
    private = ~np.isin(np.array(economy.industries), ["HS", *GOVERNMENT])
    tax = np.zeros(len(economy.industries))
    for members, amount in groups.items():
        rows = np.isin(np.array(economy.industries), members)
        base = float(surplus[rows].sum())
        if not base > 0 or amount < 0:
            raise EconomyError(f"{', '.join(members)}: tax of {amount:,.0f} has no profit to tax")
        tax[rows] += amount * surplus[rows] / base
    covered = [*itertools.chain(*groups, holding[0])]
    missing = private & ~np.isin(np.array(economy.industries), covered)
    if missing.any():
        raise EconomyError(f"{economy.industries[int(missing.argmax())]} is in no tax group")
    tax[private] += holding[1] * surplus[private] / float(surplus[private].sum())
    federal, state = paid
    tax *= (federal + state) / float(tax.sum())
    per_dollar = np.divide(tax, surplus, out=np.zeros_like(tax), where=surplus > 0)
    corporate = per_dollar * federal / (federal + state) / corporate_rate
    if (corporate > 1).any():
        worst = economy.industries[int(corporate.argmax())]
        raise EconomyError(f"{worst}: more federal corporate tax than its surplus allows")
    return corporate, per_dollar * state / (federal + state)


def payout_share(
    economy: Economy, taxed: tuple[FloatArray, FloatArray], paid_out: float, corporate_rate: float
) -> FloatArray:
    """Share of each industry's operating surplus after corporate tax that owners receive, [I].

    taxed: the two shares from `corporate_taxes`. paid_out: dividends and business owners'
    income. Homes and government have none. Elsewhere one national share applies, because the
    accounts don't split pay-outs by these industries.
    """
    surplus = np.maximum(economy.va[:, ValueAdded.OPERATING_SURPLUS], 0)
    private = ~np.isin(np.array(economy.industries), ["HS", *GOVERNMENT])
    corporate, state = taxed
    after_tax = float((surplus * (1 - corporate_rate * corporate - state))[private].sum())
    if not 0 <= paid_out <= after_tax:
        raise EconomyError(f"{paid_out:,.0f} paid to owners is more than the {after_tax:,.0f} left")
    return np.where(private, paid_out / after_tax, 0.0)


def economy_arrays(
    economy: Economy, taxed: tuple[FloatArray, FloatArray], payout: FloatArray
) -> EconomyArrays:
    """What the engine reads: inputs per dollar of output, [supplier, buyer]."""
    share = import_share_of_demand(economy)
    if ((share < -BALANCE_TOLERANCE) | (share > 1 + BALANCE_TOLERANCE)).any():
        worst = economy.industries[int(np.abs(share - 0.5).argmax())]
        raise EconomyError(f"{worst}: imports don't fit its sales at home")
    per_dollar = np.maximum(economy.flows, 0) / economy.output
    return EconomyArrays(
        A=per_dollar,
        A_dom=np.maximum(per_dollar - economy.imported / economy.output, 0),
        va=economy.va,
        final_demand=economy.final_demand,
        import_share=np.clip(share, 0, 1),
        payout=payout,
        corporate_share=taxed[0],
        state_corporate_tax=taxed[1],
    )
