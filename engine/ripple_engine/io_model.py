"""Input-output model: prices along supply chains, output from demand, and workers needed.

Quantities are in base-year dollars a quarter and prices are indices with base 1, so nominal
value = price x quantity. Input tables are supplier x buyer, per unit of the buyer's output.
Dimension letters: I industries, O occupations, K spending categories.
"""

from dataclasses import dataclass

import numpy as np

from ripple_engine.accounts import Ledger, post
from ripple_engine.conventions import LOWEST_PLAUSIBLE_PRICE, FloatArray, Sector, Unit
from ripple_engine.trace import traced
from ripple_engine.types import ArrayBundle, BoolArray, array, by_cell


class ImplausiblePriceError(Exception):
    """A target price so low that it must come from a bug."""


@dataclass(frozen=True, eq=False)
class Inputs(ArrayBundle):
    """What each industry buys per unit of its own output, from home and from abroad."""

    domestic: FloatArray = array("I", "I", unit=Unit.FRACTION)
    imported: FloatArray = array("I", "I", unit=Unit.FRACTION)


@dataclass(frozen=True, eq=False)
class RealDemand(ArrayBundle):
    """Final demand in base-year dollars, by supplying industry and use.

    The first three include imports. Investment includes the change in inventories.
    """

    consumption: FloatArray = array("I", unit=Unit.DOLLARS_PER_QUARTER)
    government: FloatArray = array("I", unit=Unit.DOLLARS_PER_QUARTER)
    investment: FloatArray = array("I", unit=Unit.DOLLARS_PER_QUARTER)
    exports: FloatArray = array("I", unit=Unit.DOLLARS_PER_QUARTER)


@dataclass(frozen=True, eq=False)
class Sales(ArrayBundle):
    """Sales in current dollars by supplying industry; intermediate sales also by buyer."""

    intermediate: FloatArray = array("I", "I", unit=Unit.DOLLARS_PER_QUARTER)
    intermediate_imported: FloatArray = array("I", "I", unit=Unit.DOLLARS_PER_QUARTER)
    consumption: FloatArray = array("I", unit=Unit.DOLLARS_PER_QUARTER)
    consumption_imported: FloatArray = array("I", unit=Unit.DOLLARS_PER_QUARTER)
    government: FloatArray = array("I", unit=Unit.DOLLARS_PER_QUARTER)
    government_imported: FloatArray = array("I", unit=Unit.DOLLARS_PER_QUARTER)
    investment: FloatArray = array("I", unit=Unit.DOLLARS_PER_QUARTER)
    investment_imported: FloatArray = array("I", unit=Unit.DOLLARS_PER_QUARTER)
    exports: FloatArray = array("I", unit=Unit.DOLLARS_PER_QUARTER)


# --- prices ---


def leontief_inverse(A_dom: FloatArray) -> FloatArray:
    """L = (I - A_dom)^-1, output needed per unit of final demand, [I, I].

    A_dom: domestic inputs per unit of output. Recompute it whenever A_dom changes at all.
    """
    identity = np.eye(A_dom.shape[0])
    return np.linalg.solve(identity - A_dom, identity)


@traced(
    "prices.target_change.industry.{industry}",
    label="Change in where {industry} prices are heading",
    unit=Unit.PRICE_INDEX,
    formula_words="The industry's own cost change, plus the cost changes of all its suppliers",
    formula_tex=r"\Delta p^* = (I - A_{dom}^\top)^{-1} \Delta v",
    inputs=("data.economy.a_dom", "price_cut_share.industry.*"),
)
def price_change(A_dom: FloatArray, unit_cost_change: FloatArray) -> FloatArray:
    """Delta p* = (I - A_dom^T)^-1 Delta v, change in target prices from base, [I].

    A_dom: domestic inputs per unit of output, without AI purchases: their cost is already in
    the unit cost change. Imported inputs are left out because foreign prices don't follow US
    costs. unit_cost_change: change in own cost per unit of output, in base-price dollars.
    Invariants: no cost change gives no price change; a cost cut never raises a price.
    """
    return np.linalg.solve(np.eye(A_dom.shape[0]) - A_dom.T, unit_cost_change)


@traced(
    "prices.industry.{industry}",
    label="Price of {industry} output",
    unit=Unit.PRICE_INDEX,
    formula_words="Last quarter's price, moved part of the way to where it is heading",
    formula_tex=r"p_t = p_{t-1} + \lambda (p^*_t - p_{t-1})",
    inputs=(
        "prices.industry.{industry}@previous",
        "prices.target_change.industry.{industry}",
        "parameter.prices.adjustment_speed",
    ),
    start=("assumption.base_year_prices",),
)
def adjust_prices(previous: FloatArray, target: FloatArray, speed: float) -> FloatArray:
    """p = p_previous + speed x (p_target - p_previous), price indices, [I].

    speed: share of the gap closed each quarter, 0 to 1.
    """
    if not 0 <= speed <= 1:
        raise ValueError(f"price speed must be between 0 and 1, got {speed}")
    if not (target >= LOWEST_PLAUSIBLE_PRICE).all():
        worst = int(np.argmin(target))
        raise ImplausiblePriceError(f"industry {worst} has a target price of {target[worst]}")
    return previous + speed * (target - previous)


@traced(
    "imports.share.industry.{industry}",
    label="Imported share of {industry} products",
    unit=Unit.FRACTION,
    formula_words="The base-year share, higher when home prices rise against foreign ones",
    formula_tex=r"m_i = \min(m^0_i (p_i / p^{imp}_i)^{\varepsilon}, 1)",
    inputs=(
        "data.economy.import_share",
        "prices.industry.{industry}",
        "assumption.foreign_prices",
        "parameter.imports.price_response",
    ),
)
def import_shares(
    base_share: FloatArray, p: FloatArray, import_price: FloatArray, response: float
) -> FloatArray:
    """m = min(m0 x (p / p_import)^response, 1), imported share of demand at home, [I].

    base_share: share in the base year, when both prices are 1. response: percent rise in the
    share when the home price rises 1% against the foreign price.
    Rule: buyers can't import more than they buy, so the share stops at 1.
    """
    return np.minimum(base_share * (p / import_price) ** response, 1.0)


@traced(
    "prices.category.{category}",
    label="Price of {category}",
    unit=Unit.PRICE_INDEX,
    formula_words="The average price of the home and foreign products it is made up of",
    formula_tex=r"p_k = \sum_i b_{ki} [(1 - m_i) p_i + m_i p^{imp}_i]",
    inputs=(
        "data.bridge.pce_to_industry",
        "prices.industry.*",
        "imports.share.industry.*",
        "assumption.foreign_prices",
    ),
    start=("assumption.base_year_prices",),
)
def consumer_prices(
    p: FloatArray, pce_to_industry: FloatArray, import_share: FloatArray, import_price: FloatArray
) -> FloatArray:
    """p_k = sum_i b_ki [(1 - m_i) p_i + m_i p_import_i], price index by category, [K].

    pce_to_industry: b, share of each category bought from each industry, rows sum to 1.
    import_share: this quarter's m. Invariant: spending at these prices equals what home and
    foreign sellers receive.
    """
    return pce_to_industry @ ((1 - import_share) * p + import_share * import_price)


# --- demand and output ---


@traced(
    "demand.consumption.industry.{industry}",
    label="How much households buy from {industry}",
    unit=Unit.DOLLARS_PER_QUARTER,
    formula_words="Spending on each category divided by its price, shared among industries",
    formula_tex=r"c_i = \sum_k b_{ki} S_k / p_k",
    inputs=("spending.category.*", "prices.category.*", "data.bridge.pce_to_industry"),
)
def household_demand(
    spending: FloatArray, p_k: FloatArray, pce_to_industry: FloatArray
) -> FloatArray:
    """c_i = sum_k b_ki x spending_k / p_k, household demand in base-year dollars, [I].

    spending: weighted national dollars by category, [K]. p_k: consumer prices, [K].
    """
    return (spending / p_k) @ pce_to_industry


@traced(
    "demand.home.industry.{industry}",
    label="Final demand for {industry} products made at home",
    unit=Unit.DOLLARS_PER_QUARTER,
    formula_words="What households, government and investors buy, less imports, plus exports",
    formula_tex=r"f_i = (1 - m_i)(c_i + g_i + v_i) + e_i",
    inputs=(
        "demand.consumption.industry.{industry}",
        "data.economy.final_demand",
        "imports.share.industry.{industry}",
        "investment.ai.industry.*",
        "scenario.policy.corporate_tax",
        "data.economy.corporate_share",
        "data.economy.state_corporate_tax",
        "data.policies.company",
        "data.economy.va",
        "parameter.tax.corporate_rate",
    ),
)
def domestic_final_demand(demand: RealDemand, import_share: FloatArray) -> FloatArray:
    """f_dom = (1 - m) x (consumption + government + investment) + exports, [I].

    Base-year dollars. Exports are made at home, so the import share doesn't apply to them.
    """
    at_home = demand.consumption + demand.government + demand.investment
    return (1 - import_share) * at_home + demand.exports


@traced(
    "output.industry.{industry}",
    label="Output of {industry}",
    unit=Unit.DOLLARS_PER_QUARTER,
    formula_words="Enough to meet final demand and everything industries buy, AI included",
    formula_tex=r"X = (I - A_{dom})^{-1} f",
    inputs=(
        "demand.home.industry.*",
        "data.economy.a_dom",
        "ai_spending.per_output.industry.*",
        "prices.ai",
        "imports.share.industry.*",
        "assumption.ai_suppliers",
    ),
    start=("data.economy.final_demand", "data.economy.a_dom", "data.economy.import_share"),
)
def solve_output(L: FloatArray, f_dom: FloatArray) -> FloatArray:
    """X = L f_dom, output in base-year dollars, [I].

    Invariant: output equals sales to other industries plus domestic final demand.
    """
    return L @ f_dom


# --- labour ---


def labour_coefficients(
    base: FloatArray,
    H: FloatArray,
    adoption_change: FloatArray,
    share_cut: FloatArray,
    passes: BoolArray,
) -> FloatArray:
    """l = l0 x [1 - H_o x dA_i x (rho_L + rho_F)_i x pass_o], workers per unit of output, [I, O].

    H: share of an occupation's hours AI saves, [O]. adoption_change: rise in adoption since
    the base year, [I] or [I, O]. share_cut: share of freed hours ended by layoffs or hiring
    freezes, [I]. passes: whether AI is cheaper than the wage, [O]. Redeployed hours don't cut
    jobs.
    """
    return base * (1 - by_cell(adoption_change) * by_cell(share_cut) * H * passes)


def labour_needed(per_unit: FloatArray, output: FloatArray) -> FloatArray:
    """L* = l x X, workers needed, [I, O]."""
    return per_unit * output[:, None]


def staff_needed(
    per_unit: FloatArray, per_unit_redeployed: FloatArray, output: FloatArray, normal: FloatArray
) -> FloatArray:
    """max(l x min(X, X0), l_all x X), workers needed, [I, O].

    per_unit: l, workers per unit of output with redeployed people kept on, [I, O].
    per_unit_redeployed: l_all, the same if every freed hour goes into output. normal: X0,
    base-year output, [I]. Redeployed people meet demand above normal before anyone new is hired.
    Invariants: at or below normal output it equals l x X; more output never needs fewer people.
    """
    kept = labour_needed(per_unit, np.minimum(output, normal))
    return np.maximum(kept, labour_needed(per_unit_redeployed, output))


def demand_gap(needed: FloatArray, employed: FloatArray) -> tuple[FloatArray, FloatArray]:
    """(max(employed - needed, 0), max(needed - employed, 0)): layoffs and openings, [I, O].

    In workers, after this quarter's AI layoffs. Openings that replace people who quit, and
    frozen positions, aren't included: the job market adds those once.
    """
    return np.maximum(employed - needed, 0), np.maximum(needed - employed, 0)


def demand_layoffs(employed: FloatArray, needed: FloatArray, before: FloatArray) -> FloatArray:
    """min(max(employed - needed, 0), max(needed before - needed, 0)), people let go, [I, O].

    Only a fall in the staff needed costs jobs. Anyone hired beyond need is let go as others
    leave: hiring whole survey records can overshoot a small group of jobs.
    """
    return np.minimum(demand_gap(needed, employed)[0], np.maximum(before - needed, 0))


# --- AI purchases ---


def ai_supplier_mix(is_supplier: BoolArray, base_output: FloatArray) -> FloatArray:
    """Share of AI purchases going to each supplying industry, by base-year output, [I]."""
    supplied: FloatArray = base_output * is_supplier
    total = float(supplied.sum())
    if not total > 0:
        raise ValueError("no industry supplies AI")
    return supplied / total


def ai_price(
    supplier_mix: FloatArray, import_share: FloatArray, p: FloatArray, import_price: FloatArray
) -> float:
    """p_AI = sum_i mix_i [(1 - m_i) p_i + m_i p_import_i], price index of AI purchases."""
    return float(supplier_mix @ ((1 - import_share) * p + import_share * import_price))


def with_ai_inputs(
    inputs: Inputs, ai_per_output: FloatArray, supplier_mix: FloatArray, import_share: FloatArray
) -> Inputs:
    """Add AI purchases to what industries buy, split between home and abroad.

    domestic_ij += mix_i (1 - m_i) a_j;  imported_ij += mix_i m_i a_j.
    ai_per_output: a, AI bought per unit of the buyer's output, base-year dollars, [I].
    Use the result for output and payments, never for `price_change`.
    """
    return Inputs(
        domestic=inputs.domestic + np.outer(supplier_mix * (1 - import_share), ai_per_output),
        imported=inputs.imported + np.outer(supplier_mix * import_share, ai_per_output),
    )


# --- payments ---


def nominal_sales(
    output: FloatArray,
    inputs: Inputs,
    demand: RealDemand,
    import_share: FloatArray,
    p: FloatArray,
    import_price: FloatArray,
) -> Sales:
    """Sales in current dollars = quantity x the seller's price, at home and abroad.

    Invariant: an industry's home sales plus exports equal p x output.
    """
    home = (1 - import_share) * p
    foreign = import_share * import_price
    return Sales(
        intermediate=inputs.domestic * output * p[:, None],
        intermediate_imported=inputs.imported * output * import_price[:, None],
        consumption=demand.consumption * home,
        consumption_imported=demand.consumption * foreign,
        government=demand.government * home,
        government_imported=demand.government * foreign,
        investment=demand.investment * home,
        investment_imported=demand.investment * foreign,
        exports=demand.exports * p,
    )


def post_sales(ledger: Ledger, sales: Sales) -> Ledger:
    """Post every sale, with breakdowns by selling industry and, for inputs, by buyer."""
    firms, abroad = Sector.FIRMS, Sector.REST_OF_WORLD
    for payee, flows in (
        (firms, sales.intermediate),
        (abroad, sales.intermediate_imported),
    ):
        sides = {"paid": flows.sum(axis=0), "received": flows.sum(axis=1)}
        ledger = post(ledger, "intermediate", firms, payee, float(flows.sum()), sides)
    for kind, payer, payee, sold in (
        ("consumption", Sector.HOUSEHOLDS, firms, sales.consumption),
        ("consumption", Sector.HOUSEHOLDS, abroad, sales.consumption_imported),
        ("government_purchases", Sector.GOVERNMENT, firms, sales.government),
        ("government_purchases", Sector.GOVERNMENT, abroad, sales.government_imported),
        ("investment", firms, firms, sales.investment),
        ("investment", firms, abroad, sales.investment_imported),
        ("exports", abroad, firms, sales.exports),
    ):
        ledger = post(ledger, kind, payer, payee, float(sold.sum()), {"received": sold})
    return ledger
