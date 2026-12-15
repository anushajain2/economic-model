"""Descriptions of the numbers a run records, and of the sources they end in.

Numbers produced by one engine function are described on that function. The rest, mostly
totals, are described here.
"""

from dataclasses import fields

from ripple_engine import io_model as io
from ripple_engine.adoption import occupation_saving
from ripple_engine.conventions import Unit
from ripple_engine.trace import (
    Graph,
    LeafKind,
    NodeTemplate,
    build_graph,
    leaf,
    parameter_leaf,
    template_of,
)
from ripple_engine.types import Registry, Snapshot, array_specs

_MONEY = Unit.DOLLARS_PER_QUARTER
_HOUSEHOLDS = "assumption.stand_in.households"
_COMPANIES = "assumption.stand_in.companies"
_JOB_MARKET = "assumption.stand_in.job_market"
_FOREIGN_PRICES = "assumption.foreign_prices"
_OPENING = "assumption.opening_balances"
_DEMAND = "data.economy.final_demand"
_AI_SUPPLIERS = "assumption.ai_suppliers"
_OVERRIDES = "scenario.ai.overrides"
# Which hours AI takes on, beyond how much it could save: where it is cheaper, and whether
# only tested abilities count.
_WHERE_USED = (
    "data.exposure.ai_cost_share",
    "scenario.ai.ai_cost_scale",
    "scenario.policy.ai_usage_tax",
    "data.exposure.activity_status",
    "scenario.ai.evidence",
    "data.labour.emp",
    "data.labour.hours",
    _OVERRIDES,
)

FUNCTIONS = (
    occupation_saving,
    io.price_change,
    io.adjust_prices,
    io.import_shares,
    io.consumer_prices,
    io.household_demand,
    io.domestic_final_demand,
    io.solve_output,
)

TOTALS = (
    NodeTemplate(
        "adoption.industry.{industry}",
        "Share of {industry} companies using AI",
        Unit.FRACTION,
        "Today's share, rising along an S-curve towards the scenario's ceiling",
        r"A_i = u_i + \max(\lambda \kappa_i - u_i, 0) \, g(\tau)",
        inputs=(
            "data.exposure.adoption_today",
            "data.exposure.kappa",
            "scenario.ai.spread",
            "scenario.ai.years_to_peak",
            _OVERRIDES,
            "parameter.adoption.steepness",
            "data.labour.emp",
        ),
    ),
    NodeTemplate(
        "freed_hours.industry.{industry}",
        "Hours of work AI does in {industry}",
        Unit.HOURS_PER_QUARTER,
        "Rise in adoption, times the hours this output needs, times the share AI can save, "
        "for jobs where AI is cheaper",
        r"F_i = \sum_o \Delta A_i L_{i,o} \bar{h}_o H_o \, pass_o",
        inputs=(
            "adoption.industry.{industry}",
            "data.exposure.adoption_today",
            "output.industry.{industry}",
            "output.base_year.industry.{industry}",
            "exposure.occupation.*",
            *_WHERE_USED,
        ),
    ),
    NodeTemplate(
        "freed_hours.occupation.{occupation}",
        "Hours of work AI does for {occupation}",
        Unit.HOURS_PER_QUARTER,
        "Rise in adoption, times the hours each industry's output needs, times the share AI "
        "can save, if AI is cheaper",
        r"F_o = \sum_i \Delta A_i L_{i,o} \bar{h}_o H_o \, pass_o",
        inputs=(
            "adoption.industry.*",
            "data.exposure.adoption_today",
            "output.industry.*",
            "output.base_year.industry.*",
            "exposure.occupation.{occupation}",
            *_WHERE_USED,
        ),
    ),
    NodeTemplate(
        "ai_spending.per_output.industry.{industry}",
        "What {industry} spends on AI per dollar of output",
        Unit.FRACTION,
        "Hours AI does in each job per dollar of output, times hourly pay, times AI's cost as "
        "a share of pay",
        r"a_i = \sum_o \Delta A_i l_{i,o} \bar{h}_o H_o \, pass_o w_{i,o} \phi_o \cdot scale",
        inputs=(
            "adoption.industry.{industry}",
            "data.exposure.adoption_today",
            "output.base_year.industry.{industry}",
            "exposure.occupation.*",
            *_WHERE_USED,
            "data.labour.wage",
        ),
    ),
    NodeTemplate(
        "ai_spending.industry.{industry}",
        "What {industry} spends on AI",
        _MONEY,
        "Spending on AI per dollar of output, times output",
        r"AI_i = a_i X_i",
        inputs=("ai_spending.per_output.industry.{industry}", "output.industry.{industry}"),
    ),
    NodeTemplate(
        "ai_tax.total",
        "Total AI usage tax",
        _MONEY,
        "What companies spend on AI times the tax rate",
        inputs=("ai_spending.industry.*", "scenario.policy.ai_usage_tax"),
    ),
    NodeTemplate(
        "prices.ai",
        "Price of AI services",
        Unit.PRICE_INDEX,
        "The average price charged by the industries that supply AI, at home and abroad",
        inputs=(
            "prices.industry.*",
            "imports.share.industry.*",
            _FOREIGN_PRICES,
            _AI_SUPPLIERS,
        ),
    ),
    NodeTemplate(
        "output.base_year.industry.{industry}",
        "Output of {industry} in the base year",
        _MONEY,
        "Enough to meet base-year demand and everything industries bought from each other",
        r"X^0 = (I - A_{dom})^{-1} f^0",
        inputs=(_DEMAND, "data.economy.a_dom", "data.economy.import_share"),
    ),
    NodeTemplate(
        "employment.industry.{industry}",
        "Jobs in {industry}",
        Unit.COUNT,
        "People working in the industry last quarter, plus hires, minus people who left",
        inputs=("employment.industry.{industry}@previous", _JOB_MARKET),
        start=("data.labour.emp",),
    ),
    NodeTemplate(
        "employment.total",
        "Total jobs",
        Unit.COUNT,
        "Jobs in every industry, plus people doing gig or part-time work between jobs",
        inputs=("employment.industry.*", _JOB_MARKET),
    ),
    NodeTemplate(
        "unemployment.total",
        "People out of work and looking",
        Unit.COUNT,
        "People looking last quarter, plus those who lost jobs, minus those who found one",
        inputs=("unemployment.total@previous", _JOB_MARKET),
        start=("data.households.p_status",),
    ),
    NodeTemplate(
        "unemployment.rate",
        "Unemployment rate",
        Unit.FRACTION,
        "People looking for work divided by everyone working or looking",
        r"u = \frac{U}{U + E}",
        inputs=("unemployment.total", "employment.total"),
    ),
    NodeTemplate(
        "wages.industry.{industry}",
        "Wages paid in {industry}",
        _MONEY,
        "Each worker's pay, added up over everyone working there at the start of the quarter",
        inputs=("employment.industry.{industry}@previous", "data.households.p_wage"),
    ),
    NodeTemplate(
        "wages.total",
        "Total wages",
        _MONEY,
        "Wages paid in every industry, added up",
        inputs=("wages.industry.*",),
    ),
    NodeTemplate(
        "profits.industry.{industry}",
        "Profits in {industry}",
        _MONEY,
        "Sales, minus what the industry buys from others, wages, AI and any AI tax; before "
        "corporate tax",
        r"\Pi_i = p_i X_i - \sum_j p_j a_{ji} X_i - W_i - (1 + \tau_{AI}) AI_i",
        inputs=(
            "output.industry.{industry}",
            "prices.industry.*",
            "wages.industry.{industry}",
            "ai_spending.industry.{industry}",
            "scenario.policy.ai_usage_tax",
            "data.economy.a",
            "data.economy.a_dom",
            _FOREIGN_PRICES,
        ),
        start=("data.economy.va",),
    ),
    NodeTemplate(
        "dividends.total",
        "Total dividends",
        _MONEY,
        "Each industry's profit last quarter times the share it pays out, added up",
        inputs=("profits.industry.*@previous", "data.economy.payout"),
    ),
    NodeTemplate(
        "taxes.total",
        "Taxes paid by households",
        _MONEY,
        "Temporary rule: the same as in the base year",
        inputs=(_HOUSEHOLDS,),
    ),
    NodeTemplate(
        "income.disposable.total",
        "Household income after tax",
        _MONEY,
        "Wages plus dividends minus taxes",
        inputs=("wages.total", "dividends.total", "taxes.total"),
    ),
    NodeTemplate(
        "spending.category.{category}",
        "Household spending on {category}",
        _MONEY,
        "Temporary rule: the same as last quarter",
        inputs=("spending.category.{category}@previous", _HOUSEHOLDS),
        start=(
            "data.households.hh_housing_cost",
            "data.households.hh_committed_other",
            "data.households.hh_flexible_budget",
            "data.households.hh_budget_shares",
        ),
    ),
    NodeTemplate(
        "spending.total",
        "Total household spending",
        _MONEY,
        "Spending on every category, added up",
        inputs=("spending.category.*",),
    ),
    NodeTemplate(
        "government.purchases.total",
        "Government purchases",
        _MONEY,
        "What government bought in the base year, at this quarter's prices",
        inputs=(_DEMAND, "prices.industry.*", "imports.share.industry.*", _FOREIGN_PRICES),
    ),
    NodeTemplate(
        "investment.total",
        "Business investment",
        _MONEY,
        "Base-year investment plus any extra, at this quarter's prices",
        inputs=(
            _DEMAND,
            "prices.industry.*",
            "imports.share.industry.*",
            _FOREIGN_PRICES,
            _COMPANIES,
        ),
    ),
    NodeTemplate(
        "trade.exports.total",
        "Total exports",
        _MONEY,
        "Base-year exports at this quarter's prices",
        inputs=(_DEMAND, "prices.industry.*"),
    ),
    NodeTemplate(
        "trade.imports.total",
        "Total imports",
        _MONEY,
        "Imported inputs, plus the imported share of everything bought at home",
        inputs=(
            "output.industry.*",
            "demand.consumption.industry.*",
            "ai_spending.industry.*",
            "prices.ai",
            _AI_SUPPLIERS,
            "imports.share.industry.*",
            "data.economy.a",
            "data.economy.a_dom",
            _DEMAND,
            _FOREIGN_PRICES,
            _COMPANIES,
        ),
    ),
    NodeTemplate(
        "balances.households_savings",
        "Household savings",
        Unit.DOLLARS,
        "Savings last quarter plus income after tax, minus spending",
        inputs=(
            "balances.households_savings@previous",
            "income.disposable.total",
            "spending.total",
        ),
        start=("data.households.hh_liquid_savings",),
    ),
    NodeTemplate(
        "balances.firms",
        "Companies' money since the start",
        Unit.DOLLARS,
        "Balance last quarter plus profits, minus dividends and investment",
        inputs=(
            "balances.firms@previous",
            "profits.industry.*",
            "dividends.total",
            "investment.total",
        ),
        start=(_OPENING,),
    ),
    NodeTemplate(
        "balances.government_debt",
        "Government debt since the start",
        Unit.DOLLARS,
        "Debt last quarter plus government purchases, minus household taxes and the AI tax",
        inputs=(
            "balances.government_debt@previous",
            "government.purchases.total",
            "taxes.total",
            "ai_tax.total",
        ),
        start=(_OPENING,),
    ),
    NodeTemplate(
        "balances.rest_of_world",
        "Other countries' money since the start",
        Unit.DOLLARS,
        "Balance last quarter plus US imports, minus US exports",
        inputs=(
            "balances.rest_of_world@previous",
            "trade.imports.total",
            "trade.exports.total",
        ),
        start=(_OPENING,),
    ),
)

COMPUTED = (*(template_of(function) for function in FUNCTIONS), *TOTALS)

_DATA = {
    "economy.A": "What each industry buys from every other",
    "economy.A_dom": "What each industry buys from others at home",
    "economy.va": "Wages, profits and taxes in each industry in the base year",
    "economy.final_demand": "Who bought each industry's output in the base year",
    "economy.import_share": "Imported share of each product in the base year",
    "economy.payout": "Share of profit each industry pays out",
    "labour.emp": "Jobs by industry and occupation in the base year",
    "households.p_status": "Who is working, looking or neither in the base year",
    "households.p_wage": "Each worker's pay in the base year",
    "households.hh_housing_cost": "Each household's housing cost",
    "households.hh_committed_other": "Each household's other fixed costs",
    "households.hh_flexible_budget": "Each household's flexible spending",
    "households.hh_budget_shares": "How each household divides its spending",
    "households.hh_liquid_savings": "Each household's savings in the base year",
    "labour.hours": "Usual hours in each job",
    "labour.wage": "Pay by industry and occupation in the base year",
    "exposure.task_weight": "How each job's time is divided among its tasks",
    "exposure.task_activity": "Which kind of work each task is",
    "exposure.activity_status": "Whether each kind of work was tested, reasoned or physical",
    "exposure.limit_discount": "Physical, legal and practical limits on each task",
    "exposure.kappa": "Share of companies in each industry ready to use AI",
    "exposure.adoption_today": "Share of companies in each industry already using AI",
    "bridge.pce_to_industry": "Which industries each kind of spending goes to",
}

# Measured by Ripple's own trials of AI systems.
_TRIALS = {
    "exposure.activity_saving": "Time AI saves on each kind of work",
    "exposure.ai_cost_share": "Cost of AI per hour saved, as a share of pay",
}

_ASSUMPTIONS = (
    (_HOUSEHOLDS, "Temporary stand-in for household taxes and spending"),
    (_COMPANIES, "Temporary stand-in for how companies respond to AI"),
    (_JOB_MARKET, "Temporary stand-in for how people find and lose jobs"),
    (_FOREIGN_PRICES, "Foreign prices stay at their base-year level"),
    ("assumption.base_year_prices", "Every price index starts at the same level"),
    (_AI_SUPPLIERS, "Companies buy AI from the industries that supply it, in line with their size"),
    ("scenario.ai.evidence", "Your setting: whether untested AI abilities count"),
    ("scenario.ai.spread", "Your setting: how far AI spreads"),
    ("scenario.ai.years_to_peak", "Your setting: how many years it takes"),
    ("scenario.ai.ai_cost_scale", "Your setting: how much AI costs compared with today"),
    (_OVERRIDES, "Your setting: jobs or industries with their own AI settings"),
    ("scenario.policy.ai_usage_tax", "Your setting: tax on what companies spend on AI"),
    (_OPENING, "Balances other than household savings are counted from the start of the run"),
)


def _data_leaves() -> list[NodeTemplate]:
    """One leaf per snapshot array in use. The snapshot's metadata names its sources."""
    groups = {item.name: item.type for item in fields(Snapshot) if item.name != "meta"}
    leaves = []
    for name, label in (_DATA | _TRIALS).items():
        group, array_name = name.split(".")
        kind: LeafKind = "trial" if name in _TRIALS else "data"
        spec = array_specs(groups[group])[array_name]  # type: ignore[arg-type]
        leaves.append(leaf(f"data.{name.lower()}", label, spec.unit, kind, name))
    return leaves


def engine_graph(registry: Registry) -> Graph:
    """Every number, its inputs and its sources."""
    assumptions = [leaf(name, label, None, "assumption", name) for name, label in _ASSUMPTIONS]
    parameters = [parameter_leaf(entry) for entry in registry.root]
    return build_graph([*COMPUTED, *_data_leaves(), *assumptions, *parameters])
