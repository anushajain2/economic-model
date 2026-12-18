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

_COMPANY_POLICY = ("data.policies.company", "scenario.companies")
_NEWLY_FREED = (
    "adoption.industry.{industry}",
    "adoption.industry.{industry}@previous",
    "output.industry.{industry}@previous",
    "output.base_year.industry.{industry}",
    "exposure.occupation.*",
    *_WHERE_USED,
    "data.households.p_status",
    "data.households.hh_weight",
    *_COMPANY_POLICY,
)
_CORPORATE_RATE = ("parameter.tax.corporate_rate", "scenario.policy.corporate_tax")
# Higher corporate tax lowers investment in line with each industry's policy.
_INVESTMENT_TAX = (
    *_CORPORATE_RATE,
    "data.economy.corporate_share",
    "data.economy.state_corporate_tax",
    "data.policies.company",
    "data.economy.va",
)
_POLICY_REVENUE = (
    "profits.industry.*@previous",
    "data.economy.corporate_share",
    *_CORPORATE_RATE,
    "taxes.ai.total@previous",
    "scenario.policy.revenue_use",
)
_JOB_SEARCH = (
    "openings.total",
    "unemployment.total@previous",
    "data.transitions.transitions",
    "data.transitions.retrain_neighbours",
    "data.transitions.rehire_pay_drop",
    "data.policies.reservation",
    "data.labour.emp_state",
    "data.labour.leave_rate",
    "data.labour.job_loss_share",
    "data.labour.ui_take_up",
    "assumption.steady_baseline",
    "parameter.matching.elasticity",
    "parameter.work.gig_pay_ratio",
)
# What people do when they don't find a job, and what their partners do.
_CHOICES = (
    "data.policies.retrain",
    "data.policies.move",
    "data.policies.stop_search",
    "data.policies.early_claim",
    "data.policies.partner_start_search",
    "assumption.steady_baseline",
    "parameter.retraining.scarcity",
    "parameter.retraining.quarters",
)
_TAXED_INCOME = (
    "wages.total",
    "data.labour.cash_share",
    "benefits.unemployment.total",
    "dividends.households.total",
    "income.private.total",
    "data.households.hh_kind",
    "data.households.hh_children",
)
_UNTAXED_PARTS = (
    "data.households.hh_business_part",
    "data.households.hh_dividend_part",
    "data.households.hh_private_taxed",
    "data.households.hh_private_dividends",
    "data.households.p_marital",
    "data.households.hh_plan_own",
)
_BASE_SPENDING = (
    "data.households.hh_housing_cost",
    "data.households.hh_committed_other",
    "data.households.hh_flexible_budget",
    "data.households.hh_budget_shares",
)
_GAP = (
    "balances.households_debt@previous",
    "balances.households_arrears@previous",
    "balances.households_savings@previous",
    "income.disposable.total",
    "spending.total",
)

_DEFICIT = (
    "government.purchases.total",
    "benefits.total",
    "payments.total",
    "wage_subsidy.total",
    "taxes.total",
    "taxes.corporate.total",
    "taxes.ai.total",
    "taxes.production.total",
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
        start=("data.exposure.adoption_today",),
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
        "freed_jobs.total",
        "Work AI does, in full-time jobs",
        Unit.COUNT,
        "Hours of work AI does in each occupation divided by the usual hours of one job there, "
        "added up",
        r"\sum_o F_o / \bar{h}_o",
        inputs=("freed_hours.occupation.*", "data.labour.hours"),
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
    # --- companies ---
    NodeTemplate(
        "layoffs.ai.industry.{industry}",
        "Jobs {industry} cuts because of AI",
        Unit.COUNT,
        "Hours AI newly takes over, times the share that ends jobs through layoffs, plus any "
        "hiring freeze that normal departures can't cover, divided by usual hours",
        inputs=(*_NEWLY_FREED, "data.labour.quit_rate", "employment.industry.{industry}@previous"),
    ),
    NodeTemplate(
        "freeze.industry.{industry}",
        "Jobs {industry} leaves empty because of AI",
        Unit.COUNT,
        "Hours AI newly takes over, times the share handled by not replacing people who leave, "
        "up to the number who leave, divided by usual hours",
        inputs=(*_NEWLY_FREED, "data.labour.quit_rate", "employment.industry.{industry}@previous"),
    ),
    NodeTemplate(
        "redeploy.industry.{industry}",
        "People {industry} moves to other work because of AI",
        Unit.COUNT,
        "Hours AI newly takes over, times the share of people kept on other work, divided by "
        "usual hours",
        inputs=_NEWLY_FREED,
    ),
    NodeTemplate(
        "savings.industry.{industry}",
        "What AI saves {industry}",
        _MONEY,
        "Pay for the hours AI does at last quarter's output, minus what the AI and any tax on "
        "it cost",
        r"S_i = X_{i,t-1} \sum_o f_{i,o} w_{i,o} [1 - \phi_o \cdot scale (1 + \tau_{AI})]",
        inputs=(
            "output.industry.{industry}@previous",
            "adoption.industry.{industry}",
            "data.exposure.adoption_today",
            "output.base_year.industry.{industry}",
            "exposure.occupation.*",
            *_WHERE_USED,
            "data.labour.wage",
        ),
    ),
    NodeTemplate(
        "price_cut_share.industry.{industry}",
        "Cost cut {industry} passes on to buyers",
        Unit.FRACTION,
        "Savings times the share used for lower prices, per dollar of last quarter's output",
        r"-\Delta v_i = \pi_P S_i / X_{i,t-1}",
        inputs=(
            "savings.industry.{industry}",
            "output.industry.{industry}@previous",
            *_COMPANY_POLICY,
        ),
    ),
    NodeTemplate(
        "raises.industry.{industry}",
        "Raises {industry} pays out of AI savings",
        _MONEY,
        "Savings times the share used for raises",
        r"\pi_W S_i",
        inputs=("savings.industry.{industry}", *_COMPANY_POLICY),
    ),
    NodeTemplate(
        "investment.ai.industry.{industry}",
        "Extra investment {industry} makes out of AI savings",
        _MONEY,
        "Savings times the share used for investment",
        r"\pi_I S_i",
        inputs=("savings.industry.{industry}", *_COMPANY_POLICY),
    ),
    NodeTemplate(
        "savings.prices.industry.{industry}",
        "AI savings {industry} passes on in lower prices",
        _MONEY,
        "Cost cut passed on per dollar of output, times last quarter's output",
        r"\pi_P S_i",
        inputs=(
            "price_cut_share.industry.{industry}",
            "output.industry.{industry}@previous",
        ),
    ),
    NodeTemplate(
        "savings.kept.industry.{industry}",
        "AI savings {industry} keeps as profit",
        _MONEY,
        "Savings, minus what goes into lower prices, raises and investment",
        r"(1 - \pi_P - \pi_W - \pi_I) S_i",
        inputs=(
            "savings.industry.{industry}",
            "savings.prices.industry.{industry}",
            "raises.industry.{industry}",
            "investment.ai.industry.{industry}",
        ),
    ),
    NodeTemplate(
        "savings.total",
        "What AI saves companies",
        _MONEY,
        "What AI saves each industry, added up",
        r"\sum_i S_i",
        inputs=("savings.industry.*",),
    ),
    NodeTemplate(
        "savings.prices.total",
        "AI savings passed on in lower prices",
        _MONEY,
        "What each industry passes on, added up",
        r"\sum_i \pi_P S_i",
        inputs=("savings.prices.industry.*",),
    ),
    NodeTemplate(
        "savings.raises.total",
        "AI savings paid out in raises",
        _MONEY,
        "The raises each industry pays, added up",
        r"\sum_i \pi_W S_i",
        inputs=("raises.industry.*",),
    ),
    NodeTemplate(
        "savings.investment.total",
        "AI savings used for investment",
        _MONEY,
        "The extra investment each industry makes, added up",
        r"\sum_i \pi_I S_i",
        inputs=("investment.ai.industry.*",),
    ),
    NodeTemplate(
        "savings.kept.total",
        "AI savings kept as profit",
        _MONEY,
        "What each industry keeps, added up",
        r"\sum_i (1 - \pi_P - \pi_W - \pi_I) S_i",
        inputs=("savings.kept.industry.*",),
    ),
    NodeTemplate(
        "ai_spending.total",
        "What companies spend on AI",
        _MONEY,
        "What each industry spends on AI, added up",
        r"\sum_i AI_i",
        inputs=("ai_spending.industry.*",),
    ),
    NodeTemplate(
        "profits.industry.{industry}",
        "Profits in {industry}",
        _MONEY,
        "Sales, minus what the industry buys from others, wages, AI, AI tax and production "
        "taxes, plus any wage subsidy; before corporate tax",
        r"\Pi_i = p_i X_i (1 - t_i) - \sum_j p_j a_{ji} X_i - W_i - (1 + \tau_{AI}) AI_i + sub_i",
        inputs=(
            "output.industry.{industry}",
            "output.base_year.industry.{industry}",
            "prices.industry.*",
            "wages.industry.*",
            "ai_spending.industry.{industry}",
            "scenario.policy.ai_usage_tax",
            "wage_subsidy.total",
            "data.economy.a",
            "data.economy.a_dom",
            "data.economy.va",
            _FOREIGN_PRICES,
        ),
        start=(
            "data.economy.va",
            "data.economy.a",
            "data.economy.a_dom",
            "data.economy.import_share",
            _DEMAND,
            "data.households.p_wage",
            "data.households.hh_weight",
        ),
    ),
    NodeTemplate(
        "profits.total",
        "Total profits",
        _MONEY,
        "Profits in every industry, added up; before corporate tax",
        r"\Pi = \sum_i \Pi_i",
        inputs=("profits.industry.*",),
    ),
    NodeTemplate(
        "dividends.total",
        "Total dividends",
        _MONEY,
        "Each industry's profit last quarter after corporate tax, times the share it pays out, "
        "added up; loss-making industries pay nothing",
        r"D = \sum_i \delta_i \max(\Pi_{i,t-1} - T_i, 0)",
        inputs=(
            "profits.industry.*@previous",
            "data.economy.payout",
            "data.economy.corporate_share",
            "data.economy.state_corporate_tax",
            *_CORPORATE_RATE,
        ),
    ),
    NodeTemplate(
        "wage_subsidy.total",
        "Wage subsidies to companies",
        _MONEY,
        "Policy revenue times the share used for wage subsidies",
        inputs=_POLICY_REVENUE,
    ),
    # --- jobs ---
    NodeTemplate(
        "openings.total",
        "Job openings",
        Unit.COUNT,
        "Workers each industry wants for this quarter's output, including normal vacancies and "
        "new kinds of work, minus those still there after layoffs and departures",
        inputs=(
            "output.industry.*",
            "employment.industry.*@previous",
            "layoffs.industry.*",
            "adoption.industry.*",
            "exposure.occupation.*",
            "wage_subsidy.total",
            "wages.total",
            "parameter.jobs.subsidy_response",
            "scenario.new_work_per_job_automated",
            "data.labour.vacancy_rate",
            "data.labour.quit_rate",
            "data.labour.leave_rate",
            *_COMPANY_POLICY,
        ),
    ),
    NodeTemplate(
        "layoffs.industry.{industry}",
        "People laid off in {industry}",
        Unit.COUNT,
        "Jobs cut because of AI, plus people no longer needed because the industry sells less, "
        "picked at random among those doing the work",
        inputs=(
            "layoffs.ai.industry.{industry}",
            "freeze.industry.{industry}",
            "output.industry.{industry}",
            "employment.industry.{industry}@previous",
            "adoption.industry.{industry}",
            "exposure.occupation.*",
            "data.labour.vacancy_rate",
            *_COMPANY_POLICY,
        ),
    ),
    NodeTemplate(
        "employment.industry.{industry}",
        "Jobs in {industry}",
        Unit.COUNT,
        "People working in the industry last quarter, minus layoffs and normal departures, plus "
        "job-seekers who found and accepted a job there",
        inputs=(
            "employment.industry.{industry}@previous",
            "layoffs.industry.{industry}",
            *_JOB_SEARCH,
        ),
        start=("data.households.p_status", "data.households.p_industry"),
    ),
    NodeTemplate(
        "employment.occupation.{occupation}",
        "Jobs for {occupation}",
        Unit.COUNT,
        "People working in the occupation last quarter, minus layoffs and normal departures, "
        "plus job-seekers who found and accepted a job in it",
        inputs=(
            "employment.occupation.{occupation}@previous",
            "layoffs.industry.*",
            *_JOB_SEARCH,
        ),
        start=("data.households.p_status", "data.households.p_occupation"),
    ),
    NodeTemplate(
        "employment.total",
        "Total jobs",
        Unit.COUNT,
        "Jobs in every industry, plus people doing gig or part-time work between jobs",
        inputs=("employment.industry.*", "displaced.paths.*", "parameter.work.gig_pay_ratio"),
    ),
    NodeTemplate(
        "unemployment.total",
        "People out of work and looking",
        Unit.COUNT,
        "People looking last quarter, plus those who lost or left jobs or started looking, minus "
        "those who found work, retrained, retired or stopped looking",
        inputs=(
            "unemployment.total@previous",
            "layoffs.industry.*",
            *_JOB_SEARCH,
            *_CHOICES,
        ),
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
        "unemployment.duration.median",
        "Typical time out of work",
        Unit.QUARTERS,
        "Quarters without a job so far: half of the people looking have been out for longer",
        inputs=(
            "unemployment.total@previous",
            "data.households.p_quarters_out",
            "layoffs.industry.*",
            *_JOB_SEARCH,
            *_CHOICES,
        ),
    ),
    NodeTemplate(
        "displaced.paths.{path}",
        "People laid off since the start who are {path}",
        Unit.COUNT,
        "Everyone laid off since the start, by what they are doing at the end of the quarter",
        inputs=(
            "displaced.paths.{path}@previous",
            "layoffs.industry.*",
            *_JOB_SEARCH,
            *_CHOICES,
            "parameter.work.similar_pay",
        ),
        start=(_OPENING,),
    ),
    NodeTemplate(
        "wages.occupation.{occupation}",
        "Average pay for {occupation}",
        _MONEY,
        "Average pay of the people working in the occupation. Local pay rises when there are "
        "more openings per job-seeker than in the same quarter without changes, and falls when "
        "there are fewer",
        r"w_{s,o} = w_{s,o,t-1} [1 + \theta (\frac{V/U}{V^0/U^0} - 1)]",
        inputs=(
            "wages.occupation.{occupation}@previous",
            "employment.occupation.{occupation}",
            "parameter.wages.response",
            "data.labour.wage_state",
            "data.rules.min_wage",
            *_JOB_SEARCH,
        ),
        start=("data.households.p_wage",),
    ),
    # --- household incomes ---
    NodeTemplate(
        "wages.industry.{industry}",
        "Wages paid in {industry}",
        _MONEY,
        "Pay of everyone working there at the start of the quarter, plus raises from AI savings "
        "and a share of all gig pay",
        inputs=(
            "employment.industry.{industry}@previous",
            "wages.occupation.*@previous",
            "raises.industry.{industry}",
            "output.industry.*@previous",
            "data.households.p_wage",
            "data.households.hh_weight",
            "parameter.work.gig_pay_ratio",
        ),
    ),
    NodeTemplate(
        "wages.total",
        "Total wages",
        _MONEY,
        "Wages paid in every industry, added up",
        inputs=("wages.industry.*",),
    ),
    NodeTemplate(
        "dividends.households.total",
        "Dividends paid to households",
        _MONEY,
        "Total dividends, minus the share owned abroad",
        r"D_H = D (1 - s_F)",
        inputs=("dividends.total", "parameter.dividends.foreign_share"),
    ),
    NodeTemplate(
        "income.private.total",
        "Pensions, interest and rent",
        _MONEY,
        "The same as in the base year",
        inputs=("data.households.hh_private_income", "data.households.hh_weight"),
    ),
    NodeTemplate(
        "income.own_rent.total",
        "Rent owners save by owning their homes",
        _MONEY,
        "What owners would pay to rent their homes, minus what the homes cost them: the same as "
        "in the base year. It counts as income and as housing, and isn't taxed",
        inputs=("data.households.hh_own_rent", "data.households.hh_weight"),
    ),
    NodeTemplate(
        "income.other_means.total",
        "Money from sources that surveys miss",
        _MONEY,
        "What homes needed beyond their known income to pay for what they bought in the base year, "
        "minus what homes with money left over pay towards it. The two cancel out in the base "
        "year. A home that earns less pays less, and one that earns more needs less",
        inputs=(
            "data.households.hh_other_means",
            "data.households.hh_weight",
            "wages.total",
            "data.households.p_wage",
            "data.households.p_status",
            "benefits.total",
            "payments.plans.total",
            "taxes.total",
        ),
    ),
    NodeTemplate(
        "payments.debt.total",
        "Payments on debts",
        _MONEY,
        "Regular payments on loans and cards, the same as in the base year",
        inputs=("data.households.hh_min_debt_payment", "data.households.hh_weight"),
    ),
    NodeTemplate(
        "payments.plans.total",
        "Savings in retirement plans",
        _MONEY,
        "What workers and their employers put into retirement plans: shares of each household's "
        "pay that stay the same, so savings stop when a job does",
        inputs=(
            "wages.total",
            "data.labour.cash_share",
            "data.households.hh_plan_own",
            "data.households.hh_plan_employer",
            "data.households.hh_weight",
        ),
    ),
    NodeTemplate(
        "benefits.unemployment.total",
        "Unemployment benefits",
        _MONEY,
        "For each person who lost a job and claimed: their state's share of past pay, between "
        "its lowest and highest weekly amounts, for the weeks they have left",
        inputs=(
            "unemployment.total@previous",
            "displaced.paths.*@previous",
            "data.rules.ui_share",
            "data.rules.ui_min",
            "data.rules.ui_max",
            "data.rules.ui_weeks",
            "data.labour.cash_share",
            "data.households.p_wage",
            "data.households.p_ui_weeks",
            "data.labour.job_loss_share",
            "data.labour.ui_take_up",
            "scenario.policy.unemployment_benefits",
        ),
    ),
    NodeTemplate(
        "benefits.total",
        "Government benefits",
        _MONEY,
        "Unemployment benefits, plus Social Security and other benefits",
        inputs=(
            "benefits.unemployment.total",
            "data.households.hh_public_income",
            "data.households.hh_weight",
            "displaced.paths.*@previous",
            "data.rules.pension_rates",
        ),
    ),
    NodeTemplate(
        "payments.total",
        "Policy payments to households",
        _MONEY,
        "Policy revenue times the shares paid to every adult, to people who were laid off and "
        "to people retraining",
        inputs=_POLICY_REVENUE,
    ),
    *(
        NodeTemplate(
            f"taxes.{name}.total",
            label,
            _MONEY,
            words,
            inputs=(*_TAXED_INCOME, *rules),
        )
        for name, label, words, rules in (
            (
                "federal",
                "Federal income tax",
                "For each household: the tax schedule applied to income above the standard "
                "deduction, minus child and earned income credits. Dividends have lower rates, "
                "part of business profit is deducted, and Social Security counts in part",
                (
                    *_UNTAXED_PARTS,
                    "data.rules.federal_start",
                    "data.rules.federal_rate",
                    "data.rules.federal_deduction",
                    "data.rules.federal_dividend_start",
                    "data.rules.federal_dividend_rate",
                    "data.rules.business_deduction",
                    "data.rules.benefits_taxed_start",
                    "data.rules.benefits_taxed_share",
                    "data.households.hh_social_security",
                    "data.rules.child_credit",
                    "data.rules.eitc_rate",
                ),
            ),
            (
                "state",
                "State income taxes",
                "For each household: its state's tax schedule applied to income above its "
                "state's deductions, less its state's personal credit",
                (
                    *_UNTAXED_PARTS,
                    "data.rules.state_start",
                    "data.rules.state_rate",
                    "data.rules.state_deduction",
                    "data.rules.state_credit",
                    "data.rules.state_federal_share",
                    "data.rules.state_federal_most",
                    "data.rules.ui_taxed_by_state",
                ),
            ),
            (
                "payroll",
                "Payroll taxes",
                "For each worker: Social Security tax on pay up to the yearly cap, plus Medicare "
                "tax, both worker's and employer's shares",
                (
                    "data.rules.social_security_rate",
                    "data.rules.social_security_cap",
                    "data.rules.medicare_rate",
                ),
            ),
        )
    ),
    NodeTemplate(
        "taxes.total",
        "Taxes paid by households",
        _MONEY,
        "Federal and state income taxes and payroll taxes, minus credits paid out",
        inputs=("taxes.federal.total", "taxes.state.total", "taxes.payroll.total"),
    ),
    NodeTemplate(
        "taxes.corporate.total",
        "Corporate tax",
        _MONEY,
        "Each industry's profit last quarter, times the share taxed at the federal rate times "
        "that rate, plus state and local tax per dollar of profit; losses aren't taxed",
        r"T = \sum_i (\tau_c s_i + \sigma_i) \max(\Pi_{i,t-1}, 0)",
        inputs=(
            "profits.industry.*@previous",
            "data.economy.corporate_share",
            "data.economy.state_corporate_tax",
            *_CORPORATE_RATE,
        ),
    ),
    NodeTemplate(
        "taxes.ai.total",
        "AI usage tax",
        _MONEY,
        "What companies spend on AI times the tax rate",
        inputs=("ai_spending.industry.*", "scenario.policy.ai_usage_tax"),
        start=(_OPENING,),
    ),
    NodeTemplate(
        "taxes.production.total",
        "Taxes on production, minus subsidies",
        _MONEY,
        "Each industry's base-year rate times its sales, added up",
        inputs=(
            "data.economy.va",
            "output.industry.*",
            "output.base_year.industry.*",
            "prices.industry.*",
        ),
    ),
    NodeTemplate(
        "income.disposable.total",
        "Household income after tax",
        _MONEY,
        "Wages, dividends, pensions, interest, rent, benefits and policy payments, minus taxes, "
        "savings in retirement plans and payments on debts",
        inputs=(
            "wages.total",
            "dividends.households.total",
            "income.private.total",
            "income.own_rent.total",
            "income.other_means.total",
            "payments.debt.total",
            "payments.plans.total",
            "benefits.total",
            "payments.total",
            "taxes.total",
        ),
    ),
    NodeTemplate(
        "income.disposable.fifth.{fifth}",
        "Average income after tax, {fifth}",
        _MONEY,
        "Average over the households that were in this fifth in the base year",
        inputs=(
            "wages.total",
            "dividends.households.total",
            "benefits.total",
            "payments.total",
            "taxes.total",
            "data.households.hh_private_income",
            "data.households.hh_own_rent",
            "income.other_means.total",
            "data.households.hh_min_debt_payment",
            "payments.plans.total",
            "data.households.hh_income_fifth",
            "data.households.hh_equity_share",
            "data.households.hh_weight",
        ),
    ),
    NodeTemplate(
        "income.real.fifth.{fifth}",
        "Average income after tax at base-year prices, {fifth}",
        _MONEY,
        "Each household's income divided by the average price of what it buys, then averaged",
        inputs=(
            "income.disposable.fifth.{fifth}",
            "prices.category.*",
            "data.households.hh_budget_shares",
            "data.households.hh_weight",
        ),
    ),
    # --- spending ---
    NodeTemplate(
        "spending.category.{category}",
        "Household spending on {category}",
        _MONEY,
        "Base-year spending. Fixed costs follow their prices; flexible spending is cut by "
        "households in trouble and moves with lasting changes in income",
        inputs=(
            "income.disposable.total",
            "payments.total",
            "dividends.households.total",
            "raises.industry.*",
            "unemployment.total@previous",
            "displaced.paths.*@previous",
            "balances.households_savings@previous",
            "prices.category.*",
            "prices.category.*@previous",
            "parameter.prices.fall_noticed",
            "parameter.work.similar_pay",
            "data.policies.cut_share",
            "data.policies.spend_share",
            "data.households.hh_credit_available",
            "data.bridge.category_group",
            "assumption.steady_baseline",
            *_BASE_SPENDING,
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
        "savings.median.kind.{kind}",
        "Typical savings of {kind}",
        Unit.DOLLARS,
        "Savings last quarter plus income after tax, minus spending, for each household: half of "
        "them have less than this",
        inputs=(
            "savings.median.kind.{kind}@previous",
            "income.disposable.total",
            "spending.total",
            "data.households.hh_kind",
            "data.households.hh_weight",
        ),
        start=("data.households.hh_liquid_savings",),
    ),
    NodeTemplate(
        "arrears.households_share",
        "Share of households behind on fixed costs",
        Unit.FRACTION,
        "Households that owe fixed costs they couldn't cover from income, savings or credit, "
        "divided by all households",
        inputs=(
            "arrears.households_share@previous",
            "income.disposable.total",
            "spending.total",
            "balances.households_savings@previous",
            "data.households.hh_credit_available",
            "data.households.hh_weight",
        ),
        start=(_OPENING,),
    ),
    # --- other demand and trade ---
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
        "Base-year investment, less what higher corporate tax discourages, plus extra "
        "investment from AI savings, at this quarter's prices",
        inputs=(
            _DEMAND,
            "prices.industry.*",
            "imports.share.industry.*",
            _FOREIGN_PRICES,
            "investment.ai.industry.*",
            *_INVESTMENT_TAX,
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
            "investment.ai.industry.*",
            *_INVESTMENT_TAX,
        ),
    ),
    # --- balances ---
    NodeTemplate(
        "balances.households_savings",
        "Household savings",
        Unit.DOLLARS,
        "Savings last quarter plus income after tax, minus spending, plus new debt and unpaid "
        "costs",
        inputs=(
            "balances.households_savings@previous",
            "income.disposable.total",
            "spending.total",
            "balances.households_debt",
            "balances.households_debt@previous",
            "balances.households_arrears",
            "balances.households_arrears@previous",
        ),
        start=("data.households.hh_liquid_savings",),
    ),
    NodeTemplate(
        "balances.households_debt",
        "Credit households have drawn since the start",
        Unit.DOLLARS,
        "Credit used last quarter, plus gaps that savings couldn't cover, minus repayments",
        inputs=(*_GAP, "data.households.hh_credit_available"),
        start=(_OPENING,),
    ),
    NodeTemplate(
        "balances.households_arrears",
        "Fixed costs households haven't paid",
        Unit.DOLLARS,
        "Unpaid costs last quarter, plus gaps that neither savings nor credit could cover, minus "
        "what was paid back",
        inputs=(*_GAP, "data.households.hh_credit_available"),
        start=(_OPENING,),
    ),
    NodeTemplate(
        "balances.firms",
        "Companies' money since the start",
        Unit.DOLLARS,
        "Balance last quarter plus profits and debt payments received, minus corporate tax, "
        "dividends, pensions, interest and rent paid, and investment",
        inputs=(
            "balances.firms@previous",
            "profits.industry.*",
            "taxes.corporate.total",
            "dividends.total",
            "income.private.total",
            "income.own_rent.total",
            "income.other_means.total",
            "payments.debt.total",
            "payments.plans.total",
            "investment.total",
        ),
        start=(_OPENING,),
    ),
    NodeTemplate(
        "government.deficit.total",
        "Government deficit",
        _MONEY,
        "Purchases, benefits, policy payments and wage subsidies, minus all taxes",
        inputs=_DEFICIT,
    ),
    NodeTemplate(
        "balances.government_debt",
        "Government debt since the start",
        Unit.DOLLARS,
        "Debt last quarter plus this quarter's deficit",
        inputs=("balances.government_debt@previous", "government.deficit.total"),
        start=(_OPENING,),
    ),
    NodeTemplate(
        "balances.rest_of_world",
        "Other countries' money since the start",
        Unit.DOLLARS,
        "Balance last quarter plus US imports and dividends paid abroad, minus US exports",
        inputs=(
            "balances.rest_of_world@previous",
            "trade.imports.total",
            "dividends.total",
            "dividends.households.total",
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
    "economy.payout": "Share of after-tax profit each industry pays out",
    "economy.corporate_share": "Share of each industry's profit taxed at the federal rate",
    "economy.state_corporate_tax": "State and local corporate tax per dollar of profit",
    "labour.emp": "Jobs by industry and occupation in the base year",
    "labour.emp_state": "Jobs by state and industry in the base year",
    "labour.hours": "Usual hours in each job",
    "labour.wage": "Pay by industry and occupation in the base year",
    "labour.wage_state": "Pay by state and occupation in the base year",
    "labour.quit_rate": "Share of each industry's workers who quit in a normal quarter, most "
    "of them straight into another job",
    "labour.leave_rate": "Share of each industry's workers who leave work and look for another "
    "job in a normal quarter",
    "labour.job_loss_share": "Share of those leaving work who lost their job rather than left it",
    "labour.ui_take_up": "Share of people who lose a job and can claim benefit who do",
    "labour.vacancy_rate": "Unfilled openings per job in a normal quarter",
    "labour.cash_share": "Share of pay that is wages and salary",
    "households.hh_weight": "How many real households each simulated one stands for",
    "households.hh_kind": "Who lives in each household",
    "households.hh_children": "Children in each household",
    "households.hh_income_fifth": "Each household's income fifth in the base year",
    "households.hh_housing_cost": "Each household's housing cost",
    "households.hh_committed_other": "Each household's other fixed costs",
    "households.hh_flexible_budget": "Each household's flexible spending",
    "households.hh_budget_shares": "How each household divides its spending",
    "households.hh_liquid_savings": "Each household's savings in the base year",
    "households.hh_credit_available": "Credit each household can still draw on",
    "households.hh_equity_share": "Each household's share of company ownership",
    "households.hh_public_income": "Social Security and other benefits in the base year",
    "households.hh_private_income": "Pensions, interest and rent in the base year",
    "households.hh_private_taxed": "Part of pensions, interest and rent that is taxed like pay",
    "households.hh_private_dividends": "Dividends from abroad that are taxed, in the base year",
    "households.hh_social_security": "Each household's Social Security in the base year",
    "households.hh_business_part": "Part of what owners are paid that is taxed as business profit",
    "households.hh_dividend_part": "Part of what owners are paid that is taxed as dividends",
    "households.hh_plan_own": "Share of wages each household puts into retirement plans",
    "households.hh_plan_employer": "Share of pay that employers put into retirement plans",
    "households.hh_other_means": "Money from sources that surveys miss, in the base year",
    "households.hh_own_rent": "What each owner would pay in rent beyond the cost of owning",
    "households.hh_min_debt_payment": "Each household's regular payments on debts",
    "households.p_marital": "Who is married, and so files one tax return with someone else",
    "households.p_status": "Who is working, looking or neither in the base year",
    "households.p_industry": "Where each person works in the base year",
    "households.p_occupation": "Each person's occupation in the base year",
    "households.p_wage": "Each worker's pay in the base year",
    "households.p_ui_weeks": "Weeks of unemployment benefit each person has left",
    "households.p_quarters_out": "How long each person has been out of work",
    "exposure.task_weight": "How each job's time is divided among its tasks",
    "exposure.task_activity": "Which kind of work each task is",
    "exposure.activity_status": "Whether each kind of work was tested, reasoned or physical",
    "exposure.limit_discount": "Physical, legal and practical limits on each task",
    "exposure.limit_discount_low": "The same limits, if they matter least",
    "exposure.limit_discount_high": "The same limits, if they matter most",
    "exposure.kappa": "Share of companies in each industry ready to use AI",
    "exposure.kappa_low": "The same share, if companies are less ready",
    "exposure.kappa_high": "The same share, if companies are more ready",
    "exposure.adoption_today": "Share of companies in each industry already using AI",
    "transitions.transitions": "How often people move between occupations",
    "transitions.retrain_neighbours": "Occupations that use similar skills",
    "transitions.rehire_pay_drop": "Fall in pay on finding a new job, by time out of work",
    "bridge.pce_to_industry": "Which industries each kind of spending goes to",
    "bridge.category_group": "Which kinds of spending can be cut",
    "rules.min_wage": "Minimum wage in each state",
    "rules.ui_share": "Share of past pay that unemployment benefits replace, by state",
    "rules.ui_min": "Lowest weekly unemployment benefit, by state",
    "rules.ui_max": "Highest weekly unemployment benefit, by state",
    "rules.ui_weeks": "Longest time unemployment benefits are paid, by state",
    "rules.ui_taxed_by_state": "Whether each state taxes unemployment benefits",
    "rules.federal_start": "Incomes at which each federal tax rate starts",
    "rules.federal_rate": "Federal income tax rates",
    "rules.federal_deduction": "Federal standard deduction",
    "rules.federal_dividend_start": "Income at which each federal rate on dividends starts",
    "rules.federal_dividend_rate": "Federal tax rates on dividends",
    "rules.business_deduction": "Part of business profit that isn't taxed",
    "rules.benefits_taxed_start": "Income above which part of Social Security is taxed",
    "rules.benefits_taxed_share": "Parts of Social Security that are taxed",
    "rules.state_start": "Incomes at which each state tax rate starts",
    "rules.state_rate": "State income tax rates",
    "rules.state_deduction": "State standard deductions and personal exemptions",
    "rules.state_credit": "Personal credits against state income tax",
    "rules.state_federal_share": "Part of the federal tax owed that each state lets people deduct",
    "rules.state_federal_most": "Most federal tax that each state lets people deduct",
    "rules.social_security_rate": "Social Security tax rate",
    "rules.social_security_cap": "Highest yearly pay taxed for Social Security",
    "rules.medicare_rate": "Medicare tax rate",
    "rules.child_credit": "Child tax credit",
    "rules.eitc_rate": "Earned income credit rates",
    "rules.pension_rates": "Social Security benefit formula",
}

# Written rules about behaviour, worked out by reasoning and adjusted to household data.
_REASONING = {
    "policies.company": "What companies do with freed hours and savings",
    "policies.cut_share": "How much households in trouble cut spending",
    "policies.spend_share": "How much of a lasting rise in income households spend",
    "policies.reservation": "Lowest pay people accept, by time out of work",
    "policies.retrain": "How likely people are to retrain",
    "policies.move": "How likely people are to move for work",
    "policies.stop_search": "How likely people are to stop looking",
    "policies.early_claim": "How likely people are to claim Social Security early",
    "policies.partner_start_search": "How likely a partner is to start looking for work",
}

# Measured by Ripple's own trials of AI systems.
_TRIALS = {
    "exposure.activity_saving": "Time AI saves on each kind of work",
    "exposure.ai_cost_share": "Cost of AI per hour saved, as a share of pay",
}

_ASSUMPTIONS = (
    (_FOREIGN_PRICES, "Foreign prices stay at their base-year level"),
    (
        "assumption.steady_baseline",
        "Without changes, household spending, jobs and the workforce stay at base-year levels",
    ),
    ("assumption.base_year_prices", "Every price index starts at the same level"),
    (_AI_SUPPLIERS, "Companies buy AI from the industries that supply it, in line with their size"),
    ("scenario.ai.evidence", "Your setting: whether untested AI abilities count"),
    ("scenario.ai.spread", "Your setting: how far AI spreads"),
    ("scenario.ai.years_to_peak", "Your setting: how many years it takes"),
    ("scenario.ai.ai_cost_scale", "Your setting: how much AI costs compared with today"),
    (_OVERRIDES, "Your setting: jobs or industries with their own AI settings"),
    ("scenario.policy.ai_usage_tax", "Your setting: tax on what companies spend on AI"),
    ("scenario.policy.corporate_tax", "Your setting: change in the corporate tax rate"),
    ("scenario.policy.revenue_use", "Your setting: what new tax revenue pays for"),
    ("scenario.policy.unemployment_benefits", "Your setting: unemployment benefits"),
    ("scenario.companies", "Your setting: how companies respond to AI"),
    ("scenario.new_work_per_job_automated", "Your setting: new kinds of work that appear"),
    (_OPENING, "Layoffs, AI tax and balances other than household savings start from zero"),
)


def _data_leaves() -> list[NodeTemplate]:
    """One leaf per snapshot array in use. The snapshot's metadata names its sources."""
    groups = {item.name: item.type for item in fields(Snapshot) if item.name != "meta"}
    leaves = []
    for name, label in (_DATA | _TRIALS | _REASONING).items():
        group, array_name = name.split(".")
        kind: LeafKind = "data"
        if name in _TRIALS:
            kind = "trial"
        elif name in _REASONING:
            kind = "reasoning"
        spec = array_specs(groups[group])[array_name]  # type: ignore[arg-type]
        leaves.append(leaf(f"data.{name.lower()}", label, spec.unit, kind, name))
    return leaves


def engine_graph(registry: Registry) -> Graph:
    """Every number, its inputs and its sources."""
    assumptions = [leaf(name, label, None, "assumption", name) for name, label in _ASSUMPTIONS]
    parameters = [parameter_leaf(entry) for entry in registry.root]
    return build_graph([*COMPUTED, *_data_leaves(), *assumptions, *parameters])
