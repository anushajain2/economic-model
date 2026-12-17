"""Every payment between sectors, the balances they change, and the check that stops a run.

All amounts are weighted national dollars for one quarter unless a name says otherwise. A
gap is always an error: there is no balancing item, and nothing may catch `AccountingError`
to carry on.
"""

import math
from collections.abc import Mapping
from dataclasses import dataclass, fields, replace
from types import MappingProxyType

import numpy as np

from ripple_engine.conventions import (
    MONEY_TOLERANCE_DOLLARS,
    MONEY_TOLERANCE_RELATIVE,
    FloatArray,
    Sector,
    money_balances,
    weighted_total,
)
from ripple_engine.types import HouseholdState, read_only


class AccountingError(Exception):
    """Money doesn't add up. Carries the quarter, what failed and the gap in dollars."""

    def __init__(self, quarter: int, what: str, gap: float) -> None:
        super().__init__(f"quarter {quarter}: {what} (gap ${gap:,.2f})")
        self.quarter = quarter
        self.what = what
        self.gap = gap


# --- kinds of payment ---

Route = tuple[Sector, Sector]


@dataclass(frozen=True)
class KindRule:
    """Who may pay whom. Financial kinds change what is owed and are never income."""

    routes: frozenset[Route]
    financial: bool = False


def _kind(*routes: Route, financial: bool = False) -> KindRule:
    return KindRule(frozenset(routes), financial)


_H, _F, _G, _R = Sector

KINDS: Mapping[str, KindRule] = MappingProxyType(
    {
        "wages": _kind((_F, _H)),
        "dividends": _kind((_F, _H), (_F, _R)),
        "benefits": _kind((_G, _H)),
        "policy_payments": _kind((_G, _H)),
        "tax_refunds": _kind((_G, _H)),
        "wage_subsidy": _kind((_G, _F)),
        "production_subsidy": _kind((_G, _F)),
        "private_income": _kind((_F, _H)),
        "other_means": _kind((_F, _H), (_H, _F)),
        "debt_payments": _kind((_H, _F)),
        "plan_savings": _kind((_H, _F)),
        "consumption": _kind((_H, _F), (_H, _R)),
        "government_purchases": _kind((_G, _F), (_G, _R)),
        "investment": _kind((_F, _F), (_F, _R)),
        "intermediate": _kind((_F, _F), (_F, _R)),
        "exports": _kind((_R, _F)),
        "tax_income": _kind((_H, _G)),
        "tax_payroll": _kind((_H, _G)),
        "tax_corporate": _kind((_F, _G)),
        "tax_production": _kind((_F, _G)),
        "tax_ai": _kind((_F, _G)),
        "credit_draw": _kind((_F, _H), financial=True),
        "arrears": _kind((_F, _H), financial=True),
        "debt_repayment": _kind((_H, _F), financial=True),
        "arrears_repayment": _kind((_H, _F), financial=True),
    }
)
_ROW = {kind: row for row, kind in enumerate(KINDS)}
_IS_INCOME = np.array([not rule.financial for rule in KINDS.values()])


# --- ledger and balances ---


@dataclass(frozen=True, eq=False)
class Posting:
    """One payment, with what was paid and what was received recorded separately.

    detail: optional breakdowns in weighted dollars. "paid" and "received" must add up to the
    payment; any other key is information for explanations only.
    """

    kind: str
    payer: Sector
    payee: Sector
    paid: float
    received: float
    detail: Mapping[str, FloatArray] | None = None


@dataclass(frozen=True, eq=False)
class Ledger:
    """One quarter's payments."""

    quarter: int
    postings: tuple[Posting, ...] = ()


@dataclass(frozen=True)
class Stocks:
    """Balances at the end of a quarter, in dollars. Debts and arrears are positive when owed."""

    households_savings: float
    households_debt: float
    households_arrears: float
    firms_net_financial: float
    government_debt: float
    rest_of_world_net: float


def opening_stocks(
    households: HouseholdState,
    weights: FloatArray,
    firms_net_financial: float,
    government_debt: float,
    rest_of_world_net: float,
) -> Stocks:
    """Balances before the first quarter. The household ones are sum(weight x record)."""
    return Stocks(
        households_savings=weighted_total(weights, households.savings),
        households_debt=weighted_total(weights, households.credit_used),
        households_arrears=weighted_total(weights, households.arrears),
        firms_net_financial=firms_net_financial,
        government_debt=government_debt,
        rest_of_world_net=rest_of_world_net,
    )


def post(
    ledger: Ledger,
    kind: str,
    payer: Sector,
    payee: Sector,
    amount: float,
    detail: Mapping[str, FloatArray] | None = None,
) -> Ledger:
    """A new ledger with one more payment: paid = received = amount, in weighted dollars.

    Invariant: the amount is finite and never negative; direction is payer to payee.
    """
    if detail is not None:
        detail = MappingProxyType({name: read_only(detail[name]) for name in sorted(detail)})
    posting = Posting(kind, payer, payee, amount, amount, detail)
    _check_posting(posting, ledger.quarter)
    return replace(ledger, postings=(*ledger.postings, posting))


def flow_matrix(ledger: Ledger) -> FloatArray:
    """Payments by [kind, sector], in the order of `KINDS`: paid is negative, received positive.

    Invariant: every row sums to zero.
    """
    matrix = np.zeros((len(KINDS), len(Sector)))
    for posting in ledger.postings:
        matrix[_ROW[posting.kind], posting.payer] -= posting.paid
        matrix[_ROW[posting.kind], posting.payee] += posting.received
    return matrix


def net_lending(ledger: Ledger) -> FloatArray:
    """Income minus spending by [sector], leaving out financial kinds.

    Invariant: sums to zero across sectors.
    """
    total: FloatArray = flow_matrix(ledger)[_IS_INCOME].sum(axis=0)
    return total


def roll_stocks(prev: Stocks, ledger: Ledger) -> Stocks:
    """Balances after a quarter: last quarter's plus this quarter's flows.

    savings += net lending + credit + arrears - repayments;  debt += credit - repayment;
    arrears += arrears - their repayment;  firms and rest of world += net lending;
    government debt -= net lending.
    """
    net = net_lending(ledger)
    to_households = flow_matrix(ledger)[:, Sector.HOUSEHOLDS]
    borrowed = float(to_households[_ROW["credit_draw"]] + to_households[_ROW["debt_repayment"]])
    unpaid = float(to_households[_ROW["arrears"]] + to_households[_ROW["arrears_repayment"]])
    return Stocks(
        households_savings=prev.households_savings
        + float(net[Sector.HOUSEHOLDS])
        + borrowed
        + unpaid,
        households_debt=prev.households_debt + borrowed,
        households_arrears=prev.households_arrears + unpaid,
        firms_net_financial=prev.firms_net_financial + float(net[Sector.FIRMS]),
        government_debt=prev.government_debt - float(net[Sector.GOVERNMENT]),
        rest_of_world_net=prev.rest_of_world_net + float(net[Sector.REST_OF_WORLD]),
    )


# --- the guardrail ---


def check(
    prev: Stocks,
    now: Stocks,
    ledger: Ledger,
    households_prev: HouseholdState,
    households_now: HouseholdState,
    weights: FloatArray,
) -> None:
    """Raise `AccountingError` unless the quarter adds up to within $1 or 1e-9 relative.

    prev, now: balances before and after the quarter. households_*: the same two moments by
    household record; `income` is after tax. weights: real households per record.
    """
    for posting in ledger.postings:
        _check_posting(posting, ledger.quarter)
    _check_flows(ledger)
    _check_stocks(prev, now, ledger)
    _check_each_household(households_prev, households_now, ledger.quarter)
    _check_household_totals(now, ledger, households_now, weights)


def _require(quarter: int, what: str, gap: float, scale: float) -> None:
    if not money_balances(gap, scale):
        raise AccountingError(quarter, what, gap)


def _check_posting(posting: Posting, quarter: int) -> None:
    """The kind exists, the direction is allowed, amounts are valid and breakdowns add up."""
    kind, sides = posting.kind, {"paid": posting.paid, "received": posting.received}
    if kind not in KINDS:
        raise AccountingError(quarter, f"unknown kind of payment {kind!r}", posting.paid)
    if (posting.payer, posting.payee) not in KINDS[kind].routes:
        route = f"{posting.payer.name} to {posting.payee.name}"
        raise AccountingError(quarter, f"{kind} can't go from {route}", posting.paid)
    for side, amount in sides.items():
        if not (math.isfinite(amount) and amount >= 0):
            raise AccountingError(quarter, f"{kind} {side} must be finite and not negative", amount)
        if posting.detail is not None and side in posting.detail:
            gap = amount - float(posting.detail[side].sum())
            _require(quarter, f"{kind} {side} doesn't match its breakdown", gap, amount)


def _check_flows(ledger: Ledger) -> None:
    """Each kind sums to zero across sectors, and so does net lending."""
    gross = 0.0
    for kind in KINDS:
        postings = [p for p in ledger.postings if p.kind == kind]
        paid = math.fsum(p.paid for p in postings)
        received = math.fsum(p.received for p in postings)
        _require(
            ledger.quarter, f"{kind} paid and received differ", received - paid, max(paid, received)
        )
        gross += paid
    total = float(net_lending(ledger).sum())
    _require(ledger.quarter, "net lending doesn't sum to zero", total, gross)


def _check_stocks(prev: Stocks, now: Stocks, ledger: Ledger) -> None:
    """Every balance equals last quarter's plus this quarter's flows."""
    expected = roll_stocks(prev, ledger)
    for item in fields(Stocks):
        before, after = getattr(prev, item.name), getattr(now, item.name)
        gap = after - getattr(expected, item.name)
        what = f"{item.name} doesn't follow from its flows"
        _require(ledger.quarter, what, gap, max(abs(before), abs(after)))


def _check_each_household(prev: HouseholdState, now: HouseholdState, quarter: int) -> None:
    """For every record: change in savings = income - spending + change in debt and arrears.

    The change in debt is credit drawn minus repayment.
    """
    spending = now.spending.sum(axis=1)
    sources = now.income + (now.credit_used - prev.credit_used) + (now.arrears - prev.arrears)
    with np.errstate(invalid="ignore"):  # infinities are reported just below
        gaps = (now.savings - prev.savings) - (sources - spending)
        sizes = [prev.savings, now.savings, now.income, spending, now.credit_used, now.arrears]
        scale = np.max(np.abs(sizes), axis=0)
        allowed = np.maximum(MONEY_TOLERANCE_DOLLARS, MONEY_TOLERANCE_RELATIVE * scale)
        broken = np.flatnonzero(~(np.isfinite(gaps) & (np.abs(gaps) <= allowed)))
    if broken.size:
        first = int(broken[0])
        what = f"household {first} changed savings by more or less than its budget allows"
        raise AccountingError(quarter, what, float(gaps[first]))


def _check_household_totals(
    now: Stocks, ledger: Ledger, households: HouseholdState, weights: FloatArray
) -> None:
    """Weighted household records add up to the households sector of the accounts."""
    spent = -float(flow_matrix(ledger)[_ROW["consumption"], Sector.HOUSEHOLDS])
    net = float(net_lending(ledger)[Sector.HOUSEHOLDS])
    pairs = {
        "spending": (weighted_total(weights, households.spending.sum(axis=1)), spent),
        "income after tax": (weighted_total(weights, households.income), net + spent),
        "savings": (weighted_total(weights, households.savings), now.households_savings),
        "debt": (weighted_total(weights, households.credit_used), now.households_debt),
        "arrears": (weighted_total(weights, households.arrears), now.households_arrears),
    }
    for name, (records, sector) in pairs.items():
        what = f"household {name} doesn't match the households sector"
        _require(ledger.quarter, what, records - sector, max(abs(records), abs(sector)))
