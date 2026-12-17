"""Tax, benefit and pay laws, typed in by hand with their citations, and turned into arrays.

A file marked `placeholder: true` may leave amounts empty. It can't be used in a run, and a
file that isn't a placeholder must be complete.
"""

from collections.abc import Mapping, Sequence
from datetime import date
from itertools import pairwise
from pathlib import Path
from typing import Annotated, Any, Literal, Self, get_args

import numpy as np
import yaml
from pydantic import Field, model_validator
from ripple_engine.conventions import Filing, FloatArray
from ripple_engine.types import NonEmpty, Record, RulesArrays

Share = Annotated[float, Field(ge=0, le=1)]
Dollars = Annotated[float, Field(ge=0)]
StateCode = Annotated[str, Field(pattern=r"^\d{2}$")]
NO_LIMIT = 1e12  # dollars a year: stands for "never"


class LawError(ValueError):
    """A law file is missing, incomplete or not what it says it is."""


class Document(Record):
    """An official document as it was read. The fingerprint is of that copy."""

    title: NonEmpty
    publisher: NonEmpty
    url: Annotated[str, Field(pattern=r"^https://\S+$")]
    read_on: date
    sha256: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]


class Place(Record):
    """Where in a document an amount is stated."""

    document: NonEmpty
    at: NonEmpty  # section, table and page
    worked_out: str = ""  # the sum, when the document doesn't state the amount itself


Places = Annotated[tuple[Place, ...], Field(min_length=1)]


class Law(Record):
    """What every law file carries. Each amount in it has an entry in `sources`."""

    effective: date
    citation: NonEmpty
    documents: dict[str, Document] = Field(default_factory=dict)
    sources: dict[str, Places] = Field(default_factory=dict)
    placeholder: bool = False
    notes: str = ""

    @model_validator(mode="after")
    def _check_complete(self) -> Self:
        empty = [name for name in type(self).model_fields if getattr(self, name) is None]
        if empty and not self.placeholder:
            raise ValueError(f"{', '.join(empty)} must be filled in")
        return self

    @model_validator(mode="after")
    def _check_sourced(self) -> Self:
        amounts = self.amounts()
        if missing := [name for name in amounts if name not in self.sources]:
            raise ValueError(f"no source for {', '.join(missing)}")
        if extra := [name for name in self.sources if name not in amounts]:
            raise ValueError(f"{', '.join(extra)} isn't an amount in this file")
        used = {place.document for places in self.sources.values() for place in places}
        if unknown := sorted(used - set(self.documents)):
            raise ValueError(f"no document called {', '.join(unknown)}")
        if spare := sorted(set(self.documents) - used):
            raise ValueError(f"nothing comes from {', '.join(spare)}")
        return self

    def amounts(self) -> list[str]:
        """Names of what the file states, with the parts of a credit or tax named one by one."""
        names: list[str] = []
        for name in type(self).model_fields:
            value = getattr(self, name)
            if name in Law.model_fields or name in ("family", "state") or value is None:
                continue
            parts = isinstance(value, Record) and not isinstance(
                value, ByFiling | FederalTaxDeducted
            )
            names += [f"{name}.{one}" for one in type(value).model_fields] if parts else [name]
        return names


class Bracket(Record):
    start: Dollars  # yearly income from which the rate applies
    rate: Share


class ByFiling[T](Record):
    """One value for each way of filing."""

    single: T
    married: T
    head: T

    def in_order(self) -> list[T]:
        return [getattr(self, filing.name.lower()) for filing in Filing]


def _ascending(brackets: tuple[Bracket, ...]) -> tuple[Bracket, ...]:
    if not brackets or brackets[0].start != 0:
        raise ValueError("a schedule starts at zero")
    if any(high.start <= low.start for low, high in pairwise(brackets)):
        raise ValueError("a schedule lists its starting incomes from lowest to highest")
    return brackets


class IncomeTax(Law):
    """A yearly income tax: a standard deduction, then rates that rise with income."""

    brackets: ByFiling[tuple[Bracket, ...]] | None
    standard_deduction: ByFiling[Dollars] | None

    @model_validator(mode="after")
    def _check_schedules(self) -> Self:
        for schedule in self.brackets.in_order() if self.brackets else ():
            _ascending(schedule)
        return self


class ChildCredit(Record):
    amount: Dollars  # per child
    refundable: Dollars  # per child, at most
    earnings_floor: Dollars
    earnings_rate: Share
    fade_start: ByFiling[Dollars]
    fade_rate: Share


class EarnedIncomeCredit(Record):
    """Each list runs over 0, 1, 2 and 3 or more children."""

    rate: tuple[Share, Share, Share, Share]
    earnings: tuple[Dollars, Dollars, Dollars, Dollars]  # at which the credit is largest
    fade_start: ByFiling[tuple[Dollars, Dollars, Dollars, Dollars]]
    fade_rate: tuple[Share, Share, Share, Share]


class Payroll(Record):
    """Rates include the employer's share."""

    social_security_rate: Share
    social_security_cap: Dollars
    medicare_rate: Share


class SocialSecurityTaxed(Record):
    """From each income on, the share of what is above it that is added to taxable income."""

    start: ByFiling[tuple[Dollars, Dollars]]
    share: tuple[Share, Share]


class FederalTax(IncomeTax):
    family: Literal["federal_tax"]
    dividend_brackets: ByFiling[tuple[Bracket, Bracket, Bracket]] | None
    business_deduction: Share | None
    social_security_taxed: SocialSecurityTaxed | None
    child_credit: ChildCredit | None
    earned_income_credit: EarnedIncomeCredit | None
    payroll: Payroll | None
    corporate_rate: Share | None

    @model_validator(mode="after")
    def _check_dividends(self) -> Self:
        schedules = self.dividend_brackets.in_order() if self.dividend_brackets else []
        for schedule in schedules:
            _ascending(schedule)
        if len({tuple(one.rate for one in schedule) for schedule in schedules}) > 1:
            raise ValueError("the rates on dividends are the same for every way of filing")
        return self


class FederalTaxDeducted(Record):
    """The part of the federal tax they owe that people take off their income. Zero in most
    states. at_most is empty where there is no limit."""

    share: ByFiling[Share]
    at_most: ByFiling[Dollars | None]


class StateTax(IncomeTax):
    family: Literal["state_tax"]
    state: StateCode
    personal_exemption: ByFiling[Dollars] | None  # off income, for adults
    personal_credit: ByFiling[Dollars] | None  # off the tax, for adults, down to zero
    federal_tax_deducted: FederalTaxDeducted | None
    taxes_unemployment_benefits: bool | None


class UnemploymentBenefit(Law):
    family: Literal["unemployment_benefit"]
    state: StateCode
    share_of_weekly_wage: Share | None
    minimum_weekly: Dollars | None
    maximum_weekly: Dollars | None
    maximum_weeks: Annotated[int, Field(gt=0)] | None


class Retirement(Law):
    """The monthly benefit is a falling share of past monthly pay, cut for claiming early."""

    family: Literal["retirement"]
    early_age: int | None
    early_share: Share | None
    bends: tuple[Dollars, Dollars] | None  # monthly pay at which the share falls
    shares: tuple[Share, Share, Share] | None


class MinimumWage(Law):
    family: Literal["minimum_wage"]
    state: StateCode
    hourly: Dollars | None


# Where each kind of law lives, and the source that stands for it in the data manifest.
FAMILIES: dict[type[Law], tuple[str, str]] = {
    FederalTax: ("tax/federal.yaml", "rules_tax"),
    StateTax: ("tax/state_{state}.yaml", "rules_tax"),
    UnemploymentBenefit: ("ui/{state}.yaml", "rules_ui"),
    Retirement: ("ssa.yaml", "rules_ssa"),
    MinimumWage: ("pay/{state}.yaml", "rules_pay"),
}
_BY_NAME = {get_args(family.model_fields["family"].annotation)[0]: family for family in FAMILIES}


def read_law(path: Path) -> Law:
    """Read and check one file. Its name must match the kind of law and state inside it."""
    content = yaml.safe_load(path.read_text())
    if not isinstance(content, dict) or content.get("family") not in _BY_NAME:
        raise LawError(f"{path}: family must be one of {', '.join(sorted(_BY_NAME))}")
    law = _BY_NAME[content["family"]].model_validate(content)
    expected = FAMILIES[type(law)][0].format(state=getattr(law, "state", ""))
    if not path.as_posix().endswith(f"/{expected}"):
        raise LawError(f"{path} should be called {expected}")
    return law


def read_laws(folder: Path) -> tuple[Law, ...]:
    """Every law file in a folder."""
    return tuple(read_law(path) for path in sorted(folder.rglob("*.yaml")))


def unfinished(laws: Sequence[Law], states: Sequence[str]) -> list[str]:
    """Files still to be written or completed before a real run."""
    ready = {_place(law) for law in laws if not law.placeholder}
    wanted = [
        place.format(state=state)
        for place, _ in FAMILIES.values()
        for state in (states if "{state}" in place else [""])
    ]
    return [place for place in wanted if place not in ready]


def _place(law: Law) -> str:
    return FAMILIES[type(law)][0].format(state=getattr(law, "state", ""))


# --- arrays for the engine ---


def rules_arrays(
    laws: Sequence[Law], states: Sequence[str], price_parities: FloatArray
) -> RulesArrays:
    """Every law as the engine reads it. price_parities: [S, AreaType], national average 1."""
    if todo := unfinished(laws, states):
        raise LawError(f"{len(todo)} law files aren't ready, starting with {', '.join(todo[:3])}")
    by_place: Mapping[str, Any] = {_place(law): law for law in laws}
    federal, retirement = by_place["tax/federal.yaml"], by_place["ssa.yaml"]
    taxes = [by_place[f"tax/state_{state}.yaml"] for state in states]
    benefits = [by_place[f"ui/{state}.yaml"] for state in states]
    pay = [by_place[f"pay/{state}.yaml"] for state in states]

    schedules = [tax.brackets.in_order() for tax in (federal, *taxes)]
    longest = max(len(brackets) for by_filing in schedules for brackets in by_filing)
    starts = np.array([[_starts(b, longest) for b in by_filing] for by_filing in schedules])
    rates = np.array([[_rates(b, longest) for b in by_filing] for by_filing in schedules])
    deductions = np.array([tax.standard_deduction.in_order() for tax in (federal, *taxes)])
    exemptions = np.array([tax.personal_exemption.in_order() for tax in taxes])
    limits = [tax.federal_tax_deducted.at_most.in_order() for tax in taxes]
    dividends, benefits_taxed = federal.dividend_brackets, federal.social_security_taxed
    child, earned, payroll = federal.child_credit, federal.earned_income_credit, federal.payroll

    def one(value: float) -> FloatArray:
        return np.array(float(value))

    return RulesArrays(
        price_parities=price_parities,
        min_wage=np.array([float(law.hourly) for law in pay]),
        ui_share=np.array([float(law.share_of_weekly_wage) for law in benefits]),
        ui_min=np.array([float(law.minimum_weekly) for law in benefits]),
        ui_max=np.array([float(law.maximum_weekly) for law in benefits]),
        ui_weeks=np.array([law.maximum_weeks for law in benefits], dtype=np.int64),
        ui_taxed_by_state=np.array([law.taxes_unemployment_benefits for law in taxes]),
        federal_start=starts[0],
        federal_rate=rates[0],
        federal_deduction=deductions[0],
        federal_dividend_start=np.array([[b.start for b in one] for one in dividends.in_order()]),
        federal_dividend_rate=np.array([bracket.rate for bracket in dividends.single]),
        business_deduction=one(federal.business_deduction),
        benefits_taxed_start=np.array(benefits_taxed.start.in_order()),
        benefits_taxed_share=np.array(benefits_taxed.share),
        state_start=starts[1:],
        state_rate=rates[1:],
        state_deduction=deductions[1:] + exemptions,
        state_credit=np.array([tax.personal_credit.in_order() for tax in taxes]),
        state_federal_share=np.array([tax.federal_tax_deducted.share.in_order() for tax in taxes]),
        state_federal_most=np.array(
            [[NO_LIMIT if one is None else one for one in row] for row in limits]
        ),
        social_security_rate=one(payroll.social_security_rate),
        social_security_cap=one(payroll.social_security_cap),
        medicare_rate=one(payroll.medicare_rate),
        child_credit=one(child.amount),
        child_credit_refundable=one(child.refundable),
        child_credit_earnings_floor=one(child.earnings_floor),
        child_credit_earnings_rate=one(child.earnings_rate),
        child_credit_fade_start=np.array(child.fade_start.in_order()),
        child_credit_fade_rate=one(child.fade_rate),
        eitc_rate=np.array(earned.rate),
        eitc_earnings=np.array(earned.earnings),
        eitc_fade_start=np.array(earned.fade_start.in_order()),
        eitc_fade_rate=np.array(earned.fade_rate),
        pension_age=np.array(retirement.early_age, dtype=np.int64),
        pension_bends=np.array(retirement.bends),
        pension_rates=np.array(retirement.shares),
        pension_early_share=one(retirement.early_share),
    )


def _starts(brackets: tuple[Bracket, ...], length: int) -> list[float]:
    """Pad with incomes nobody reaches."""
    return [b.start for b in brackets] + [NO_LIMIT] * (length - len(brackets))


def _rates(brackets: tuple[Bracket, ...], length: int) -> list[float]:
    return [b.rate for b in brackets] + [brackets[-1].rate] * (length - len(brackets))
