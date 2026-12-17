"""What households and companies receive and pay in one quarter.

Dimension letters: H households, P adults, I industries.
"""

from dataclasses import dataclass

from ripple_engine.conventions import FloatArray, Unit
from ripple_engine.types import ArrayBundle, array


@dataclass(frozen=True, eq=False)
class HouseholdFlows(ArrayBundle):
    """What each household receives and pays before it spends anything. `pay` is by person."""

    pay: FloatArray = array("P", unit=Unit.DOLLARS_PER_QUARTER)
    wages: FloatArray = array("H", unit=Unit.DOLLARS_PER_QUARTER)
    unemployment: FloatArray = array("H", unit=Unit.DOLLARS_PER_QUARTER)
    other_benefits: FloatArray = array("H", unit=Unit.DOLLARS_PER_QUARTER)
    payments: FloatArray = array("H", unit=Unit.DOLLARS_PER_QUARTER)
    dividends: FloatArray = array("H", unit=Unit.DOLLARS_PER_QUARTER)
    private: FloatArray = array("H", unit=Unit.DOLLARS_PER_QUARTER)
    own_rent: FloatArray = array("H", unit=Unit.DOLLARS_PER_QUARTER)
    other_means: FloatArray = array("H", unit=Unit.DOLLARS_PER_QUARTER)  # negative: paid
    debt_payments: FloatArray = array("H", unit=Unit.DOLLARS_PER_QUARTER)
    plan_savings: FloatArray = array("H", unit=Unit.DOLLARS_PER_QUARTER)
    federal_tax: FloatArray = array("H", unit=Unit.DOLLARS_PER_QUARTER)
    state_tax: FloatArray = array("H", unit=Unit.DOLLARS_PER_QUARTER)
    payroll_tax: FloatArray = array("H", unit=Unit.DOLLARS_PER_QUARTER)
    lasting_change: FloatArray = array("H", unit=Unit.DOLLARS_PER_QUARTER)  # after tax

    @property
    def disposable(self) -> FloatArray:
        received = self.wages + self.unemployment + self.other_benefits + self.payments
        taxes = self.federal_tax + self.state_tax + self.payroll_tax
        owned = self.dividends + self.private + self.own_rent + self.other_means
        return received + owned - taxes - self.debt_payments - self.plan_savings


@dataclass(frozen=True, eq=False)
class CompanyFlows(ArrayBundle):
    """What companies pay out of last quarter's profits, and this quarter's wages."""

    wages: FloatArray = array("I", unit=Unit.DOLLARS_PER_QUARTER)
    corporate_tax: FloatArray = array("I", unit=Unit.DOLLARS_PER_QUARTER)
    dividends: FloatArray = array("I", unit=Unit.DOLLARS_PER_QUARTER)
    retained: FloatArray = array("I", unit=Unit.DOLLARS_PER_QUARTER)
    subsidy: FloatArray = array("I", unit=Unit.DOLLARS_PER_QUARTER)
