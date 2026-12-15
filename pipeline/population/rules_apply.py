"""What unemployment benefit every worker would get, under the law of their state."""

import numpy as np
from ripple_engine.conventions import WEEKS_PER_QUARTER, FloatArray, Status
from ripple_engine.government import weekly_benefit
from ripple_engine.types import IntArray, RulesArrays


def benefit_if_laid_off(
    cash_pay: FloatArray, state: IntArray, status: IntArray, rules: RulesArrays
) -> FloatArray:
    """Dollars a week, [P]. People without a job to lose get none. cash_pay: a quarter's wages."""
    weekly = weekly_benefit(cash_pay / WEEKS_PER_QUARTER, state, rules, 1.0)
    paid: FloatArray = np.where(status == Status.EMPLOYED, weekly, 0.0)
    return paid
