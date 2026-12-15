"""Invented behaviour for the toy economy. Households differ only by savings cushion."""

import numpy as np
from ripple_engine.conventions import CategoryGroup, CompanyChoice, Situation, TypeKey
from ripple_engine.types import PolicyArrays

LEVELS = np.array([0.8, 1.0, 1.2])  # low, central and high, times the central value

COMPANY = np.array([0.3, 0.3, 0.4, 0.5, 0.1, 0.1, 0.2])

# One row for each cushion band, from under a month of fixed costs to over six.
CUTS = np.array([0.5, 0.4, 0.25, 0.1])  # of eating out, travel and big purchases
SPENT = np.array([0.8, 0.6, 0.4, 0.2])  # of a lasting rise in income
LOWEST_PAY = np.array([0.8, 0.85, 0.9, 0.95])  # accepted at first, as a share of old pay
PAY_DROP_A_QUARTER = np.array([0.05, 0.04, 0.03, 0.02])
LAID_OFF = (Situation.MAIN_EARNER_LAID_OFF, Situation.SECOND_EARNER_LAID_OFF)
DEEP = (
    CategoryGroup.EATING_OUT,
    CategoryGroup.TRAVEL_AND_ENTERTAINMENT,
    CategoryGroup.BIG_PURCHASES,
)
CHANCES = {
    "retrain": 0.1,
    "move": 0.05,
    "early_claim": 0.2,
    "partner_more_hours": 0.3,
    "partner_start_search": 0.1,
}


def toy_policies() -> PolicyArrays:
    rows, situations = 4, len(Situation)
    company = np.tile(COMPANY[:, None] * LEVELS, (3, 1, 1))
    company[:, : CompanyChoice.PRICES] = COMPANY[: CompanyChoice.PRICES, None]

    keys = np.full((rows, len(TypeKey)), -1)
    keys[:, TypeKey.CUSHION] = np.arange(rows)

    cut = np.zeros((rows, situations, 6, 4, 3))
    for situation in LAID_OFF:
        cut[:, situation] = (CUTS / 2)[:, None, None, None] * LEVELS
        cut[:, situation, DEEP] = CUTS[:, None, None, None] * LEVELS
    cut[:, Situation.HOURS_OR_PAY_CUT] = cut[:, Situation.MAIN_EARNER_LAID_OFF] / 2

    spend = np.zeros((rows, situations, 4, 3))
    spend[:, Situation.REGULAR_PAYMENT] = SPENT[:, None, None] * LEVELS

    reservation = np.ones((rows, situations, 8, 3))
    stop = np.zeros((rows, situations, 8, 3))
    quarters = np.arange(8)
    for situation in LAID_OFF:
        path = LOWEST_PAY[:, None] - PAY_DROP_A_QUARTER[:, None] * quarters
        reservation[:, situation] = path[:, :, None]
        stop[:, situation] = (0.02 + 0.01 * quarters)[None, :, None] * LEVELS

    chances = {}
    for name, chance in CHANCES.items():
        chances[name] = np.zeros((rows, situations, 3))
        for situation in LAID_OFF:
            chances[name][:, situation] = chance * LEVELS
    return PolicyArrays(
        company=company,
        type_keys=keys,
        cut_share=cut,
        spend_share=np.minimum(spend, 1.0),
        reservation=reservation,
        stop_search=stop,
        **chances,
    )
