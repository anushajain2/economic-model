"""Codes that several household surveys share once they are tidied."""

import numpy as np
import pandas as pd
from ripple_engine.conventions import HouseholdKind, Tenure

ADULT = 18
PRIVATE, STATE_OR_LOCAL, FEDERAL = range(3)  # who someone works for
NO_DIPLOMA, HIGH_SCHOOL, SOME_COLLEGE, DEGREE = range(4)


def kind_of(partner: pd.Series, children: pd.Series, other_adults: pd.Series) -> pd.Series:
    """Household kind. other_adults: adults besides the main one and any partner."""
    parents = children > 0
    return pd.Series(
        np.select(
            [other_adults > 0, partner & parents, partner, parents],
            [
                HouseholdKind.OTHER,
                HouseholdKind.COUPLE_PARENTS,
                HouseholdKind.COUPLE,
                HouseholdKind.SINGLE_PARENT,
            ],
            HouseholdKind.SINGLE,
        ).astype("int64"),
        index=partner.index,
    )


def tenure_of(owner: pd.Series, mortgage: pd.Series) -> pd.Series:
    owned = [Tenure.OWN_MORTGAGE, Tenure.OWN_OUTRIGHT]
    codes = np.select([owner & mortgage, owner], owned, Tenure.RENT)
    return pd.Series(codes.astype("int64"), index=owner.index)
