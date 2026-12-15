"""Units, codes, tolerances and id formats shared by every module.

This is the only engine file allowed to contain numbers other than 0 and 1: unit
conversions, numerical tolerances, limits on scenario controls and the fixed codes of the
enumerations. Economic parameters never belong here.
"""

import math
import re
from enum import IntEnum, StrEnum

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]

# --- unit conversions ---

QUARTERS_PER_YEAR = 4
MONTHS_PER_QUARTER = 3
WEEKS_PER_QUARTER = 13

# --- tolerances ---

MONEY_TOLERANCE_DOLLARS = 1.0
MONEY_TOLERANCE_RELATIVE = 1e-9
POPULATION_TOLERANCE_RELATIVE = 1e-9
SHARES_TOLERANCE = 1e-12
RUNTIME_TOLERANCE_RELATIVE = 1e-9
BASELINE_OUTPUT_TOLERANCE_RELATIVE = 0.005
BASELINE_EMPLOYMENT_TOLERANCE_RELATIVE = 0.01
LOWEST_PLAUSIBLE_PRICE = 0.01  # a target below this is a bug, not economics

# --- limits on what a scenario may ask for ---

MAX_HORIZON_QUARTERS = 20
YEARS_TO_PEAK_LIMITS = (1.0, 10.0)
AI_COST_SCALE_LIMITS = (0.5, 2.0)
BENEFIT_SCALE_LIMITS = (0.5, 2.0)
HIGHEST_CORPORATE_TAX_RATE = 0.41
MAX_SCENARIO_BYTES = 100_000  # stops a tiny link from unpacking into something enormous

# --- how numbers are written in explanations ---

MAX_NARRATION_WORDS = 120
CENTRAL_FIGURES = 3  # significant figures for a single value
RANGE_FIGURES = 2  # and for the ends of a range
PERCENT = 100
LARGE_NUMBERS = ((1e12, "trillion"), (1e9, "billion"), (1e6, "million"))
TOP_CAUSES = 3
TOP_ASSUMPTIONS = 2

MIDPOINT = 0.5  # halfway along

ENGINE_VERSION = "0.1.0"

NO_INDEX = -1
"""Stored where a person has no industry or occupation. Mask it before indexing: NumPy
would otherwise read it as the last row."""


class Unit(StrEnum):
    """What a stored array's values measure."""

    DOLLARS_PER_QUARTER = "dollars per quarter"
    DOLLARS_PER_WEEK = "dollars per week"
    DOLLARS = "dollars"
    PRICE_INDEX = "index, base year = 1"
    HOURS_PER_QUARTER = "hours per quarter"
    WEEKS = "weeks"
    QUARTERS = "quarters"
    YEARS = "years"
    COUNT = "count"
    FRACTION = "fraction"
    CODE = "code"
    FLAG = "flag"


class SourceType(StrEnum):
    """The only kinds of evidence a data source may be."""

    STATISTICAL_MICRODATA = "statistical_microdata"
    STATISTICAL_TABLE = "statistical_table"
    ADMINISTRATIVE = "administrative"
    LAW = "law"
    PRICE_LIST = "price_list"
    RIPPLE_MEASUREMENT = "ripple_measurement"


class Status(IntEnum):
    """What an adult is doing this quarter."""

    EMPLOYED = 0
    UNEMPLOYED = 1
    RETRAINING = 2
    GIG_PART_TIME = 3
    OUT_OF_WORKFORCE = 4
    RETIRED = 5


class Tenure(IntEnum):
    """How a household holds its home."""

    RENT = 0
    OWN_MORTGAGE = 1
    OWN_OUTRIGHT = 2


class AreaType(IntEnum):
    """Where a household lives."""

    CITY = 0
    SUBURB = 1
    RURAL = 2


class HouseholdKind(IntEnum):
    """Who a household is made up of."""

    SINGLE = 0
    COUPLE = 1
    SINGLE_PARENT = 2
    COUPLE_PARENTS = 3
    OTHER = 4


class RandomStream(IntEnum):
    """One random stream per module. Never renumber these: it would change every result."""

    FIRMS = 0
    MATCHING = 1
    HOUSEHOLDS = 2


class Sector(IntEnum):
    """The four sectors of the accounts."""

    HOUSEHOLDS = 0
    FIRMS = 1
    GOVERNMENT = 2
    REST_OF_WORLD = 3


class Situation(IntEnum):
    """Events a household may need to respond to."""

    MAIN_EARNER_LAID_OFF = 0
    SECOND_EARNER_LAID_OFF = 1
    HOURS_OR_PAY_CUT = 2
    BENEFITS_ENDING = 3
    PRICES_FALL = 4
    ONE_OFF_PAYMENT = 5
    REGULAR_PAYMENT = 6
    TAX_CHANGE = 7
    LOWER_PAID_OFFER = 8
    RETRAINING_AVAILABLE = 9


class ValueAdded(IntEnum):
    """Columns of the value-added table."""

    COMPENSATION = 0
    OPERATING_SURPLUS = 1
    PRODUCTION_TAXES = 2
    OTHER = 3


class FinalDemand(IntEnum):
    """Columns of the final-demand table. Imports are stored as negative amounts."""

    CONSUMPTION = 0
    INVESTMENT = 1
    GOVERNMENT = 2
    EXPORTS = 3
    IMPORTS = 4
    INVENTORIES = 5


class ActivityStatus(IntEnum):
    """How the time AI saves on a work activity is known."""

    TESTED = 0
    REASONED = 1
    PHYSICAL = 2  # needs hands or presence, so software saves nothing


class Level(IntEnum):
    """Columns of arrays that carry a range."""

    LOW = 0
    CENTRAL = 1
    HIGH = 2


class ChildAge(IntEnum):
    """Columns of the children-by-age count."""

    AGE_0_TO_4 = 0
    AGE_5_TO_12 = 1
    AGE_13_TO_17 = 2


INCOME_FIFTHS = 5
SERIES_MAX_DIMENSIONS = 2  # quarter, then optionally one slice

# --- id and version formats ---

DATA_VERSION_PATTERN = r"^\d{4}\.\d+$"
MEASUREMENT_VERSION_PATTERN = r"^\d+\.\d+$"
ENGINE_VERSION_PATTERN = r"^\d+\.\d+\.\d+$"
QUARTER_LABEL_PATTERN = r"^(\d{4})Q([1-4])$"
DOTTED_ID_PATTERN = r"^[a-z0-9_-]+(\.[a-z0-9_-]+)+$"


def annual_to_quarterly[T: (float, FloatArray)](annual: T) -> T:
    """quarterly = annual / 4, for a flow in dollars or hours a year."""
    return annual / QUARTERS_PER_YEAR


def monthly_to_quarterly[T: (float, FloatArray)](monthly: T) -> T:
    """quarterly = monthly x 3, for a flow in dollars a month."""
    return monthly * MONTHS_PER_QUARTER


def weekly_to_quarterly[T: (float, FloatArray)](weekly: T) -> T:
    """quarterly = weekly x 13, for a flow in dollars or hours a week."""
    return weekly * WEEKS_PER_QUARTER


def quarter_label(start: str, quarter: int) -> str:
    """Display label of a quarter index, such as "2028Q2" for quarter 5 from "2027Q1"."""
    match = re.fullmatch(QUARTER_LABEL_PATTERN, start)
    if match is None:
        raise ValueError(f"start must look like 2027Q1, got {start!r}")
    if quarter < 0:
        raise ValueError(f"quarter must be 0 or more, got {quarter}")
    year, quarter_of_year = int(match[1]), int(match[2])
    extra_years, index = divmod(quarter_of_year - 1 + quarter, QUARTERS_PER_YEAR)
    return f"{year + extra_years}Q{index + 1}"


def money_balances(gap: float, scale: float) -> bool:
    """Whether |gap| <= max($1, 1e-9 x |scale|).

    gap: dollars that should be zero. scale: the size of the amounts compared, in dollars.
    Invariant: a gap or scale that isn't finite never balances.
    """
    if not (math.isfinite(gap) and math.isfinite(scale)):
        return False
    return abs(gap) <= max(MONEY_TOLERANCE_DOLLARS, MONEY_TOLERANCE_RELATIVE * abs(scale))


def weighted_total(weights: FloatArray, values: FloatArray) -> float:
    """National total: sum(weight x value).

    weights: real households or people per record. values: same shape, any unit.
    Invariant: doubling every weight doubles the total.
    """
    if weights.shape != values.shape:
        raise ValueError(f"weights and values differ in shape: {weights.shape}, {values.shape}")
    return float(np.sum(weights * values))


def trace_id(*parts: str) -> str:
    """Dotted lowercase id, general to specific; industry and occupation codes are lowercased."""
    joined = ".".join(parts).lower()
    if len(joined.split(".")) != len(parts) or not re.fullmatch(DOTTED_ID_PATTERN, joined):
        raise ValueError(f"not a valid trace id: {parts!r}")
    return joined
