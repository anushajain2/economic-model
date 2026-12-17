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

FEWEST_SIMILAR = 30  # records, before "households like this one" drops a detail
MIDDLE_FIFTH = 2  # of the five income groups, counting from 0

# --- uncertainty ---

LIKELY_RANGE = (10.0, 90.0)  # percentiles
BROWSER_RUNS, BROWSER_HOUSEHOLDS = 64, 15_000
PRESET_RUNS = 2_000
NOISE_SEEDS = 5
LARGEST_NOISE = 0.05  # of the likely range's width
BETA_PEAK = 4.0  # how strongly a beta distribution gathers around its central value
BETA_GRID = 2_001  # points used to turn its density into shares
POOR_FIT = 0.5  # below this share explained, a straight line doesn't describe the result
TOP_DRIVERS = 5
ACTIVITY_KIND_PARTS = 3  # of an activity code, which name the broad kind of work

ENGINE_VERSION = "0.1.0"

NO_INDEX = -1
"""Stored where a person has no industry or occupation. Mask it before indexing: NumPy
would otherwise read it as the last row."""


class Unit(StrEnum):
    """What a stored array's values measure."""

    DOLLARS_PER_QUARTER = "dollars per quarter"
    DOLLARS_PER_YEAR = "dollars per year"
    DOLLARS_PER_MONTH = "dollars per month"
    DOLLARS_PER_WEEK = "dollars per week"
    DOLLARS_PER_HOUR = "dollars per hour"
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


class CompanyChoice(IntEnum):
    """Columns of the company policy table."""

    LAYOFFS = 0
    FREEZES = 1
    REDEPLOYMENT = 2
    PRICES = 3
    RAISES = 4
    INVESTMENT = 5
    TAX_RESPONSE = 6  # percent less investment when tax cuts after-tax profit by 1%


class CategoryGroup(IntEnum):
    """What kind of spending a category is. Only the first six can be cut within a year."""

    EATING_OUT = 0
    TRAVEL_AND_ENTERTAINMENT = 1
    BIG_PURCHASES = 2
    OTHER_FLEXIBLE = 3
    GROCERIES = 4
    TRANSPORT = 5
    HOUSING = 6
    OTHER_COMMITTED = 7


class Filing(IntEnum):
    """How a household files its income tax."""

    SINGLE = 0
    MARRIED = 1
    HEAD = 2


class TypeKey(IntEnum):
    """What a household type is made of: the columns of the policy table's keys."""

    KIND = 0
    YOUNGEST_CHILD = 1
    AGE = 2
    INCOME_FIFTH = 3
    CUSHION = 4
    TENURE = 5
    AREA = 6
    OCCUPATION_GROUP = 7


class Searcher(IntEnum):
    """How widely someone can look for work."""

    USUAL = 0
    RETRAINED = 1
    OWN_OCCUPATION = 2  # only when job switching is turned off to see what it contributes


class DisplacedPath(IntEnum):
    """Where people who were laid off have ended up."""

    SIMILAR_PAY = 0
    LOWER_PAY = 1
    RETRAINING = 2
    GIG = 3
    MOVED = 4
    LEFT_WORKFORCE = 5
    RETIRED = 6
    SEARCHING = 7


# Keys of numbers that aren't split by anything in the data: code and label.
FIXED_KEYS = {
    "fifth": (
        ("1", "lowest-income fifth"),
        ("2", "second fifth"),
        ("3", "middle fifth"),
        ("4", "fourth fifth"),
        ("5", "highest-income fifth"),
    ),
    "kind": (
        ("single", "single adults"),
        ("couple", "couples without children"),
        ("single_parent", "single parents"),
        ("couple_parents", "couples with children"),
        ("other", "other households"),
    ),
    "path": (
        ("similar_pay", "in a job with similar pay"),
        ("lower_pay", "in a job with lower pay"),
        ("retraining", "retraining"),
        ("gig", "in gig or part-time work"),
        ("moved", "in a job in another state"),
        ("left_workforce", "no longer looking"),
        ("retired", "retired"),
        ("searching", "still looking"),
    ),
}

FLEXIBLE_GROUPS = 6
NO_CHILD = 0  # youngest child: none, then the bands of `ChildAge`
AGE_BANDS = (30, 45, 62)  # lowest age of each band after the first
CUSHION_BANDS = (1.0, 3.0, 6.0)  # months of fixed costs that savings cover
PLAN_QUARTERS = 4  # quarters a spending plan covers; later ones repeat the last
SPELL_QUARTERS = 8  # quarters out of work a job-search plan covers
MARRIED = 0  # code for adults whose husband or wife lives with them
COUPLE = 2
BENEFITS_COUNTED = 0.5  # of Social Security, when the law decides how much of it is taxed
BENEFIT_TAX_STEPS = 2
DIVIDEND_RATES = 3  # rates of federal tax on dividends
MAX_EITC_CHILDREN = 3
PENSION_BENDS = 2  # pay levels at which the Social Security formula changes

# Random numbers per person and quarter, by what they decide.
LAYOFF_DRAWS = 2
CHURN_DRAWS = 2
MATCHING_DRAWS = CHURN_DRAWS + 4
CHOICE_DRAWS = 5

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


def normal_share(value: FloatArray) -> FloatArray:
    """Share of a standard normal distribution below each value: (1 + erf(x / sqrt 2)) / 2."""
    flat = [math.erf(one) for one in (value / math.sqrt(2)).ravel().tolist()]
    found: FloatArray = (1 + np.array(flat).reshape(value.shape)) / 2
    return found


def trace_id(*parts: str) -> str:
    """Dotted lowercase id, general to specific; industry and occupation codes are lowercased."""
    joined = ".".join(parts).lower()
    if len(joined.split(".")) != len(parts) or not re.fullmatch(DOTTED_ID_PATTERN, joined):
        raise ValueError(f"not a valid trace id: {parts!r}")
    return joined
