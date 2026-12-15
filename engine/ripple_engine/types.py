"""Data contracts between modules: arrays, snapshot, parameter registry and run results.

Every array field declares its dimensions, unit and number type once, in `array(...)`.
Creating a bundle checks number types and takes a read-only copy; a `Snapshot` also
checks every size, unit and code against its metadata. Dimension letters: I industries,
O occupations, D activities, T tasks, S states, K spending categories, H households,
P adults.
"""

import re
from collections import Counter
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field, fields
from enum import StrEnum
from functools import cached_property
from typing import Annotated, Any, Literal, Self

import numpy as np
import numpy.typing as npt
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    RootModel,
    StrictFloat,
    StringConstraints,
    model_validator,
)

from ripple_engine.conventions import (
    DATA_VERSION_PATTERN,
    DOTTED_ID_PATTERN,
    ENGINE_VERSION_PATTERN,
    INCOME_FIFTHS,
    MEASUREMENT_VERSION_PATTERN,
    NO_INDEX,
    SERIES_MAX_DIMENSIONS,
    SHARES_TOLERANCE,
    ActivityStatus,
    AreaType,
    ChildAge,
    FinalDemand,
    FloatArray,
    HouseholdKind,
    Level,
    Situation,
    SourceType,
    Status,
    Tenure,
    Unit,
    ValueAdded,
)

IntArray = npt.NDArray[np.int64]
BoolArray = npt.NDArray[np.bool_]
Dim = str | int


class ContractError(ValueError):
    """Data doesn't match what modules have agreed to exchange."""


class UnknownParameterError(LookupError):
    """A parameter id that isn't in the registry."""


# --- checks ---


def check_shape(name: str, array: npt.NDArray[Any], expected: tuple[int, ...]) -> None:
    """Raise unless `array` has exactly the expected shape."""
    if array.shape != expected:
        raise ContractError(f"{name} has shape {array.shape}, expected {expected}")


def check_finite(name: str, array: npt.NDArray[Any]) -> None:
    """Raise if any value is infinite or not a number."""
    if not np.isfinite(array).all():
        raise ContractError(f"{name} contains values that aren't finite")


def check_shares(name: str, shares: FloatArray) -> None:
    """Raise unless shares are non-negative and sum to 1 along the last dimension."""
    if (shares < 0).any():
        raise ContractError(f"{name} has negative shares")
    gap = float(np.abs(shares.sum(axis=-1) - 1).max(initial=0))
    if not gap <= SHARES_TOLERANCE:
        raise ContractError(f"{name} shares miss 1 by up to {gap}")


def check_codes(name: str, codes: IntArray, n_codes: int, lowest: int = 0) -> None:
    """Raise unless every code is between `lowest` and `n_codes` - 1."""
    if ((codes < lowest) | (codes >= n_codes)).any():
        raise ContractError(f"{name} has codes outside {lowest} to {n_codes - 1}")


def by_cell(values: FloatArray) -> FloatArray:
    """Values by industry, [I], as a column that applies to every occupation; [I, O] as is."""
    return values[:, None] if values.ndim == 1 else values


def read_only(array: npt.NDArray[Any]) -> npt.NDArray[Any]:
    """A copy nobody can write to, or the array itself if that is already true."""
    if array.flags.writeable or array.base is not None:
        array = array.copy()
        array.setflags(write=False)
    return array


# --- array bundles ---


class Kind(StrEnum):
    FLOAT = "float"
    INT = "int"
    BOOL = "bool"
    SPARSE = "sparse"


_DTYPES: dict[Kind, type[np.generic]] = {
    Kind.FLOAT: np.float64,
    Kind.INT: np.int64,
    Kind.BOOL: np.bool_,
    Kind.SPARSE: np.float64,
}


@dataclass(frozen=True)
class ArraySpec:
    """Dimensions, unit and number type of one array field."""

    dims: tuple[Dim, ...]
    unit: Unit
    kind: Kind

    @property
    def dtype(self) -> type[np.generic]:
        return _DTYPES[self.kind]


def array(*dims: Dim, unit: Unit, kind: Kind = Kind.FLOAT) -> Any:  # noqa: ANN401
    """Declare an array field, as `dataclasses.field` does for ordinary ones."""
    return field(metadata={"spec": ArraySpec(dims, unit, kind)})


def array_specs(bundle: type[Any]) -> dict[str, ArraySpec]:
    """Array fields of a bundle class, in the order they are declared."""
    return {f.name: f.metadata["spec"] for f in fields(bundle)}


@dataclass(frozen=True, eq=False)
class SparseMatrix:
    """A mostly-zero matrix as (row, column, value) entries; each cell appears at most once."""

    rows: IntArray
    cols: IntArray
    values: FloatArray
    shape: tuple[int, int]

    def __post_init__(self) -> None:
        for name in ("rows", "cols", "values"):
            object.__setattr__(self, name, read_only(getattr(self, name)))
            check_shape(f"sparse {name}", getattr(self, name), (self.rows.size,))
        n_rows, n_cols = self.shape
        check_codes("sparse rows", self.rows, n_rows)
        check_codes("sparse cols", self.cols, n_cols)
        if np.unique(self.rows * n_cols + self.cols).size != self.rows.size:
            raise ContractError("sparse matrix lists the same cell twice")


@dataclass(frozen=True, eq=False)
class ArrayBundle:
    """Base for groups of arrays: checks number types and dimensions, then freezes them."""

    def __post_init__(self) -> None:
        for name, spec in array_specs(type(self)).items():
            value = getattr(self, name)
            if spec.kind is Kind.SPARSE:
                if not isinstance(value, SparseMatrix):
                    raise ContractError(f"{name} must be a SparseMatrix")
                continue
            if value.dtype != spec.dtype:
                raise ContractError(f"{name} is {value.dtype}, expected {spec.dtype.__name__}")
            if value.ndim != len(spec.dims):
                raise ContractError(f"{name} has {value.ndim} dimensions, expected {spec.dims}")
            object.__setattr__(self, name, read_only(value))

    def check(self, group: str, sizes: Mapping[str, int]) -> None:
        """Raise unless every array has its declared shape and only finite values."""
        for name, spec in array_specs(type(self)).items():
            value = getattr(self, name)
            expected = tuple(sizes[d] if isinstance(d, str) else d for d in spec.dims)
            check_shape(f"{group}.{name}", value, expected)
            check_finite(f"{group}.{name}", value.values if spec.kind is Kind.SPARSE else value)


@dataclass(frozen=True, eq=False)
class EconomyArrays(ArrayBundle):
    """Who buys what from whom in the base year. `A` is supplier x buyer, per $ of output."""

    A: FloatArray = array("I", "I", unit=Unit.FRACTION)
    A_dom: FloatArray = array("I", "I", unit=Unit.FRACTION)
    va: FloatArray = array("I", len(ValueAdded), unit=Unit.DOLLARS_PER_QUARTER)
    final_demand: FloatArray = array("I", len(FinalDemand), unit=Unit.DOLLARS_PER_QUARTER)
    import_share: FloatArray = array("I", unit=Unit.FRACTION)
    payout: FloatArray = array("I", unit=Unit.FRACTION)


@dataclass(frozen=True, eq=False)
class LabourArrays(ArrayBundle):
    """Jobs, wages per worker, quits per quarter and usual hours."""

    emp: FloatArray = array("I", "O", unit=Unit.COUNT)
    wage: FloatArray = array("I", "O", unit=Unit.DOLLARS_PER_QUARTER)
    emp_state: FloatArray = array("S", "I", unit=Unit.COUNT)
    wage_state: FloatArray = array("S", "O", unit=Unit.DOLLARS_PER_QUARTER)
    quit_rate: FloatArray = array("I", unit=Unit.FRACTION)
    hours: FloatArray = array("O", unit=Unit.HOURS_PER_QUARTER)


@dataclass(frozen=True, eq=False)
class ExposureArrays(ArrayBundle):
    """How much working time AI can save, and what it costs."""

    task_weight: SparseMatrix = array("T", "O", unit=Unit.FRACTION, kind=Kind.SPARSE)
    task_activity: IntArray = array("T", unit=Unit.CODE, kind=Kind.INT)
    activity_saving: FloatArray = array("D", len(Level), unit=Unit.FRACTION)
    activity_status: IntArray = array("D", unit=Unit.CODE, kind=Kind.INT)
    limit_discount: SparseMatrix = array("T", "O", unit=Unit.FRACTION, kind=Kind.SPARSE)
    H: FloatArray = array("O", len(Level), unit=Unit.FRACTION)
    ai_cost_share: FloatArray = array("O", unit=Unit.FRACTION)
    kappa: FloatArray = array("I", unit=Unit.FRACTION)
    adoption_today: FloatArray = array("I", unit=Unit.FRACTION)


@dataclass(frozen=True, eq=False)
class HouseholdArrays(ArrayBundle):
    """Synthetic households (`hh_`) and their adults (`p_`), one row each."""

    hh_weight: FloatArray = array("H", unit=Unit.COUNT)
    hh_state: IntArray = array("H", unit=Unit.CODE, kind=Kind.INT)
    hh_area: IntArray = array("H", unit=Unit.CODE, kind=Kind.INT)
    hh_kind: IntArray = array("H", unit=Unit.CODE, kind=Kind.INT)
    hh_tenure: IntArray = array("H", unit=Unit.CODE, kind=Kind.INT)
    hh_children: IntArray = array("H", len(ChildAge), unit=Unit.COUNT, kind=Kind.INT)
    hh_income_fifth: IntArray = array("H", unit=Unit.CODE, kind=Kind.INT)  # 1 lowest, 5 highest
    hh_housing_cost: FloatArray = array("H", unit=Unit.DOLLARS_PER_QUARTER)
    hh_committed_other: FloatArray = array("H", unit=Unit.DOLLARS_PER_QUARTER)
    hh_flexible_budget: FloatArray = array("H", unit=Unit.DOLLARS_PER_QUARTER)
    hh_budget_shares: FloatArray = array("H", "K", unit=Unit.FRACTION)
    hh_liquid_savings: FloatArray = array("H", unit=Unit.DOLLARS)
    hh_credit_available: FloatArray = array("H", unit=Unit.DOLLARS)
    hh_min_debt_payment: FloatArray = array("H", unit=Unit.DOLLARS_PER_QUARTER)
    hh_retirement_savings: FloatArray = array("H", unit=Unit.DOLLARS)
    hh_equity_share: FloatArray = array("H", unit=Unit.FRACTION)
    p_household: IntArray = array("P", unit=Unit.CODE, kind=Kind.INT)
    p_age: IntArray = array("P", unit=Unit.YEARS, kind=Kind.INT)
    p_marital: IntArray = array("P", unit=Unit.CODE, kind=Kind.INT)
    p_education: IntArray = array("P", unit=Unit.CODE, kind=Kind.INT)
    p_status: IntArray = array("P", unit=Unit.CODE, kind=Kind.INT)
    p_occupation: IntArray = array("P", unit=Unit.CODE, kind=Kind.INT)
    p_industry: IntArray = array("P", unit=Unit.CODE, kind=Kind.INT)
    p_wage: FloatArray = array("P", unit=Unit.DOLLARS_PER_QUARTER)
    p_hours: FloatArray = array("P", unit=Unit.HOURS_PER_QUARTER)
    p_employer_insurance: BoolArray = array("P", unit=Unit.FLAG, kind=Kind.BOOL)
    p_ui_weekly: FloatArray = array("P", unit=Unit.DOLLARS_PER_WEEK)
    p_ui_weeks: IntArray = array("P", unit=Unit.WEEKS, kind=Kind.INT)

    def check(self, group: str, sizes: Mapping[str, int]) -> None:
        """Also raise on codes that point nowhere, negative weights or shares that miss 1."""
        super().check(group, sizes)
        if (self.hh_weight < 0).any():
            raise ContractError(f"{group}.hh_weight has negative weights")
        check_codes(f"{group}.hh_state", self.hh_state, sizes["S"])
        check_codes(f"{group}.hh_area", self.hh_area, len(AreaType))
        check_codes(f"{group}.hh_kind", self.hh_kind, len(HouseholdKind))
        check_codes(f"{group}.hh_tenure", self.hh_tenure, len(Tenure))
        check_codes(f"{group}.hh_income_fifth", self.hh_income_fifth, INCOME_FIFTHS + 1, lowest=1)
        check_shares(f"{group}.hh_budget_shares", self.hh_budget_shares)
        check_codes(f"{group}.p_household", self.p_household, sizes["H"])
        check_codes(f"{group}.p_status", self.p_status, len(Status))
        check_codes(f"{group}.p_occupation", self.p_occupation, sizes["O"], lowest=NO_INDEX)
        check_codes(f"{group}.p_industry", self.p_industry, sizes["I"], lowest=NO_INDEX)


@dataclass(frozen=True, eq=False)
class RulesArrays(ArrayBundle):
    """Price levels by place, relative to the national average."""

    price_parities: FloatArray = array("S", len(AreaType), unit=Unit.PRICE_INDEX)


@dataclass(frozen=True, eq=False)
class TransitionArrays(ArrayBundle):
    """Occupation moves (from x to) and the occupations retraining opens up."""

    transitions: SparseMatrix = array("O", "O", unit=Unit.FRACTION, kind=Kind.SPARSE)
    retrain_neighbours: SparseMatrix = array("O", "O", unit=Unit.FRACTION, kind=Kind.SPARSE)


@dataclass(frozen=True, eq=False)
class BridgeArrays(ArrayBundle):
    """Which industries each spending category buys from."""

    pce_to_industry: FloatArray = array("K", "I", unit=Unit.FRACTION)


@dataclass(frozen=True, eq=False)
class HouseholdState(ArrayBundle):
    """What changes about each household from quarter to quarter."""

    savings: FloatArray = array("H", unit=Unit.DOLLARS)
    credit_used: FloatArray = array("H", unit=Unit.DOLLARS)
    arrears: FloatArray = array("H", unit=Unit.DOLLARS)
    income: FloatArray = array("H", unit=Unit.DOLLARS_PER_QUARTER)
    spending: FloatArray = array("H", "K", unit=Unit.DOLLARS_PER_QUARTER)
    situations: BoolArray = array("H", len(Situation), unit=Unit.FLAG, kind=Kind.BOOL)


@dataclass(frozen=True, eq=False)
class PersonState(ArrayBundle):
    """What changes about each adult from quarter to quarter. `reservation` is the lowest
    acceptable pay as a share of old pay."""

    status: IntArray = array("P", unit=Unit.CODE, kind=Kind.INT)
    industry: IntArray = array("P", unit=Unit.CODE, kind=Kind.INT)
    occupation: IntArray = array("P", unit=Unit.CODE, kind=Kind.INT)
    state: IntArray = array("P", unit=Unit.CODE, kind=Kind.INT)
    wage: FloatArray = array("P", unit=Unit.DOLLARS_PER_QUARTER)
    hours: FloatArray = array("P", unit=Unit.HOURS_PER_QUARTER)
    quarters_out: IntArray = array("P", unit=Unit.QUARTERS, kind=Kind.INT)
    ui_weeks_left: IntArray = array("P", unit=Unit.WEEKS, kind=Kind.INT)
    reservation: FloatArray = array("P", unit=Unit.FRACTION)
    retraining_left: IntArray = array("P", unit=Unit.QUARTERS, kind=Kind.INT)


# --- metadata and snapshot ---

NonEmpty = Annotated[str, StringConstraints(min_length=1, strip_whitespace=True)]


class Record(BaseModel):
    """Base for validated records: unknown fields are errors and nothing can be reassigned."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)


class SnapshotVersions(Record):
    data: str = Field(pattern=DATA_VERSION_PATTERN)
    trials: str = Field(pattern=MEASUREMENT_VERSION_PATTERN)
    behaviour: str = Field(pattern=MEASUREMENT_VERSION_PATTERN)


class Versions(SnapshotVersions):
    """Everything needed to reproduce a result, besides its scenario and seed."""

    engine: str = Field(pattern=ENGINE_VERSION_PATTERN)


class CodeLabel(Record):
    code: NonEmpty
    label: NonEmpty


class SourceRecord(Record):
    id: NonEmpty
    title: NonEmpty
    source_type: SourceType
    release: NonEmpty
    sha256: dict[str, str]


class ArrayEntry(Record):
    """What one stored array holds and where it came from."""

    dims: tuple[Dim, ...]
    unit: Unit
    source_ids: tuple[NonEmpty, ...]
    placeholder: bool = False


Codes = Annotated[tuple[CodeLabel, ...], Field(min_length=1)]


class Meta(Record):
    """Codes in their fixed order, plus a description of every array in the snapshot."""

    versions: SnapshotVersions
    base_year: int
    placeholder: bool
    industries: Codes
    occupations: Codes
    activities: Codes
    tasks: Codes
    states: Codes
    spending_categories: Codes
    ai_supplier_mask: tuple[bool, ...]
    n_households: int = Field(gt=0)
    n_persons: int = Field(gt=0)
    sources: tuple[SourceRecord, ...]
    files: dict[str, str]
    arrays: dict[str, ArrayEntry]

    @property
    def sizes(self) -> dict[str, int]:
        """Length of every dimension letter."""
        return {
            "I": len(self.industries),
            "O": len(self.occupations),
            "D": len(self.activities),
            "T": len(self.tasks),
            "S": len(self.states),
            "K": len(self.spending_categories),
            "H": self.n_households,
            "P": self.n_persons,
        }

    @model_validator(mode="after")
    def _check_consistency(self) -> Self:
        for name in ("industries", "occupations", "activities", "tasks", "states"):
            _reject_duplicates(name, [item.code for item in getattr(self, name)])
        _reject_duplicates("spending_categories", [k.code for k in self.spending_categories])
        _reject_duplicates("sources", [source.id for source in self.sources])
        if len(self.ai_supplier_mask) != len(self.industries):
            raise ValueError("ai_supplier_mask needs one entry per industry")
        known = {source.id for source in self.sources}
        for name, entry in sorted(self.arrays.items()):
            if unknown := sorted(set(entry.source_ids) - known):
                raise ValueError(f"{name} names unknown sources {unknown}")
            if entry.placeholder and not self.placeholder:
                raise ValueError(f"{name} is a placeholder, so the snapshot must say so too")
        return self


def _reject_duplicates(name: str, ids: list[str]) -> None:
    if repeated := sorted(i for i, count in Counter(ids).items() if count > 1):
        raise ValueError(f"{name} repeats {repeated}")


@dataclass(frozen=True, eq=False)
class Snapshot:
    """The base-year economy. Creating one checks every array against the metadata."""

    meta: Meta
    economy: EconomyArrays
    labour: LabourArrays
    exposure: ExposureArrays
    households: HouseholdArrays
    rules: RulesArrays
    transitions: TransitionArrays
    bridge: BridgeArrays

    def __post_init__(self) -> None:
        sizes = self.meta.sizes
        for item in fields(self):
            if item.name == "meta":
                continue
            bundle: ArrayBundle = getattr(self, item.name)
            for name, spec in array_specs(type(bundle)).items():
                _check_described(f"{item.name}.{name}", spec, self.meta.arrays)
            bundle.check(item.name, sizes)
        check_codes("exposure.task_activity", self.exposure.task_activity, sizes["D"])
        status = self.exposure.activity_status
        check_codes("exposure.activity_status", status, len(ActivityStatus))


def _check_described(name: str, spec: ArraySpec, entries: Mapping[str, ArrayEntry]) -> None:
    if name not in entries:
        raise ContractError(f"{name} isn't described in the metadata")
    entry = entries[name]
    if entry.unit is not spec.unit:
        raise ContractError(f"{name} has unit {entry.unit!r}, expected {spec.unit!r}")
    if entry.dims != spec.dims:
        raise ContractError(f"{name} has dims {entry.dims}, expected {spec.dims}")


# --- parameter registry ---

REASONING_FOLDER = "docs/reasoning/"


class RegistryEntry(Record):
    """One parameter, the evidence it rests on and how far it may vary."""

    id: str = Field(pattern=DOTTED_ID_PATTERN)
    label: NonEmpty
    value: StrictFloat
    range: tuple[StrictFloat, StrictFloat] | None
    distribution: Literal["uniform", "triangular", "beta"] | None
    basis: Literal["data", "law", "measurement", "reasoning"]
    reference: NonEmpty
    slider: NonEmpty | None = None
    used_by: tuple[NonEmpty, ...] = Field(min_length=1)
    placeholder: bool = False

    @model_validator(mode="after")
    def _check_consistency(self) -> Self:
        if (self.range is None) != (self.distribution is None):
            raise ValueError("range and distribution go together")
        if self.range is not None and not self.range[0] <= self.value <= self.range[1]:
            raise ValueError(f"value {self.value} is outside its range {self.range}")
        if self.basis == "reasoning" and not self.reference.startswith(REASONING_FOLDER):
            raise ValueError(f"reasoning must be written down in {REASONING_FOLDER}")
        return self


class Registry(RootModel[tuple[RegistryEntry, ...]]):
    """Every parameter the engine uses."""

    model_config = ConfigDict(frozen=True)

    @model_validator(mode="after")
    def _check_ids(self) -> Self:
        _reject_duplicates("registry", [entry.id for entry in self.root])
        return self

    @cached_property
    def _by_id(self) -> dict[str, RegistryEntry]:
        return {entry.id: entry for entry in self.root}

    def get(self, parameter_id: str) -> RegistryEntry:
        if parameter_id not in self._by_id:
            raise UnknownParameterError(f"no parameter called {parameter_id!r}")
        return self._by_id[parameter_id]


# --- run results ---


class Series(Mapping[str, FloatArray]):
    """One run's values by trace id, each shaped [quarter] or [quarter, slice]."""

    def __init__(self, values: Mapping[str, FloatArray]) -> None:
        self._values = {name: read_only(values[name]) for name in sorted(values)}
        for name, value in self._values.items():
            if not re.fullmatch(DOTTED_ID_PATTERN, name):
                raise ContractError(f"not a valid trace id: {name!r}")
            if value.dtype != np.float64 or not 1 <= value.ndim <= SERIES_MAX_DIMENSIONS:
                raise ContractError(f"{name} must be float64, by quarter and at most one slice")
        if len({value.shape[0] for value in self._values.values()}) > 1:
            raise ContractError("series cover different numbers of quarters")

    def __getitem__(self, name: str) -> FloatArray:
        return self._values[name]

    def __iter__(self) -> Iterator[str]:
        return iter(self._values)

    def __len__(self) -> int:
        return len(self._values)

    def __sub__(self, other: "Series") -> "Series":
        """Difference id by id; both must hold the same ids."""
        if list(self) != list(other):
            raise ContractError("can only subtract series with the same ids")
        return Series({name: self[name] - other[name] for name in self})


@dataclass(frozen=True, eq=False)
class RunResult:
    """Baseline, scenario and their difference. Invariant: diff = scenario - baseline."""

    baseline: Series
    scenario: Series
    diff: Series
    versions: Versions
    seed: int
    scenario_hash: str

    def __post_init__(self) -> None:
        expected = self.scenario - self.baseline
        if list(self.diff) != list(expected):
            raise ContractError("the difference must hold the same ids as both runs")
        for name in expected:
            if not np.array_equal(self.diff[name], expected[name]):
                raise ContractError(f"{name}: difference isn't scenario minus baseline")
