"""Honest ranges: run the model many times with every uncertain input drawn from its range."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from statistics import NormalDist
from typing import Any, Literal

import numpy as np

from ripple_engine.conventions import (
    ACTIVITY_KIND_PARTS,
    BETA_GRID,
    BETA_PEAK,
    LARGEST_NOISE,
    LIKELY_RANGE,
    CompanyChoice,
    FloatArray,
    Level,
    normal_share,
)
from ripple_engine.params import Params, build_params
from ripple_engine.run import run
from ripple_engine.scenario import Scenario
from ripple_engine.types import (
    BoolArray,
    ExposureArrays,
    IntArray,
    Meta,
    PolicyArrays,
    Registry,
    RunResult,
    Snapshot,
    SparseMatrix,
)

# Inputs drawn besides the parameters, each by one number from 0 (lowest) to 1 (highest).
SAVING, LIMITS, READINESS = "exposure.saving", "exposure.limits", "exposure.readiness"
HOUSEHOLDS, COMPANIES = "behaviour.households", "behaviour.companies"
_SHARED = (LIMITS, READINESS, HOUSEHOLDS, COMPANIES)
DRIVER_LABELS = {
    SAVING: "How much time AI saves",
    LIMITS: "How far face-to-face, licensed and risky work holds AI back",
    READINESS: "How many companies are ready to use AI",
    HOUSEHOLDS: "How strongly households respond",
    COMPANIES: "How companies use what AI frees up",
}

# The results people look at first. Ranges are kept for these.
HEADLINES = (
    "arrears.households_share",
    "balances.government_debt",
    "benefits.total",
    "displaced.paths",
    "dividends.total",
    "employment.industry",
    "employment.occupation",
    "employment.total",
    "freed_hours.industry",
    "income.disposable.fifth",
    "income.disposable.total",
    "income.real.fifth",
    "output.industry",
    "payments.total",
    "prices.category",
    "prices.industry",
    "profits.industry",
    "spending.total",
    "taxes.total",
    "unemployment.duration.median",
    "unemployment.rate",
    "unemployment.total",
    "wages.occupation",
    "wages.total",
)


# --- drawing numbers ---


@dataclass(frozen=True)
class Dist:
    """One uncertain number."""

    name: str
    kind: Literal["uniform", "triangular", "beta"]
    low: float
    central: float
    high: float

    def at(self, share: FloatArray) -> FloatArray:
        """The value with this share of the distribution below it."""
        if self.kind == "uniform":
            return self.low + share * (self.high - self.low)
        if self.kind == "triangular":
            ends = (np.asarray(one) for one in (self.low, self.central, self.high))
            return triangular(share, *ends)
        return _beta(share, self.low, self.central, self.high)


def triangular(
    share: FloatArray, low: FloatArray, central: FloatArray, high: FloatArray
) -> FloatArray:
    """Value with this share of a triangular distribution below it. Shapes broadcast.

    low + sqrt(u (high - low)(central - low)) up to the central value, and
    high - sqrt((1 - u)(high - low)(high - central)) beyond it.
    """
    rising = low + np.sqrt(share * (high - low) * (central - low))
    falling = high - np.sqrt((1 - share) * (high - low) * (high - central))
    found: FloatArray = np.where(share * (high - low) <= central - low, rising, falling)
    return np.clip(found, low, high)


def _beta(share: FloatArray, low: float, central: float, high: float) -> FloatArray:
    """The same for a beta distribution that peaks at the central value: its density is
    x^(a - 1) (1 - x)^(b - 1), with a - 1 = 4 x (place of the centre) and b - 1 = 4 - (a - 1)."""
    place = np.linspace(0, 1, BETA_GRID)
    left = BETA_PEAK * (central - low) / (high - low)
    density = place**left * (1 - place) ** (BETA_PEAK - left)
    below = np.concatenate([[0.0], np.cumsum(density[1:] + density[:-1])])
    return low + (high - low) * np.interp(share, below / below[-1], place)


def latin_hypercube(n: int, d: int, rng: np.random.Generator) -> FloatArray:
    """Numbers from 0 to 1, [n, d]: each column has one in every 1/n of the way, in random order."""
    order = np.array([rng.permutation(n) for _ in range(d)], dtype=np.float64).reshape(d, n).T
    found: FloatArray = (order + rng.random((n, d))) / n
    return found


def linked_shares(
    group: IntArray, link: float, rng: np.random.Generator, common: FloatArray | None = None
) -> FloatArray:
    """Numbers from 0 to 1 that tend to be high or low together within each group.

    u = normal share of (sqrt(link) x z_group + sqrt(1 - link) x z_own).
    common: z by group; drawn here if left out.
    """
    if common is None:
        common = rng.standard_normal(int(group.max()) + 1)
    own = rng.standard_normal(group.size)
    return normal_share(np.sqrt(link) * common[group] + np.sqrt(1 - link) * own)


def exposure_draws(
    n: int, saving: FloatArray, group: IntArray, link: float, rng: np.random.Generator
) -> FloatArray:
    """Time saved on each activity, triangular on its own (low, central, high), [n, D]."""
    low, central, high = saving[:, Level.LOW], saving[:, Level.CENTRAL], saving[:, Level.HIGH]
    return np.array(
        [triangular(linked_shares(group, link, rng), low, central, high) for _ in range(n)]
    )


def activity_groups(meta: Meta) -> IntArray:
    """Activities of the same broad kind share the first three parts of their code, [D]."""
    kinds = [item.code.split(".")[:ACTIVITY_KIND_PARTS] for item in meta.activities]
    _, group = np.unique([".".join(kind) for kind in kinds], return_inverse=True)
    return group.astype(np.int64)


# --- one set of inputs ---


@dataclass(frozen=True, eq=False)
class Plan:
    """What each run draws. `shares` has a column for each driver except the time AI saves,
    which is drawn activity by activity. seeds: one for each run."""

    parameters: tuple[Dist, ...]
    shares: FloatArray  # [runs, parameters and shared drivers]
    seeds: tuple[int, ...]

    @property
    def drivers(self) -> tuple[str, ...]:
        return (*(one.name for one in self.parameters), *_SHARED, SAVING)


def uncertain_parameters(registry: Registry) -> tuple[Dist, ...]:
    """Parameters with a range that the engine itself reads. Ones that a scenario sets are
    choices, and ones used while building the data arrive through the data's own ranges."""
    return tuple(
        Dist(entry.id, entry.distribution, entry.range[0], entry.value, entry.range[1])
        for entry in registry.root
        if entry.range is not None
        and entry.distribution is not None
        and entry.slider is None
        and any(user.startswith("engine.") for user in entry.used_by)
    )


def plan_runs(registry: Registry, n: int, seed: int) -> Plan:
    """The same seed always gives the same plan, however the runs are shared out."""
    parameters = uncertain_parameters(registry)
    root = np.random.SeedSequence(seed)
    shares = latin_hypercube(n, len(parameters) + len(_SHARED), np.random.default_rng(root))
    seeds = [np.random.SeedSequence(seed, spawn_key=(run,)).generate_state(1) for run in range(n)]
    return Plan(parameters, shares, tuple(int(one[0]) for one in seeds))


def draw_inputs(
    snapshot: Snapshot, registry: Registry, scenario: Scenario, plan: Plan, run: int
) -> tuple[Snapshot, Params, FloatArray]:
    """Data and parameters for one run, and how each driver came out, [drivers]."""
    shares = plan.shares[run]
    split = len(plan.parameters)
    values = {
        one.name: float(one.at(share))
        for one, share in zip(plan.parameters, shares[:split], strict=True)
    }
    limits, readiness, households, companies = shares[split:]
    rng = np.random.default_rng(plan.seeds[run])

    usual = build_params(registry, scenario)
    exposure, saved = draw_exposure(
        snapshot, limits, readiness, usual["uncertainty.saving_link"], rng
    )
    link = usual["uncertainty.behaviour_link"]
    policies = draw_behaviour(snapshot.policies, households, companies, link, rng)
    drawn = replace(snapshot, exposure=exposure, policies=policies)
    drivers = np.array([*values.values(), *shares[split:], saved])
    return drawn, build_params(registry, scenario, values), drivers


def draw_exposure(
    snapshot: Snapshot,
    limits: float,
    readiness: float,
    link: float,
    rng: np.random.Generator,
) -> tuple[ExposureArrays, float]:
    """New central values, and the share of all working time that AI could then save."""
    data = snapshot.exposure
    saving = data.activity_saving.copy()
    group = activity_groups(snapshot.meta)
    saving[:, Level.CENTRAL] = exposure_draws(1, saving, group, link, rng)[0]
    least, usual, most = data.limit_discount_low, data.limit_discount, data.limit_discount_high
    discount = SparseMatrix(
        usual.rows,
        usual.cols,
        triangular(np.asarray(limits), least.values, usual.values, most.values),
        usual.shape,
    )
    kappa = triangular(np.asarray(readiness), data.kappa_low, data.kappa, data.kappa_high)
    drawn = replace(data, activity_saving=saving, limit_discount=discount, kappa=kappa)

    weights = data.task_weight
    hours = snapshot.labour.emp.sum(axis=0) * snapshot.labour.hours
    time = weights.values * hours[weights.cols]
    saved = np.maximum(saving[data.task_activity[weights.rows], Level.CENTRAL], 0)
    return drawn, float((time * saved).sum() / time.sum())


def draw_behaviour(
    policies: PolicyArrays,
    households: float,
    companies: float,
    link: float,
    rng: np.random.Generator,
) -> PolicyArrays:
    """New central values between the lowest and highest of the reasoned answers.

    Every choice of one type of household comes out equally far along its range. Shares of
    freed hours still sum to 1, and shares of savings never exceed 1.
    """
    new: dict[str, Any] = {}
    by_type = _along(households, len(policies.type_keys), link, rng)
    for name in vars(policies):
        if name not in ("company", "type_keys"):
            new[name] = _between(getattr(policies, name), by_type)
    company = _between(policies.company, _along(companies, len(policies.company), link, rng))
    central = company[:, :, Level.CENTRAL]
    freed = central[:, : CompanyChoice.PRICES]
    freed /= freed.sum(axis=1, keepdims=True)
    saved = central[:, CompanyChoice.PRICES : CompanyChoice.TAX_RESPONSE]
    saved /= np.maximum(saved.sum(axis=1, keepdims=True), 1)
    return replace(policies, company=company, **new)


def _along(share: float, n: int, link: float, rng: np.random.Generator) -> FloatArray:
    """How far along its range each of n answers comes out. share: the common part."""
    common = np.array([_normal_at(share)])
    return linked_shares(np.zeros(n, dtype=np.int64), link, rng, common)


def _between(values: FloatArray, share: FloatArray) -> FloatArray:
    """`values` with its central level moved to low + share x (high - low)."""
    found = values.copy()
    low, high = values[..., Level.LOW], values[..., Level.HIGH]
    along = share.reshape(-1, *[1] * (low.ndim - 1))
    found[..., Level.CENTRAL] = low + along * (high - low)
    return found


def _normal_at(share: float) -> float:
    least = float(np.finfo(np.float64).eps)
    return NormalDist().inv_cdf(min(max(share, least), 1 - least))


# --- many runs ---


@dataclass(frozen=True, eq=False)
class Ensemble:
    """Results of many runs. draws: [runs, drivers]. effects: scenario minus baseline by trace
    id, [runs, quarters, ...]. changes: the same as a share of the baseline, NaN where it is 0."""

    drivers: tuple[str, ...]
    draws: FloatArray
    effects: Mapping[str, FloatArray]
    changes: Mapping[str, FloatArray]


def effects_of(result: RunResult, keep: Sequence[str] = HEADLINES) -> dict[str, FloatArray]:
    return {name: result.diff[name] for name in keep}


def share_of_baseline(result: RunResult, keep: Sequence[str] = HEADLINES) -> dict[str, FloatArray]:
    found = {}
    for name in keep:
        base = result.baseline[name]
        unknown = np.full(base.shape, np.nan)
        found[name] = np.divide(result.diff[name], base, out=unknown, where=base != 0)
    return found


def ensemble(
    snapshot: Snapshot,
    registry: Registry,
    scenario: Scenario,
    plan: Plan,
    runs: Sequence[int] | None = None,
    keep: Sequence[str] = HEADLINES,
    also: Callable[[RunResult], Mapping[str, FloatArray]] | None = None,
) -> Ensemble:
    """Carry out some or all of the planned runs. Baseline and scenario share a run's inputs and
    random numbers. Parts done elsewhere join up with `join`.

    also: other numbers to keep from each run, stored with the effects.
    """
    draws, effects, changes = [], [], []
    for number in range(len(plan.seeds)) if runs is None else runs:
        drawn, params, drivers = draw_inputs(snapshot, registry, scenario, plan, number)
        result = run(drawn, scenario, params, plan.seeds[number])
        draws.append(drivers)
        effects.append(effects_of(result, keep) | (dict(also(result)) if also else {}))
        changes.append(share_of_baseline(result, keep))
    return Ensemble(plan.drivers, np.array(draws), _stack(effects), _stack(changes))


def _stack(runs: Sequence[Mapping[str, FloatArray]]) -> dict[str, FloatArray]:
    return {name: np.array([one[name] for one in runs]) for name in runs[0]}


def join(parts: Sequence[Ensemble]) -> Ensemble:
    def together(values: Sequence[Mapping[str, FloatArray]]) -> dict[str, FloatArray]:
        return {name: np.concatenate([one[name] for one in values]) for name in values[0]}

    return Ensemble(
        parts[0].drivers,
        np.concatenate([one.draws for one in parts]),
        together([one.effects for one in parts]),
        together([one.changes for one in parts]),
    )


# --- what to say about them ---


def likely_range(values: FloatArray) -> FloatArray:
    """10th and 90th percentile across runs, the first dimension, [2, ...]."""
    found: FloatArray = np.percentile(values, LIKELY_RANGE, axis=0)
    return found


def outside(central: FloatArray, values: FloatArray) -> BoolArray:
    """Where the central value isn't within its own likely range, which readers are told."""
    low, high = likely_range(values)
    found: BoolArray = (central < low) | (central > high)
    return found


def noise(by_seed: FloatArray, values: FloatArray) -> FloatArray:
    """Spread of the same run with other random numbers, as a share of the likely range's width.

    by_seed: [seeds, ...]. values: [runs, ...]. 0 where nothing moves at all.
    """
    low, high = likely_range(values)
    spread = by_seed.std(axis=0, ddof=1)
    width = high - low
    none = np.where(spread > 0, np.inf, 0.0)
    found: FloatArray = np.divide(spread, width, out=none, where=width > 0)
    return found


def quiet_enough(by_seed: FloatArray, values: FloatArray) -> bool:
    """Whether randomness stays under 5% of the range."""
    return bool((noise(by_seed, values) < LARGEST_NOISE).all())
