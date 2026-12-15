"""What a scenario is: its controls, their limits, its hash and its share link."""

import base64
import hashlib
import json
import math
import re
import zlib
from typing import Annotated, Literal, Self

from pydantic import AfterValidator, Field, StrictFloat, model_validator

from ripple_engine.conventions import (
    AI_COST_SCALE_LIMITS,
    BENEFIT_SCALE_LIMITS,
    ENGINE_VERSION,
    HIGHEST_CORPORATE_TAX_RATE,
    MAX_HORIZON_QUARTERS,
    MAX_SCENARIO_BYTES,
    QUARTER_LABEL_PATTERN,
    SHARES_TOLERANCE,
    YEARS_TO_PEAK_LIMITS,
)
from ripple_engine.types import Meta, NonEmpty, Record, Versions


class ScenarioError(ValueError):
    """A scenario that can't be run on this data."""


# Adding zero turns -0.0 into 0.0, so equal scenarios always have equal hashes.
Number = Annotated[StrictFloat, AfterValidator(lambda value: value + 0.0)]
Share = Annotated[Number, Field(ge=0, le=1)]
YearsToPeak = Annotated[Number, Field(ge=YEARS_TO_PEAK_LIMITS[0], le=YEARS_TO_PEAK_LIMITS[1])]
BenefitScale = Annotated[Number, Field(ge=BENEFIT_SCALE_LIMITS[0], le=BENEFIT_SCALE_LIMITS[1])]


def _require_sum_to_one(what: str, *shares: float) -> None:
    if not math.isclose(math.fsum(shares), 1, rel_tol=0, abs_tol=SHARES_TOLERANCE):
        raise ValueError(f"{what} must sum to 1, not {math.fsum(shares)}")


class AiOverride(Record):
    """A different spread and speed for one occupation or one industry."""

    occupation: NonEmpty | None = None
    industry: NonEmpty | None = None
    spread: Share
    years_to_peak: YearsToPeak

    @model_validator(mode="after")
    def _names_one_thing(self) -> Self:
        if (self.occupation is None) == (self.industry is None):
            raise ValueError("an override names either an occupation or an industry")
        return self


class AiSettings(Record):
    """How far and how fast AI spreads. `spread` is a share of each industry's ceiling."""

    evidence: Literal["tested_only", "tested_and_reasoned"]
    spread: Share
    years_to_peak: YearsToPeak
    ai_cost_scale: Annotated[Number, Field(ge=AI_COST_SCALE_LIMITS[0], le=AI_COST_SCALE_LIMITS[1])]
    overrides: tuple[AiOverride, ...] = ()

    @model_validator(mode="after")
    def _one_override_each(self) -> Self:
        targets = [(item.occupation, item.industry) for item in self.overrides]
        if len(set(targets)) != len(targets):
            raise ValueError("overrides name the same occupation or industry twice")
        return self


class CompanyShares(Record):
    """What every company does with freed hours, and with the savings. The rest is profit."""

    layoffs: Share
    freezes: Share
    redeployment: Share
    prices: Share
    raises: Share
    investment: Share

    @model_validator(mode="after")
    def _check_sums(self) -> Self:
        _require_sum_to_one(
            "layoffs, freezes and redeployment", self.layoffs, self.freezes, self.redeployment
        )
        if math.fsum((self.prices, self.raises, self.investment)) > 1 + SHARES_TOLERANCE:
            raise ValueError("prices, raises and investment can't use more than all the savings")
        return self


class Companies(Record):
    behaviour: Literal["lean", "reasoned_default", "grow", "freeze_hiring", "custom"]
    custom: CompanyShares | None = None

    @model_validator(mode="after")
    def _custom_needs_shares(self) -> Self:
        if (self.behaviour == "custom") != (self.custom is not None):
            raise ValueError("custom behaviour and custom shares go together")
        return self


class CorporateTax(Record):
    """relative: rate = base x (1 + change). points: rate = base + change."""

    mode: Literal["relative", "points"] = "relative"
    change: Annotated[Number, Field(ge=0)] = 0.0


class RevenueUse(Record):
    """Shares of policy revenue going to each use."""

    equal_payment_per_adult: Share = 0.0
    displaced_worker_payment: Share = 0.0
    wage_subsidy: Share = 0.0
    retraining: Share = 0.0
    deficit_reduction: Share = 1.0

    @model_validator(mode="after")
    def _check_sum(self) -> Self:
        _require_sum_to_one("uses of revenue", *self.model_dump().values())
        return self


class UnemploymentBenefits(Record):
    """Multiples of each state's own formula and maximum number of weeks."""

    formula_scale: BenefitScale = 1.0
    max_weeks_scale: BenefitScale = 1.0


class Policy(Record):
    """Government policy. The defaults leave everything as it is."""

    corporate_tax: CorporateTax = CorporateTax()
    ai_usage_tax: Share = 0.0  # share of what companies spend on AI
    revenue_use: RevenueUse = RevenueUse()
    unemployment_benefits: UnemploymentBenefits = UnemploymentBenefits()


class Uncertainty(Record):
    runs: int = Field(ge=1)
    seed: int = Field(ge=0)


class Scenario(Record):
    """Everything a user can choose."""

    scenario: NonEmpty
    label: NonEmpty
    version: Versions
    start: str = Field(pattern=QUARTER_LABEL_PATTERN)
    horizon_quarters: int = Field(ge=1, le=MAX_HORIZON_QUARTERS)
    ai: AiSettings
    companies: Companies
    new_work_per_job_automated: Share
    policy: Policy
    uncertainty: Uncertainty


def corporate_tax_rate(tax: CorporateTax, base_rate: float) -> float:
    """Federal corporate tax rate under the scenario, as a share of profit.

    base_rate: today's rate from law. Raises above the highest rate the model supports.
    """
    rate = base_rate * (1 + tax.change) if tax.mode == "relative" else base_rate + tax.change
    highest = HIGHEST_CORPORATE_TAX_RATE
    if rate > highest + SHARES_TOLERANCE:
        raise ScenarioError(f"a corporate tax rate of {rate:g} is above the limit of {highest}")
    return min(rate, highest)


def check_scenario(scenario: Scenario, meta: Meta) -> None:
    """Raise unless the scenario was written for this data and names codes it contains."""
    loaded = meta.versions.model_dump() | {"engine": ENGINE_VERSION}
    for name, wanted in scenario.version.model_dump().items():
        if wanted != loaded[name]:
            raise ScenarioError(
                f"the scenario needs {name} version {wanted}, but version {loaded[name]} is loaded"
            )
    occupations = {item.code for item in meta.occupations}
    industries = {item.code for item in meta.industries}
    for override in scenario.ai.overrides:
        if override.occupation is not None and override.occupation not in occupations:
            raise ScenarioError(f"no occupation has the code {override.occupation}")
        if override.industry is not None and override.industry not in industries:
            raise ScenarioError(f"no industry has the code {override.industry}")


def baseline_of(scenario: Scenario) -> Scenario:
    """The same scenario with no AI spread, no overrides and every policy off."""
    ai = scenario.ai.model_copy(update={"spread": 0.0, "overrides": ()})
    return scenario.model_copy(update={"ai": ai, "policy": Policy()})


def _canonical_json(scenario: Scenario) -> bytes:
    """The same bytes for equal scenarios: sorted keys, no spaces, shortest exact numbers."""
    content = scenario.model_dump(mode="json")
    return json.dumps(content, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def scenario_hash(scenario: Scenario) -> str:
    """SHA-256 of the scenario's canonical JSON."""
    return hashlib.sha256(_canonical_json(scenario)).hexdigest()


def to_url_token(scenario: Scenario) -> str:
    """Canonical JSON, compressed with raw deflate, as unpadded base64url."""
    packer = zlib.compressobj(wbits=-zlib.MAX_WBITS)
    packed = packer.compress(_canonical_json(scenario)) + packer.flush()
    return base64.urlsafe_b64encode(packed).decode("ascii").rstrip("=")


def from_url_token(token: str) -> Scenario:
    """Read a share link. Links come from strangers, so the size is capped and all is checked."""
    if not re.fullmatch(r"[A-Za-z0-9_-]+", token):
        raise ScenarioError("this link contains characters that don't belong in a scenario link")
    unpacker = zlib.decompressobj(wbits=-zlib.MAX_WBITS)
    try:
        # Extra padding is ignored, so this works for any length.
        content = unpacker.decompress(base64.urlsafe_b64decode(token + "==="), MAX_SCENARIO_BYTES)
        if not unpacker.eof:
            raise ScenarioError("this link is cut short or too large")
        return Scenario.model_validate_json(content)
    except ScenarioError:
        raise
    except (ValueError, zlib.error) as error:
        raise ScenarioError("this link doesn't contain a valid scenario") from error
