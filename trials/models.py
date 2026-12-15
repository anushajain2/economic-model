"""The records a trial leaves behind: samples, people's own answers, attempts and grades."""

from datetime import date
from typing import Annotated, Literal

from pydantic import Field, model_validator
from ripple_engine.types import NonEmpty, Record

Rating = Literal["as_is", "small_fixes", "major_rework", "failed"]
RATINGS: tuple[Rating, ...] = ("as_is", "small_fixes", "major_rework", "failed")  # best first
USABLE: frozenset[Rating] = frozenset({"as_is", "small_fixes"})
EndReason = Literal["done", "time_limit", "cost_limit", "error"]
Minutes = Annotated[float, Field(ge=0, allow_inf_nan=False)]
Name = Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]*$")]  # safe as a file name


class WorkSample(Record):
    """One realistic piece of work, with everything invented."""

    id: Name
    activity_id: NonEmpty
    task_ids: tuple[str, ...]
    occupations: tuple[str, ...]
    work_order: NonEmpty  # what the worker is asked to do, in plain words
    input_files: tuple[Name, ...]
    grading_guide: NonEmpty  # what acceptable work looks like, and common mistakes
    drafted_by: NonEmpty  # a model or a person
    status: Literal["draft", "approved", "rejected"] = "draft"
    reviewer: str | None = None
    review_note: str = ""

    @model_validator(mode="after")
    def _reviewed(self) -> "WorkSample":
        if self.status != "draft" and not self.reviewer:
            raise ValueError("a decision needs the name of the person who made it")
        return self


class HumanBaseline(Record):
    """A person's own answer. Also mixed into grading, to catch graders who are too kind."""

    id: Name
    sample_id: Name
    worker_occupation: NonEmpty
    minutes: Annotated[float, Field(gt=0, allow_inf_nan=False)]
    output_files: tuple[Name, ...]


class System(Record):
    """One AI system under test, with its exact version."""

    id: Name
    provider: NonEmpty
    version: NonEmpty  # the model name sent to the provider
    adapter: Literal["anthropic", "openai", "openai_compatible", "gemini"]
    effort: str | None = None  # how hard it is asked to think; None leaves the provider's default
    open_weights: bool = False
    base_url: str | None = None  # for openai_compatible
    key_variable: str | None = None  # environment variable that holds the key


class Usage(Record):
    """Tokens, by how they are priced."""

    input: int = 0
    cached_input: int = 0
    cache_write: int = 0
    output: int = 0

    def __add__(self, other: "Usage") -> "Usage":
        names = type(self).model_fields
        return Usage(**{name: getattr(self, name) + getattr(other, name) for name in names})


class Attempt(Record):
    id: Name
    sample_id: Name
    system_id: Name
    system_version: NonEmpty
    run_on: date
    wall_seconds: Annotated[float, Field(ge=0)]
    usage: Usage
    cost_usd: Annotated[float, Field(ge=0, allow_inf_nan=False)]
    output_files: tuple[str, ...]
    transcript: str
    end_reason: EndReason


class Grade(Record):
    target_id: NonEmpty  # an attempt or a person's answer: graders can't tell which
    grader_id: NonEmpty
    grader_kind: Literal["human", "llm"]
    rating: Rating
    check_minutes: Minutes
    fix_minutes: Minutes
    note: str = ""
