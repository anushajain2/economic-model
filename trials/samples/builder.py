"""Draft work samples from real task statements, for a person to approve or reject."""

from typing import Annotated

from pydantic import Field
from ripple_engine.types import NonEmpty, Record

from trials.llm import Answer, ask, prompt
from trials.models import WorkSample
from trials.runner.adapters.base import Adapter

MOST_FILES = 8


class DraftFile(Record):
    name: Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]*\.(md|txt|csv|json|py|html)$")]
    content: NonEmpty


class Draft(Record):
    work_order: NonEmpty
    files: Annotated[tuple[DraftFile, ...], Field(min_length=1, max_length=MOST_FILES)]
    grading_guide: NonEmpty


def _problem(draft: Draft) -> str:
    names = [one.name for one in draft.files]
    return "two files have the same name" if len(set(names)) < len(names) else ""


def draft_sample(
    adapter: Adapter,
    sample_id: str,
    activity: tuple[str, str],
    task: tuple[str, str],
    occupation: tuple[str, str],
    drafted_by: str,
) -> tuple[WorkSample | None, dict[str, str], Answer[Draft]]:
    """A draft sample and its files, or None when the model's answer can't be used.

    activity, task and occupation: code and words.
    """
    request = prompt("sample_draft", activity=activity[1], task=task[1], occupation=occupation[1])
    answer = ask(adapter, request, Draft, _problem)
    if answer.value is None:
        return None, {}, answer
    draft = answer.value
    sample = WorkSample(
        id=sample_id,
        activity_id=activity[0],
        task_ids=(task[0],),
        occupations=(occupation[0],),
        work_order=draft.work_order,
        input_files=tuple(one.name for one in draft.files),
        grading_guide=draft.grading_guide,
        drafted_by=drafted_by,
    )
    return sample, {one.name: one.content for one in draft.files}, answer


def decide(sample: WorkSample, approve: bool, reviewer: str, note: str) -> WorkSample:
    """Record a person's decision. A rejected sample is drafted again under a new id."""
    decision = {"status": "approved" if approve else "rejected", "reviewer": reviewer.strip()}
    return WorkSample.model_validate(sample.model_dump() | decision | {"review_note": note})
