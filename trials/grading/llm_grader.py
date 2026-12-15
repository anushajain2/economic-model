"""An AI grader, which sees exactly what people see."""

from collections.abc import Mapping, Sequence
from typing import Annotated

from pydantic import Field
from ripple_engine.types import Record

from trials.grading.queue import Item
from trials.llm import Answer, ask, prompt
from trials.models import Grade, Minutes, Rating, System
from trials.runner.adapters.base import Adapter


class Verdict(Record):
    note: Annotated[str, Field(max_length=2_000)]
    rating: Rating
    check_minutes: Minutes
    fix_minutes: Minutes


def show(files: Mapping[str, str] | Sequence[tuple[str, str]]) -> str:
    pairs = files.items() if isinstance(files, Mapping) else files
    return "\n\n".join(f"--- {name} ---\n{text}" for name, text in pairs) or "(nothing)"


def grading_request(item: Item, inputs: Mapping[str, str]) -> str:
    return prompt(
        "grade",
        work_order=item.work_order,
        inputs=show(inputs),
        guide=item.grading_guide,
        work=show(item.files),
    )


def grade(
    adapter: Adapter, grader_id: str, item: Item, inputs: Mapping[str, str], target: str
) -> tuple[Grade | None, Answer[Verdict]]:
    """One grade, or None when the answer can't be used."""
    answer = ask(adapter, grading_request(item, inputs), Verdict)
    if answer.value is None:
        return None, answer
    verdict = answer.value.model_dump()
    found = Grade(target_id=target, grader_id=grader_id, grader_kind="llm", **verdict)
    return found, answer


def pick_grader(graded: System | None, graders: Sequence[System]) -> System:
    """A grader from another provider where there is one. graded: None for a person's answer."""
    others = [one for one in graders if graded is None or one.provider != graded.provider]
    return (others or list(graders))[0]
