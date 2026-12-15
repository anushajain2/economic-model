"""Ask a language model for data in a fixed shape, and check the answer before using it."""

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, ValidationError

from trials.models import Usage
from trials.runner.adapters.base import Adapter, Ask, Turn

PROMPTS = Path(__file__).parents[1] / "prompts"
RULE = (
    "Follow the request exactly. You have no tools and no internet access. "
    "Answer only with what is asked for."
)


@dataclass(frozen=True)
class Answer[T]:
    """value is None when no answer passed the checks; `problem` then says why."""

    value: T | None
    problem: str
    usage: tuple[Usage, ...]  # of each request


def prompt(name: str, **values: str) -> str:
    """A prompt from prompts/, with its blanks filled in."""
    return (PROMPTS / f"{name}.md").read_text().format(**values)


def ask[T: BaseModel](
    adapter: Adapter,
    request: str,
    shape: type[T],
    check: Callable[[T], str] = lambda _: "",
    tries: int = 2,
) -> Answer[T]:
    """Ask, and once more with the problem explained if the answer isn't usable.

    check: returns what is wrong with an answer, or nothing.
    """
    turns: list[Turn] = [Ask(request)]
    usage: tuple[Usage, ...] = ()
    problem = ""
    for _ in range(tries):
        reply = adapter.reply(RULE, turns, ())
        usage = (*usage, reply.usage)
        if reply.stopped == "refused":
            return Answer(None, "the model declined", usage)
        try:
            value = shape.model_validate(find_object(reply.text))
        except (ValidationError, ValueError) as error:
            problem = str(error)
        else:
            problem = check(value)
            if not problem:
                return Answer(value, "", usage)
        turns += [reply, Ask(f"That can't be used: {problem}\nPlease answer again in full.")]
    return Answer(None, problem, usage)


def find_object(text: str) -> object:
    """The longest JSON object in a text, whatever is written around it."""
    decoder, best, longest = json.JSONDecoder(), None, 0
    place = text.find("{")
    while place >= 0:
        try:
            value, end = decoder.raw_decode(text, place)
        except json.JSONDecodeError:
            place = text.find("{", place + 1)
            continue
        if end - place > longest:
            best, longest = value, end - place
        place = text.find("{", end)
    if best is None:
        raise ValueError("there is no complete JSON object in the answer")
    return best
