"""One agent loop for every system: same instructions, same tools, same limits."""

import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date

from trials.llm import prompt
from trials.models import Attempt, EndReason, System, Usage, WorkSample
from trials.prices import PostedPrice, cost
from trials.runner.adapters.base import (
    Adapter,
    Ask,
    Reply,
    Results,
    Tool,
    ToolResult,
    Turn,
)
from trials.runner.sandbox import Sandbox, use_tool

ANSWER = "answer.md"  # the closing message, kept as one of the outputs
_TOOL_SECONDS = 120.0


def _tool(name: str, description: str, **inputs: str) -> Tool:
    properties = {key: {"type": "string", "description": text} for key, text in inputs.items()}
    schema = {"type": "object", "properties": properties, "required": list(inputs)}
    return Tool(name, description, schema)


TOOLS = (
    _tool("list_files", "List the files in your work folder, with their sizes."),
    _tool("read_file", "Read a text file.", path="Where the file is, inside the work folder"),
    _tool(
        "write_file",
        "Save a text file, replacing any file with the same name.",
        path="Where to save it, inside the work folder",
        text="The whole contents of the file",
    ),
    _tool(
        "run_python",
        "Run a Python script in the work folder and see what it prints. It stops after two "
        "minutes. pandas, openpyxl, python-docx and matplotlib are installed. There is no "
        "internet access.",
        code="The script",
    ),
)


@dataclass(frozen=True)
class Limits:
    seconds: float
    dollars: float


def run_attempt(
    attempt_id: str,
    sample: WorkSample,
    system: System,
    adapter: Adapter,
    box: Sandbox,
    price: PostedPrice,
    limits: Limits,
    day: date,
    clock: Callable[[], float] = time.monotonic,
) -> tuple[Attempt, dict[str, bytes]]:
    """Let a system do a sample until it finishes or reaches a limit, and keep what it made.

    Whatever exists when a limit is reached is still graded. If the provider's service fails,
    the error is passed on and nothing is recorded, because that says nothing about the system.
    """
    start, usage, dollars, end = clock(), Usage(), 0.0, None
    turns: list[Turn] = [Ask(sample.work_order)]
    instructions = prompt("trial_system")
    given = box.files()
    while end is None:
        reply = adapter.reply(instructions, turns, TOOLS)
        turns.append(reply)
        usage = usage + reply.usage
        dollars += cost(reply.usage, price)
        end = _ending(reply, clock() - start, dollars, limits)
        if end is None and reply.calls:
            turns.append(_use_tools(reply, box, lambda: limits.seconds - (clock() - start)))
        elif end is None:
            turns.append(Ask("Your message was cut off. Please carry on."))
        if end is None and clock() - start >= limits.seconds:
            end = "time_limit"
    made = {name: data for name, data in box.files().items() if given.get(name) != data}
    closing = next((one.text for one in reversed(turns) if isinstance(one, Reply)), "")
    if closing.strip():
        made[ANSWER if ANSWER not in made else f"closing_{ANSWER}"] = closing.encode()
    attempt = Attempt(
        id=attempt_id,
        sample_id=sample.id,
        system_id=system.id,
        system_version=system.version,
        run_on=day,
        wall_seconds=clock() - start,
        usage=usage,
        cost_usd=dollars,
        output_files=tuple(sorted(made)),
        transcript=transcript(turns),
        end_reason=end,
    )
    return attempt, made


def _ending(reply: Reply, seconds: float, dollars: float, limits: Limits) -> EndReason | None:
    if reply.stopped == "refused":
        return "error"
    if reply.stopped == "finished" and not reply.calls:
        return "done"
    if dollars >= limits.dollars:
        return "cost_limit"
    return "time_limit" if seconds >= limits.seconds else None


def _use_tools(reply: Reply, box: Sandbox, left: Callable[[], float]) -> Results:
    results = []
    for call in reply.calls:
        if reply.stopped == "length":  # half a file or script would be worse than none
            results.append(ToolResult(call, "Your message was cut off, so this wasn't done.", True))
            continue
        seconds = min(_TOOL_SECONDS, left())
        if seconds <= 0:
            results.append(ToolResult(call, "There is no time left.", True))
            continue
        found = use_tool(box, call.name, call.arguments, seconds)
        results.append(ToolResult(call, found.text or "(nothing was printed)", found.failed))
    return Results(tuple(results))


def transcript(turns: list[Turn]) -> str:
    """Everything said and done, as text for the trial browser."""
    lines = []
    for turn in turns:
        match turn:
            case Ask(text):
                lines.append(f"## Request\n\n{text}")
            case Reply(text=text, calls=calls):
                lines.append(f"## System\n\n{text}".rstrip())
                for call in calls:
                    asked = json.dumps(call.arguments, ensure_ascii=False, sort_keys=True)
                    lines.append(f"### {call.name}\n\n{asked}")
            case Results(results):
                lines += [f"### Result of {one.call.name}\n\n{one.text}" for one in results]
    return "\n\n".join(lines) + "\n"
