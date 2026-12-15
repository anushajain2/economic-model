"""Stand-ins for AI systems and the locked box, so that no test needs a network or Docker."""

import json
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from trials.models import Usage
from trials.runner.adapters.base import Reply, Tool, ToolCall, Turn
from trials.runner.sandbox import Outcome

USED = Usage(input=1_000, output=100)


def says(text: str, usage: Usage = USED) -> Reply:
    return Reply(text, (), usage, "finished", raw=text)


def gives(value: object) -> Reply:
    return says(f"Here it is:\n```json\n{json.dumps(value)}\n```")


def calls(name: str, usage: Usage = USED, **arguments: Any) -> Reply:
    call = ToolCall(f"call-{name}", name, arguments)
    return Reply("", (call,), usage, "tools", raw=call)


class FakeAI:
    """Gives its replies in order, or the result of a function, and remembers what it was sent."""

    def __init__(self, *replies: Reply | Callable[[Sequence[Turn]], Reply]) -> None:
        self.replies = list(replies)
        self.sent: list[tuple[str, tuple[Turn, ...], tuple[Tool, ...]]] = []

    def reply(self, system: str, turns: Sequence[Turn], tools: Sequence[Tool]) -> Reply:
        self.sent.append((system, tuple(turns), tuple(tools)))
        found = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        return found if isinstance(found, Reply) else found(turns)


class FakeBox:
    """Files in memory. Understands the three file tools, and prints any other code."""

    def __init__(self, files: Mapping[str, bytes]) -> None:
        self.held = dict(files)

    def run(self, code: str, data: str, seconds: float) -> Outcome:
        asked = json.loads(data) if data else {}
        if "text" in asked:
            self.held[asked["path"]] = asked["text"].encode()
            return Outcome("saved", False)
        if "path" in asked:
            found = self.held.get(asked["path"])
            return Outcome(found.decode() if found else "no such file", found is None)
        if "os.walk" in code:
            return Outcome("\n".join(sorted(self.held)), False)
        return Outcome(f"ran {code} for {seconds:g}", False)

    def files(self) -> dict[str, bytes]:
        return dict(self.held)
