"""What every provider's adapter takes and returns, so that all systems get the same trial."""

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

from trials.models import Usage


class ProviderError(RuntimeError):
    """A provider refused a request or sent something unreadable."""


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]  # JSON schema


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class ToolResult:
    call: ToolCall
    text: str
    failed: bool = False


@dataclass(frozen=True)
class Ask:
    """What we say."""

    text: str


@dataclass(frozen=True)
class Reply:
    """What the system says. raw: the provider's own version, sent back unchanged next time."""

    text: str
    calls: tuple[ToolCall, ...]
    usage: Usage
    stopped: Literal["finished", "tools", "length", "refused"]
    raw: Any = field(default=None, compare=False)


@dataclass(frozen=True)
class Results:
    """What its tool calls gave."""

    results: tuple[ToolResult, ...]


Turn = Ask | Reply | Results


class Adapter(Protocol):
    def reply(self, system: str, turns: Sequence[Turn], tools: Sequence[Tool]) -> Reply:
        """The system's next turn. Earlier turns are only ever added to, never changed."""
        ...
