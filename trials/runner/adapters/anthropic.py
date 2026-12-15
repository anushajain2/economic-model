"""Claude, through Anthropic's own library."""

from collections.abc import Sequence
from typing import Any, Literal, cast

import anthropic

from trials.models import Usage
from trials.runner.adapters.base import Ask, ProviderError, Reply, Results, Tool, ToolCall, Turn

MOST_TOKENS = 64_000  # in one reply
_STOPPED: dict[str, Literal["finished", "tools", "length", "refused"]] = {
    "end_turn": "finished",
    "stop_sequence": "finished",
    "tool_use": "tools",
    "max_tokens": "length",
    "model_context_window_exceeded": "length",
    "refusal": "refused",
}


class AnthropicAdapter:
    """No fallback to another model when a request is refused: only the system named is on trial."""

    def __init__(
        self, version: str, client: anthropic.Anthropic | None = None, effort: str | None = None
    ) -> None:
        self.version, self.effort = version, effort
        self.client = client or anthropic.Anthropic()

    def reply(self, system: str, turns: Sequence[Turn], tools: Sequence[Tool]) -> Reply:
        request: dict[str, Any] = {
            "model": self.version,
            "max_tokens": MOST_TOKENS,
            "system": system,
            "messages": [_message(turn) for turn in turns],
            "cache_control": {"type": "ephemeral"},
        }
        if self.effort:
            request["output_config"] = {"effort": self.effort}
        if tools:
            request["tools"] = [
                {"name": t.name, "description": t.description, "input_schema": t.parameters}
                for t in tools
            ]
        try:
            with self.client.messages.stream(**request) as stream:
                message = stream.get_final_message()
        except anthropic.APIStatusError as error:
            raise ProviderError(f"{self.version}: {error.status_code} {error.message}") from error
        except anthropic.APIConnectionError as error:
            raise ProviderError(f"{self.version}: no connection") from error
        stopped = _STOPPED.get(str(message.stop_reason))
        if stopped is None:
            raise ProviderError(f"{self.version} stopped for an unknown reason")
        usage = message.usage
        return Reply(
            text="".join(block.text for block in message.content if block.type == "text"),
            calls=tuple(
                ToolCall(block.id, block.name, cast(dict[str, Any], block.input))
                for block in message.content
                if block.type == "tool_use"
            ),
            usage=Usage(
                input=usage.input_tokens,
                cached_input=usage.cache_read_input_tokens or 0,
                cache_write=usage.cache_creation_input_tokens or 0,
                output=usage.output_tokens,
            ),
            stopped=stopped,
            raw=message.content,
        )


def _message(turn: Turn) -> dict[str, Any]:
    match turn:
        case Ask(text):
            return {"role": "user", "content": text}
        case Reply():
            return {"role": "assistant", "content": turn.raw}
        case Results(results):
            return {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": one.call.id,
                        "content": one.text,
                        "is_error": one.failed,
                    }
                    for one in results
                ],
            }
