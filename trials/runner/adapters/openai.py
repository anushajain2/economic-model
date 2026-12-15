"""OpenAI's models, through the "responses" format, which their newest ones need for tools."""

from collections.abc import Sequence
from typing import Any, Literal

import httpx

from trials.models import Usage
from trials.runner.adapters.base import Ask, ProviderError, Reply, Results, Tool, ToolCall, Turn
from trials.runner.adapters.http import post
from trials.runner.adapters.openai_compatible import read_arguments

HOME = "https://api.openai.com/v1/responses"
_CUT_OFF: dict[str, Literal["length", "refused"]] = {
    "max_output_tokens": "length",
    "content_filter": "refused",
}


class OpenAIAdapter:
    """Nothing is stored by OpenAI: every request carries the whole conversation."""

    def __init__(
        self, version: str, key: str, client: httpx.Client, effort: str | None = None
    ) -> None:
        self.version, self.client, self.effort = version, client, effort
        self.headers = {"Authorization": f"Bearer {key}"}

    def reply(self, system: str, turns: Sequence[Turn], tools: Sequence[Tool]) -> Reply:
        body: dict[str, Any] = {
            "model": self.version,
            "instructions": system,
            "input": [item for turn in turns for item in _items(turn)],
            "store": False,
        }
        if self.effort:
            body["reasoning"] = {"effort": self.effort}
        if tools:
            body["tools"] = [
                {
                    "type": "function",
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.parameters,
                    "strict": False,
                }
                for t in tools
            ]
        answer = post(self.client, HOME, self.headers, body, self.version)
        try:
            output, used = answer["output"], answer["usage"]
            calls = tuple(
                ToolCall(one["call_id"], one["name"], read_arguments(one["arguments"]))
                for one in output
                if one["type"] == "function_call"
            )
            parts = [part for one in output if one["type"] == "message" for part in one["content"]]
            details = used.get("input_tokens_details") or {}
            cached, written = details.get("cached_tokens", 0), details.get("cache_write_tokens", 0)
            return Reply(
                text="".join(one["text"] for one in parts if one["type"] == "output_text"),
                calls=calls,
                usage=Usage(
                    input=used["input_tokens"] - cached - written,
                    cached_input=cached,
                    cache_write=written,
                    output=used["output_tokens"],
                ),
                stopped=_stopped(answer, bool(calls), parts),
                raw=output,
            )
        except (KeyError, TypeError) as error:
            raise ProviderError(f"{self.version} sent an answer we can't read") from error


def _stopped(
    answer: dict[str, Any], calls: bool, parts: Sequence[dict[str, Any]]
) -> Literal["finished", "tools", "length", "refused"]:
    if answer["status"] == "incomplete":
        return _CUT_OFF[answer["incomplete_details"]["reason"]]
    if answer["status"] != "completed":
        raise KeyError(answer["status"])
    if calls:
        return "tools"
    return "refused" if any(one["type"] == "refusal" for one in parts) else "finished"


def _items(turn: Turn) -> list[dict[str, Any]]:
    match turn:
        case Ask(text):
            return [{"role": "user", "content": text}]
        case Reply():
            items: list[dict[str, Any]] = turn.raw
            return items
        case Results(results):
            return [
                {"type": "function_call_output", "call_id": one.call.id, "output": one.text}
                for one in results
            ]
