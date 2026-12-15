"""Any system that speaks the widely copied "chat completions" format, as most services for
open-weight models do. OpenAI's own newest models can't use tools this way: see openai.py."""

import json
from collections.abc import Sequence
from typing import Any, Literal

import httpx

from trials.models import Usage
from trials.runner.adapters.base import Ask, ProviderError, Reply, Results, Tool, ToolCall, Turn
from trials.runner.adapters.http import post

_STOPPED: dict[str, Literal["finished", "tools", "length", "refused"]] = {
    "stop": "finished",
    "tool_calls": "tools",
    "length": "length",
    "content_filter": "refused",
}


class OpenAICompatibleAdapter:
    def __init__(self, version: str, base_url: str, key: str, client: httpx.Client) -> None:
        self.version, self.client = version, client
        self.url = f"{base_url.rstrip('/')}/chat/completions"
        self.headers = {"Authorization": f"Bearer {key}"}

    def reply(self, system: str, turns: Sequence[Turn], tools: Sequence[Tool]) -> Reply:
        messages: list[dict[str, Any]] = [{"role": "system", "content": system}]
        for turn in turns:
            messages += _messages(turn)
        body: dict[str, Any] = {"model": self.version, "messages": messages}
        if tools:
            body["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.parameters,
                    },
                }
                for t in tools
            ]
        answer = post(self.client, self.url, self.headers, body, self.version)
        try:
            choice = answer["choices"][0]
            message, used = choice["message"], answer["usage"]
            calls = tuple(
                ToolCall(
                    one["id"], one["function"]["name"], read_arguments(one["function"]["arguments"])
                )
                for one in message.get("tool_calls") or ()
            )
            cached = (used.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
            return Reply(
                text=message.get("content") or "",
                calls=calls,
                usage=Usage(
                    input=used["prompt_tokens"] - cached,
                    cached_input=cached,
                    output=used["completion_tokens"],
                ),
                stopped="tools" if calls else _STOPPED[choice["finish_reason"]],
                raw=message,
            )
        except (KeyError, IndexError, TypeError) as error:
            raise ProviderError(f"{self.version} sent an answer we can't read") from error


def read_arguments(text: str) -> dict[str, Any]:
    """A tool call's arguments. Unreadable ones are passed on as such, for the tool to refuse."""
    try:
        found = json.loads(text)
    except json.JSONDecodeError:
        return {"unreadable": text}
    return found if isinstance(found, dict) else {"unreadable": text}


def _messages(turn: Turn) -> list[dict[str, Any]]:
    match turn:
        case Ask(text):
            return [{"role": "user", "content": text}]
        case Reply():
            return [turn.raw]
        case Results(results):
            return [
                {"role": "tool", "tool_call_id": one.call.id, "content": one.text}
                for one in results
            ]
