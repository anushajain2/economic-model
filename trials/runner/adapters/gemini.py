"""Google's Gemini, through its public web interface."""

from collections.abc import Sequence
from typing import Any, Literal

import httpx

from trials.models import Usage
from trials.runner.adapters.base import Ask, ProviderError, Reply, Results, Tool, ToolCall, Turn
from trials.runner.adapters.http import post

_OURS = "unnamed-"  # marks calls that Google gave no id
HOME = "https://generativelanguage.googleapis.com/v1beta"
_STOPPED: dict[str, Literal["finished", "tools", "length", "refused"]] = {
    "STOP": "finished",
    "MAX_TOKENS": "length",
    "SAFETY": "refused",
    "PROHIBITED_CONTENT": "refused",
    "RECITATION": "refused",
}


class GeminiAdapter:
    def __init__(
        self, version: str, key: str, client: httpx.Client, effort: str | None = None
    ) -> None:
        self.version, self.client, self.effort = version, client, effort
        self.url = f"{HOME}/models/{version}:generateContent"
        self.headers = {"x-goog-api-key": key}

    def reply(self, system: str, turns: Sequence[Turn], tools: Sequence[Tool]) -> Reply:
        body: dict[str, Any] = {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [_content(turn) for turn in turns],
        }
        if self.effort:
            body["generationConfig"] = {"thinkingConfig": {"thinkingLevel": self.effort}}
        if tools:
            body["tools"] = [
                {
                    "functionDeclarations": [
                        {"name": t.name, "description": t.description, "parameters": t.parameters}
                        for t in tools
                    ]
                }
            ]
        answer = post(self.client, self.url, self.headers, body, self.version)
        try:
            used = answer["usageMetadata"]
            cached = used.get("cachedContentTokenCount", 0)
            usage = Usage(
                input=used["promptTokenCount"] - cached,
                cached_input=cached,
                output=used.get("candidatesTokenCount", 0) + used.get("thoughtsTokenCount", 0),
            )
            if not answer.get("candidates"):
                return Reply("", (), usage, "refused", {"role": "model", "parts": []})
            found = answer["candidates"][0]
            content = found.get("content") or {"role": "model", "parts": []}
            parts = content.get("parts", [])
            calls = tuple(
                ToolCall(part["functionCall"].get("id") or f"{_OURS}{len(turns)}-{i}",
                         part["functionCall"]["name"],
                         dict(part["functionCall"].get("args") or {}))
                for i, part in enumerate(parts)
                if "functionCall" in part
            )  # fmt: skip
            return Reply(
                text="".join(p["text"] for p in parts if "text" in p and not p.get("thought")),
                calls=calls,
                usage=usage,
                stopped="tools" if calls else _STOPPED[found["finishReason"]],
                raw=content,
            )
        except (KeyError, IndexError, TypeError) as error:
            raise ProviderError(f"{self.version} sent an answer we can't read") from error


def _content(turn: Turn) -> dict[str, Any]:
    match turn:
        case Ask(text):
            return {"role": "user", "parts": [{"text": text}]}
        case Reply():
            content: dict[str, Any] = turn.raw
            return content
        case Results(results):
            parts = [
                {
                    "functionResponse": {
                        "name": one.call.name,
                        **({} if one.call.id.startswith(_OURS) else {"id": one.call.id}),
                        "response": {"error" if one.failed else "result": one.text},
                    }
                }
                for one in results
            ]
            return {"role": "user", "parts": parts}
