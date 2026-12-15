"""The test loop, the locked box, the provider adapters and prices."""

import json
import subprocess
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, nullcontext
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from tests.fixtures.fake_ai import FakeAI, FakeBox, calls, says
from tests.trials.test_scoring import sample
from trials.models import Attempt, System, Usage
from trials.prices import LongRates, PostedPrice, cost, price_on, read_prices
from trials.runner.adapters.anthropic import AnthropicAdapter
from trials.runner.adapters.base import (
    Adapter,
    Ask,
    ProviderError,
    Reply,
    Results,
    ToolCall,
    ToolResult,
)
from trials.runner.adapters.gemini import GeminiAdapter
from trials.runner.adapters.http import post
from trials.runner.adapters.openai import OpenAIAdapter
from trials.runner.adapters.openai_compatible import OpenAICompatibleAdapter
from trials.runner.harness import TOOLS, Limits, run_attempt
from trials.runner.sandbox import (
    IMAGE,
    MOST_TEXT,
    DockerSandbox,
    read_folder,
    start_command,
    use_tool,
)
from trials.runner.systems import connect, missing_systems, read_systems

DAY = date(2026, 12, 1)
SYSTEM = System(id="x", provider="Acme", version="x-1", adapter="anthropic")
PRICE = PostedPrice(
    provider="Acme", version="x-1", input=10, cached_input=1, cache_write=12, output=50,
    read_on=DAY, page="https://example.com/prices",
)  # fmt: skip


ROOMY = Limits(1800, 5)


def clock(step: float) -> Callable[[], float]:
    def ticks() -> Iterator[float]:
        now = 0.0
        while True:
            yield now
            now += step

    made = ticks()
    return lambda: next(made)


def attempt(
    ai: Adapter, box: FakeBox, limits: Limits = ROOMY, step: float = 1
) -> tuple[Attempt, dict[str, bytes]]:
    return run_attempt("t", sample("s"), SYSTEM, ai, box, PRICE, limits, DAY, clock(step))


def test_a_system_reads_works_saves_and_finishes() -> None:
    ai = FakeAI(
        calls("read_file", path="notes.txt"),
        calls("write_file", path="memo.md", text="Dear all"),
        says("It's in memo.md."),
    )
    found, files = attempt(ai, FakeBox({"notes.txt": b"Facts."}))
    assert found.end_reason == "done"
    assert files == {"memo.md": b"Dear all", "answer.md": b"It's in memo.md."}
    assert found.output_files == ("answer.md", "memo.md")
    assert found.cost_usd == pytest.approx(3 * (1_000 * 10 + 100 * 50) / 1e6)
    assert found.usage == Usage(input=3_000, output=300)
    assert "Facts." in found.transcript
    assert "Dear all" in found.transcript


def test_earlier_turns_never_change_and_tools_are_the_same() -> None:
    ai = FakeAI(calls("list_files"), calls("run_python", code="1"), says("Done."))
    attempt(ai, FakeBox({}))
    (one, first, tools), (two, second, _), (_, third, _) = ai.sent
    assert first == (Ask("Write a note."),)
    assert second[: len(first)] == first
    assert third[: len(second)] == second
    assert one == two
    assert tools == TOOLS
    assert "x-1" not in one


def test_limits_end_an_attempt_and_keep_the_work() -> None:
    save = calls("write_file", path="part.md", text="Half")
    slow, files = attempt(FakeAI(save), FakeBox({}), Limits(30, 100), step=2)
    assert slow.end_reason == "time_limit"
    assert files["part.md"] == b"Half"
    dear, files = attempt(FakeAI(save), FakeBox({}), Limits(1e9, 0.05), step=1)
    assert dear.end_reason == "cost_limit"
    assert dear.cost_usd == pytest.approx(0.06)  # the fourth reply goes over
    assert files["part.md"] == b"Half"


def test_refusals_count_and_service_failures_do_not() -> None:
    no = Reply("", (), Usage(), "refused")
    assert attempt(FakeAI(no), FakeBox({}))[0].end_reason == "error"

    def down(_: object) -> Reply:
        raise ProviderError("busy")

    with pytest.raises(ProviderError):
        attempt(FakeAI(down), FakeBox({}))


def test_cut_off_messages_carry_on_without_running_half_a_call() -> None:
    call = ToolCall("1", "write_file", {"path": "a.md", "text": "Hal"})
    cut = Reply("", (call,), Usage(), "length")
    ai = FakeAI(cut, Reply("And", (), Usage(), "length"), says("Done."))
    found, files = attempt(ai, FakeBox({}))
    assert found.end_reason == "done"
    assert "a.md" not in files
    assert "cut off" in str(ai.sent[1][1][-1])
    assert "carry on" in str(ai.sent[2][1][-1])


def test_bad_tool_calls_are_answered() -> None:
    box = FakeBox({})
    assert use_tool(box, "browse", {}, 1).failed
    assert "needs text" in use_tool(box, "write_file", {"path": "a"}, 1).text
    assert use_tool(box, "read_file", {"unreadable": "{"}, 1).failed
    long = use_tool(FakeBox({"a": b"x" * (MOST_TEXT + 5)}), "read_file", {"path": "a"}, 1)
    assert long.text.endswith("[5 more characters not shown]")


def test_links_out_of_the_box_are_not_followed(tmp_path: Path) -> None:
    secret = tmp_path / "secret.txt"
    secret.write_text("key")
    box = tmp_path / "box"
    (box / "deep").mkdir(parents=True)
    (box / "deep" / "a.txt").write_text("fine")
    (box / "link.txt").symlink_to(secret)
    (box / "folder").symlink_to(tmp_path)
    assert read_folder(box) == {"deep/a.txt": b"fine"}


def test_box_has_no_network_or_privileges() -> None:
    command = " ".join(start_command(Path("/tmp/x")))
    for part in ("--network none", "--memory 2g", "--cap-drop ALL", "--read-only", "--user"):
        assert part in command


def _image_is_ready() -> bool:
    try:
        found = subprocess.run(["docker", "image", "inspect", IMAGE], capture_output=True,
                               check=False, timeout=20)  # fmt: skip
    except (OSError, subprocess.TimeoutExpired):
        return False
    return found.returncode == 0


@pytest.mark.skipif(not _image_is_ready(), reason="the trial image isn't built here")
def test_the_real_box() -> None:
    with DockerSandbox({"notes.txt": b"Facts."}) as box:
        assert use_tool(box, "read_file", {"path": "notes.txt"}, 20).text.strip() == "Facts."
        assert not use_tool(box, "write_file", {"path": "d/a.txt", "text": "Hi"}, 20).failed
        online = "import socket; socket.create_connection(('1.1.1.1', 443), 3)"
        assert use_tool(box, "run_python", {"code": online}, 20).failed
        slow = use_tool(box, "run_python", {"code": "while True: pass"}, 1)
        assert "Stopped after 1 seconds" in slow.text
        assert use_tool(box, "run_python", {"code": "open('/etc/x', 'w')"}, 20).failed
        assert box.files() == {"notes.txt": b"Facts.", "d/a.txt": b"Hi"}
        folder = box.folder
    assert not folder.exists()


# --- adapters ---

ASKED = ToolCall("1", "read_file", {"path": "a"})
TURNS = (Ask("Go"),)


class FakeClaude:
    """Stands in for the official library's client."""

    def __init__(self, reason: str, content: list[Any]) -> None:
        used = SimpleNamespace(input_tokens=5, cache_read_input_tokens=7,
                               cache_creation_input_tokens=None, output_tokens=9)  # fmt: skip
        self.message = SimpleNamespace(stop_reason=reason, content=content, usage=used)
        self.messages = self
        self.request: dict[str, Any] = {}

    def stream(self, **request: object) -> AbstractContextManager[Any]:
        self.request = dict(request)
        return nullcontext(SimpleNamespace(get_final_message=lambda: self.message))


def claude(reason: str, *content: object) -> tuple[AnthropicAdapter, FakeClaude]:
    client: Any = FakeClaude(reason, list(content))
    return AnthropicAdapter("claude-x", client, "high"), client


def test_claude_adapter() -> None:
    thinking = SimpleNamespace(type="thinking", thinking="", signature="s")
    text = SimpleNamespace(type="text", text="Let me look.")
    use = SimpleNamespace(type="tool_use", id="1", name="read_file", input={"path": "a"})
    adapter, client = claude("tool_use", thinking, text, use)
    reply = adapter.reply("Rules", TURNS, TOOLS)
    assert reply == Reply(
        "Let me look.", (ASKED,), Usage(input=5, cached_input=7, output=9), "tools"
    )
    adapter.reply("Rules", (*TURNS, reply, Results((ToolResult(ASKED, "Facts", True),))), TOOLS)
    sent = client.request
    assert sent["model"] == "claude-x"
    assert sent["output_config"] == {"effort": "high"}
    assert sent["messages"][1] == {"role": "assistant", "content": [thinking, text, use]}
    result = sent["messages"][2]["content"][0]
    assert (result["tool_use_id"], result["is_error"]) == ("1", True)
    assert not {"temperature", "fallbacks", "thinking", "tool_choice"} & set(sent)
    assert [tool["name"] for tool in sent["tools"]] == [tool.name for tool in TOOLS]


def test_claude_adapter_reports_refusals_and_surprises() -> None:
    assert claude("refusal")[0].reply("R", TURNS, ()).stopped == "refused"
    with pytest.raises(ProviderError, match="unknown reason"):
        claude("new_reason")[0].reply("R", TURNS, ())


def web(answer: dict[str, Any], seen: list[httpx.Request]) -> httpx.Client:
    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json=answer)

    return httpx.Client(transport=httpx.MockTransport(handle))


def test_openai_compatible_adapter() -> None:
    message = {"role": "assistant", "content": None, "reasoning_content": "Hm", "tool_calls": [
        {"id": "1", "type": "function",
         "function": {"name": "read_file", "arguments": '{"path": "a"}'}}]}  # fmt: skip
    answer = {
        "choices": [{"message": message, "finish_reason": "tool_calls"}],
        "usage": {"prompt_tokens": 12, "completion_tokens": 9,
                  "prompt_tokens_details": {"cached_tokens": 7}},
    }  # fmt: skip
    seen: list[httpx.Request] = []
    adapter = OpenAICompatibleAdapter("m-1", "https://ai.example/v1/", "key", web(answer, seen))
    reply = adapter.reply("Rules", TURNS, TOOLS)
    assert reply == Reply("", (ASKED,), Usage(input=5, cached_input=7, output=9), "tools")
    adapter.reply("Rules", (*TURNS, reply, Results((ToolResult(ASKED, "Facts"),))), TOOLS)
    sent = json.loads(seen[1].content)
    assert str(seen[1].url) == "https://ai.example/v1/chat/completions"
    assert seen[1].headers["Authorization"] == "Bearer key"
    assert sent["messages"] == [
        {"role": "system", "content": "Rules"}, {"role": "user", "content": "Go"}, message,
        {"role": "tool", "tool_call_id": "1", "content": "Facts"},
    ]  # fmt: skip


def test_openai_adapter() -> None:
    output = [
        {"type": "reasoning", "encrypted_content": "e"},
        {"type": "message", "content": [{"type": "output_text", "text": "Let me look."}]},
        {
            "type": "function_call",
            "call_id": "1",
            "name": "read_file",
            "arguments": '{"path": "a"}',
        },
    ]
    used = {"input_tokens": 15, "output_tokens": 9,
            "input_tokens_details": {"cached_tokens": 7, "cache_write_tokens": 3}}  # fmt: skip
    seen: list[httpx.Request] = []
    answer = {"status": "completed", "output": output, "usage": used}
    adapter = OpenAIAdapter("o-1", "key", web(answer, seen), "high")
    reply = adapter.reply("Rules", TURNS, TOOLS)
    usage = Usage(input=5, cached_input=7, cache_write=3, output=9)
    assert reply == Reply("Let me look.", (ASKED,), usage, "tools")
    adapter.reply("Rules", (*TURNS, reply, Results((ToolResult(ASKED, "Facts"),))), TOOLS)
    sent = json.loads(seen[1].content)
    result = {"type": "function_call_output", "call_id": "1", "output": "Facts"}
    assert sent["input"] == [{"role": "user", "content": "Go"}, *output, result]
    assert (sent["store"], sent["reasoning"]) == (False, {"effort": "high"})


@pytest.mark.parametrize(
    ("status", "why", "part", "expected"),
    [
        ("completed", None, "output_text", "finished"),
        ("completed", None, "refusal", "refused"),
        ("incomplete", "max_output_tokens", "output_text", "length"),
        ("incomplete", "content_filter", "output_text", "refused"),
    ],
)
def test_openai_endings(status: str, why: str | None, part: str, expected: str) -> None:
    answer = {
        "status": status, "incomplete_details": {"reason": why},
        "output": [{"type": "message", "content": [{"type": part, "text": "x"}]}],
        "usage": {"input_tokens": 1, "output_tokens": 1},
    }  # fmt: skip
    assert OpenAIAdapter("o", "k", web(answer, [])).reply("R", TURNS, ()).stopped == expected
    failed = OpenAIAdapter("o", "k", web(answer | {"status": "failed"}, []))
    with pytest.raises(ProviderError, match="can't read"):
        failed.reply("R", TURNS, ())


def test_gemini_adapter() -> None:
    content = {"role": "model", "parts": [
        {"text": "Hm", "thought": True}, {"text": "Let me look."},
        {"functionCall": {"name": "read_file", "args": {"path": "a"}}, "thoughtSignature": "s"},
    ]}  # fmt: skip
    answer = {
        "candidates": [{"content": content, "finishReason": "STOP"}],
        "usageMetadata": {"promptTokenCount": 12, "cachedContentTokenCount": 7,
                          "candidatesTokenCount": 4, "thoughtsTokenCount": 5},
    }  # fmt: skip
    seen: list[httpx.Request] = []
    adapter = GeminiAdapter("g-1", "key", web(answer, seen))
    reply = adapter.reply("Rules", TURNS, TOOLS)
    assert reply.usage == Usage(input=5, cached_input=7, output=9)
    assert (reply.text, reply.stopped, reply.calls[0].arguments) == (
        "Let me look.", "tools", {"path": "a"},
    )  # fmt: skip
    adapter.reply("Rules", (*TURNS, reply, Results((ToolResult(reply.calls[0], "F"),))), TOOLS)
    sent = json.loads(seen[1].content)
    assert "key" not in str(seen[1].url)
    assert sent["contents"][1] == content
    returned = sent["contents"][2]["parts"][0]["functionResponse"]
    assert returned == {"name": "read_file", "response": {"result": "F"}}
    content["parts"][2]["functionCall"]["id"] = "g7"
    named = adapter.reply("Rules", TURNS, TOOLS)
    adapter.reply("Rules", (*TURNS, named, Results((ToolResult(named.calls[0], "F"),))), TOOLS)
    last = json.loads(seen[-1].content)
    assert last["contents"][2]["parts"][0]["functionResponse"]["id"] == "g7"


def test_blocked_and_unreadable_answers() -> None:
    blocked = {"promptFeedback": {}, "usageMetadata": {"promptTokenCount": 3}}
    assert GeminiAdapter("g", "k", web(blocked, [])).reply("R", TURNS, ()).stopped == "refused"
    for adapter in (
        GeminiAdapter("g", "k", web({}, [])),
        OpenAICompatibleAdapter("m", "https://ai.example", "k", web({}, [])),
    ):
        with pytest.raises(ProviderError, match="can't read"):
            adapter.reply("R", TURNS, ())


def test_busy_services_are_tried_again() -> None:
    codes, waits = [429, 503, 200], list[float]()
    client = httpx.Client(
        transport=httpx.MockTransport(lambda _: httpx.Response(codes.pop(0), json={"ok": 1}))
    )
    assert post(client, "https://ai.example", {}, {}, "m", waits.append) == {"ok": 1}
    assert waits == [1, 2]
    codes[:] = [400]
    with pytest.raises(ProviderError, match="400"):
        post(client, "https://ai.example", {}, {}, "m", waits.append)
    codes[:] = [429] * 4
    with pytest.raises(ProviderError, match="still failing after 4"):
        post(client, "https://ai.example", {}, {}, "m", waits.append)


# --- prices and systems ---


def test_cost_uses_each_kind_of_token() -> None:
    used = Usage(input=1_000_000, cached_input=2_000_000, cache_write=500_000, output=100_000)
    assert cost(used, PRICE) == pytest.approx(10 + 2 + 6 + 5)


def test_long_prompts_cost_more_for_the_whole_request() -> None:
    long = LongRates(above=1_000, input=20, cached_input=2, cache_write=24, output=80)
    price = PRICE.model_copy(update={"long": long})
    at = Usage(input=400, cached_input=600, output=1_000)
    over = Usage(input=401, cached_input=600, output=1_000)
    assert cost(at, price) == pytest.approx((400 * 10 + 600 * 1 + 1_000 * 50) / 1e6)
    assert cost(over, price) == pytest.approx((401 * 20 + 600 * 2 + 1_000 * 80) / 1e6)


def test_price_is_the_one_posted_on_the_day() -> None:
    later = PRICE.model_copy(update={"read_on": date(2027, 1, 5), "output": 20.0})
    assert price_on([later, PRICE], "x-1", date(2026, 12, 31)) == PRICE
    assert price_on([PRICE, later], "x-1", date(2027, 1, 5)) == later
    with pytest.raises(ValueError, match="no posted price for x-1 on 2026-11-30"):
        price_on([PRICE], "x-1", date(2026, 11, 30))


def test_committed_systems_and_prices_can_be_read() -> None:
    systems = read_systems()
    assert len({one.id for one in systems}) == len(systems)
    assert missing_systems(systems) == []
    for one in systems:
        assert price_on(read_prices(), one.version, date(2027, 1, 1)).provider == one.provider


def test_what_a_published_trial_still_lacks() -> None:
    assert missing_systems([SYSTEM]) == [
        "systems from 2 more providers", "a system with open weights",
    ]  # fmt: skip


def test_keys_come_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    system = System(id="o", provider="O", version="o-1", adapter="openai_compatible",
                    base_url="https://ai.example/v1", key_variable="RIPPLE_TEST_KEY")  # fmt: skip
    monkeypatch.delenv("RIPPLE_TEST_KEY", raising=False)
    with pytest.raises(ValueError, match="set RIPPLE_TEST_KEY to use o"):
        connect(system)
    monkeypatch.setenv("RIPPLE_TEST_KEY", "k")
    with httpx.Client() as client:
        assert isinstance(connect(system, client), OpenAICompatibleAdapter)
        for kind, adapter in {"gemini": GeminiAdapter, "openai": OpenAIAdapter}.items():
            assert isinstance(connect(system.model_copy(update={"adapter": kind}), client), adapter)
        with pytest.raises(ValueError, match="needs a base_url"):
            connect(system.model_copy(update={"base_url": None}), client)
