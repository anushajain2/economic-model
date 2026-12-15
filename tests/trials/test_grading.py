"""Blind queues, the AI grader, work samples and the two local pages."""

import re
import threading
from pathlib import Path

import httpx
import numpy as np
import pytest

from tests.fixtures.fake_ai import FakeAI, gives, says
from tests.trials.test_scoring import attempt, grade, person, sample
from trials.archive import Archive, still_to_grade
from trials.grading.app import Grading
from trials.grading.llm_grader import grade as ai_grade
from trials.grading.llm_grader import pick_grader
from trials.grading.queue import Queue, build_queue, people_grade, scrub
from trials.llm import find_object
from trials.local_app import serve
from trials.models import System
from trials.samples.builder import decide, draft_sample
from trials.samples.review_app import Review

SYSTEMS = (
    System(id="x", provider="Acme", version="zeta-9-large", adapter="openai_compatible"),
    System(id="y", provider="Bolt", version="omni-2", adapter="openai_compatible"),
)
N = 45


def queue(seed: int = 1) -> Queue:
    samples = [sample(f"s{i}") for i in range(6)]
    attempts = [attempt(f"t{i}", f"s{i % 6}", "xy"[i % 2]) for i in range(N)]
    people = [person(f"s{i}", 30) for i in range(6)]
    contents = {
        one.id: {"zeta_output.TXT": "By Zeta-9-Large from ACME. Zetas."} for one in attempts
    }
    contents |= {one.id: {"mine.txt": "By me."} for one in people}
    return build_queue(samples, attempts, people, contents, SYSTEMS, np.random.default_rng(seed))


def test_queue_hides_who_made_what_and_mixes_in_people() -> None:
    made = queue()
    assert len(made.items) == N + 5
    assert len(made.controls) == 5  # a tenth of the queue
    assert {made.targets[one] for one in made.controls} <= {f"s{i}.p" for i in range(6)}
    shown = " ".join(str(item) for item in made.items).lower()
    for word in ("zeta-9-large", "acme", "bolt", "omni", "mine", "zeta_output", "person"):
        assert word not in shown
    assert "zetas" in shown  # an ordinary word that only starts the same way
    assert not set(made.targets.values()) & {item.id for item in made.items}
    order = [made.targets[item.id] for item in made.items]
    assert order != sorted(order)
    assert queue() == made
    assert queue(2) != made
    assert {name for item in made.items for name, _ in item.files} == {"output_1.txt"}


def test_queue_needs_enough_people() -> None:
    attempts = [attempt(f"t{i}", "s") for i in range(30)]
    with pytest.raises(ValueError, match="3 people's answers are needed, and there are 0"):
        build_queue([sample("s")], attempts, [], {}, SYSTEMS, np.random.default_rng(1))


def test_scrub_takes_the_longest_name_first() -> None:
    assert scrub("Omni-2 and OMNI", ["omni", "omni-2"]) == "[removed] and [removed]"


def test_a_quarter_goes_to_people_and_a_tenth_of_that_to_two() -> None:
    attempts = [attempt(f"t{i}", f"s{i % 2}", "xy"[i // 80]) for i in range(160)]
    once, twice = people_grade(attempts, {"s0": "a", "s1": "b"}, np.random.default_rng(1))
    assert len(once) == 40
    assert len(twice) == 4
    assert twice <= once
    system = {one.id: (one.system_id, one.sample_id) for one in attempts}
    counts = [sum(system[one] == group for one in once) for group in set(system.values())]
    assert counts == [10, 10, 10, 10]


VERDICT = {"note": "Clear.", "rating": "as_is", "check_minutes": 3, "fix_minutes": 0}


def test_ai_grader_sees_what_people_see() -> None:
    made = queue()
    item = next(one for one in made.items if one.id not in made.controls)
    judge = FakeAI(gives(VERDICT))
    found, _ = ai_grade(judge, "y", item, {"notes.txt": "Facts."}, made.targets[item.id])
    assert found is not None
    assert (found.target_id, found.grader_kind) == (made.targets[item.id], "llm")
    request = str(judge.sent[0])
    for word in ("Facts.", "Write a note.", "Be clear.", "[removed]"):
        assert word in request
    for word in ("zeta-9", "Acme", made.targets[item.id] + "'", item.id):
        assert word not in request


def test_bad_verdicts_are_asked_for_again_once() -> None:
    item = queue().items[0]
    judge = FakeAI(gives(VERDICT | {"rating": "great"}), gives(VERDICT))
    assert ai_grade(judge, "y", item, {}, "t")[0] is not None
    assert "That can't be used" in str(judge.sent[1])
    stubborn = FakeAI(says("I like it."))
    found, answer = ai_grade(stubborn, "y", item, {}, "t")
    assert found is None
    assert "no complete JSON object" in answer.problem
    assert len(stubborn.sent) == 2


def test_grader_comes_from_another_provider() -> None:
    assert pick_grader(SYSTEMS[0], SYSTEMS).id == "y"
    assert pick_grader(SYSTEMS[1], SYSTEMS).id == "x"
    assert pick_grader(SYSTEMS[0], SYSTEMS[:1]).id == "x"
    assert pick_grader(None, SYSTEMS).id == "x"


def test_find_object_takes_the_whole_answer() -> None:
    assert find_object('First {"a": 1}. Then {"b": {"c": 2}} and {broken') == {"b": {"c": 2}}


DRAFT = {
    "work_order": "Please sum up the notes.",
    "files": [{"name": "notes.txt", "content": "A, B"}],
    "grading_guide": "Mentions A and B.",
}


def test_drafts_become_samples() -> None:
    writer = FakeAI(gives(DRAFT))
    made, files, _ = draft_sample(
        writer, "t9.v1", ("a1", "Writing"), ("t9", "Write notes."), ("11-1011", "Chiefs"), "x"
    )
    assert made is not None
    assert (made.status, made.task_ids, made.input_files) == ("draft", ("t9",), ("notes.txt",))
    assert files == {"notes.txt": "A, B"}
    request = str(writer.sent[0])
    assert "Write notes." in request
    assert "Chiefs" in request


@pytest.mark.parametrize(
    "files",
    [
        [],
        [{"name": "../up.txt", "content": "x"}],
        [{"name": "run.sh", "content": "x"}],
        [{"name": "a.txt", "content": "x"}, {"name": "a.txt", "content": "y"}],
    ],
)
def test_unsafe_or_empty_drafts_are_refused(files: list[dict[str, str]]) -> None:
    writer = FakeAI(gives(DRAFT | {"files": files}))
    made, _, answer = draft_sample(writer, "v1", ("a", "A"), ("t", "T"), ("j", "J"), "x")
    assert made is None
    assert answer.problem


def test_decisions_need_a_name() -> None:
    draft = sample("s").model_copy(update={"status": "draft", "reviewer": None})
    assert decide(draft, True, " Ana ", "").reviewer == "Ana"
    assert decide(draft, False, "Ana", "Too easy").status == "rejected"
    with pytest.raises(ValueError, match="name of the person"):
        decide(draft, True, " ", "")


def test_archive_keeps_records_and_files(tmp_path: Path) -> None:
    archive = Archive(tmp_path)
    archive.save(sample("s"), {"notes.txt": "hello"})
    archive.save(attempt("t", "s"), {"deep/out.txt": b"x", "picture.png": b"\xff\xfe\x00"})
    assert archive.samples("approved") == [sample("s")]
    assert archive.samples("draft") == []
    assert archive.files("samples", "s") == {"notes.txt": b"hello"}
    assert archive.texts("attempts", "t") == {
        "deep/out.txt": "x", "picture.png": "[a file that isn't text, 3 bytes]",
    }  # fmt: skip
    archive.add_grade(grade("t", "as_is"))
    archive.add_grade(grade("t", "failed"))  # the same person changes their mind
    assert [one.rating for one in archive.grades()] == ["failed"]
    with pytest.raises(ValueError, match="safe file name"):
        archive.save(sample("s"), {"../../x": "y"})


def test_grading_list_shrinks(tmp_path: Path) -> None:
    made = queue()
    only = {"t0", "t1"}
    waiting = still_to_grade(made, [], "a", "human", only)
    assert len(waiting) == 2 + len(made.controls)
    done = [grade("t0", "as_is"), grade("t1", "as_is", who="person:b")]
    left = {made.targets[one] for one in still_to_grade(made, done, "a", "human", only)}
    assert "t0" not in left
    assert "t1" in left


def _visit(page: Review | Grading) -> tuple[httpx.Client, str]:
    server, address = serve(page.show, page.save, 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return httpx.Client(base_url=address), address


def _hidden(text: str, name: str) -> str:
    found = re.search(rf'name="{name}" value="([^"]*)"', text)
    assert found
    return found.group(1)


def test_review_page(tmp_path: Path) -> None:
    archive = Archive(tmp_path)
    draft = sample("s").model_copy(update={"status": "draft", "reviewer": None})
    archive.save(draft, {"notes.txt": "<script>alert(1)</script>"})
    client, _ = _visit(Review(archive, "Ana"))
    with client:
        first = client.get("/").text
        assert "&lt;script&gt;" in first
        assert "<script>" not in first
        form = {"token": _hidden(first, "token"), "sample": "s", "decision": "reject"}
        assert client.post("/", data=form).status_code == 400  # rejecting needs a reason
        assert client.post("/", data=form | {"token": "guess"}).status_code == 403
        assert client.get("/", headers={"Host": "evil.example"}).status_code == 403
        assert client.get("/other").status_code == 404
        assert archive.samples("draft")
        assert client.post("/", data=form | {"decision": "approve"}).status_code == 303
        assert "Nothing left" in client.get("/").text
    assert archive.samples("approved")[0].reviewer == "Ana"


def test_grading_page_is_blind(tmp_path: Path) -> None:
    made, archive = queue(), Archive(tmp_path)
    for i in range(6):
        archive.save(sample(f"s{i}"), {"notes.txt": "Facts."})
    client, _ = _visit(Grading(archive, made, "ana", {"t0"}))
    with client:
        for left in range(6, 0, -1):
            text = client.get("/").text
            assert f"{left} left" in text
            for word in ("Acme", "zeta-9", "s1.p", "person"):
                assert word not in text
            form = {"token": _hidden(text, "token"), "item": _hidden(text, "item"),
                    "rating": "as_is", "check_minutes": "2", "fix_minutes": "0"}  # fmt: skip
            assert client.post("/", data=form | {"check_minutes": "-1"}).status_code == 400
            assert client.post("/", data=form).status_code == 303
        assert "Nothing left" in client.get("/").text
    grades = archive.grades()
    assert len(grades) == 6
    assert {one.grader_kind for one in grades} == {"human"}
    assert "t0" in {one.target_id for one in grades}
