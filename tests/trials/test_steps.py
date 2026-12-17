"""Every command in order, on the invented country, with stand-ins for AI and Docker."""

import json
import re
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from ripple_engine.conventions import ActivityStatus
from ripple_engine.store import unpack
from ripple_engine.types import ExposureArrays

from pipeline.parse import save
from pipeline.parse.onet_db import CONTEXT
from pipeline.release import load_base, save_base
from tests.fixtures import country
from tests.fixtures.fake_ai import FakeAI, FakeBox, calls, gives, says
from tests.pipeline.test_build import build
from tests.trials.test_grading import DRAFT, VERDICT
from trials import __main__ as steps
from trials.archive import Archive
from trials.models import Grade, System
from trials.prices import PostedPrice
from trials.runner.adapters.base import Adapter, Ask, Reply, Turn
from trials.samples.builder import decide

SYSTEMS = tuple(
    System(id=name, provider=name.upper(), version=f"{name}-1", adapter="anthropic",
           open_weights=name == "delta")
    for name in ("alpha", "beta", "gamma", "delta")
)  # fmt: skip


class Box(FakeBox):
    def __enter__(self) -> "Box":
        return self

    def __exit__(self, *_: object) -> None:
        pass


def estimate(turns: Sequence[Turn]) -> Reply:
    """Repeat the first saving in the facts."""
    asked = turns[0]
    assert isinstance(asked, Ask)
    found = re.search(r": (-?[\d.]+) \(range", asked.text)
    assert found
    value = float(found.group(1))
    return gives({"reasoning": "Like the work above.", "low": value, "central": value,
                  "high": value})  # fmt: skip


@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    base = build(tmp_path / "first")
    save_base(base, tmp_path / "base")
    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "llm.yaml").write_text(
        yaml.safe_dump({"draft": "alpha", "reason": "alpha", "graders": ["alpha", "beta"]})
    )
    (tmp_path / "params").mkdir()
    (tmp_path / "params" / "registry.yaml").write_bytes(
        (steps.ROOT / "params" / "registry.yaml").read_bytes()
    )
    rows = [(f"{job}.00", one, 3.0) for job in base.occupations for one in CONTEXT]
    table = pd.DataFrame(rows, columns=["onet_occupation", "element", "value"])
    survey = {name: country.tables()[name] for name in ("licences", "occupation_codes")}
    save({"work_context": table} | survey, tmp_path / "tidy")
    prices = [
        PostedPrice.model_validate(
            {"provider": one.provider, "version": one.version, "input": 2, "cached_input": 1,
             "cache_write": 2, "output": 10, "read_on": "2026-01-01", "page": "https://a.example"}
        )
        for one in SYSTEMS
    ]  # fmt: skip
    for name, value in {
        "ROOT": tmp_path, "BASE": tmp_path / "base", "TIDY": tmp_path / "tidy",
        "ARCHIVE": tmp_path / "trials", "RESULTS": tmp_path / "results", "DockerSandbox": Box,
        "read_systems": lambda: SYSTEMS, "read_prices": lambda: prices,
        "read_anchors": lambda: (),  # none of the real ones exist in this country
    }.items():  # fmt: skip
        monkeypatch.setattr(steps, name, value)
    return tmp_path


def use(monkeypatch: pytest.MonkeyPatch, make: Callable[[System], Adapter]) -> None:
    monkeypatch.setattr(steps, "connect", make)


def test_from_drafts_to_the_numbers_the_model_reads(
    world: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    base, archive = load_base(world / "base"), Archive(world / "trials")
    assert steps.main(["plan", "--activities", "1"]) == 0
    assert "1 activities cover" in capsys.readouterr().out

    # Drafts stop at the spending limit, and the next run carries on where the last one stopped.
    use(monkeypatch, lambda _: FakeAI(gives(DRAFT)))
    steps.main(["draft", "--activities", "1", "--max-dollars", "0.001"])
    assert len(archive.samples()) == 1
    steps.main(["draft", "--activities", "1", "--max-dollars", "1"])
    drafts = archive.samples("draft")
    assert len({one.task_ids for one in drafts}) == len(drafts) >= 1
    archive.save(
        decide(drafts[0], False, "Ana", "Too easy"), archive.files("samples", drafts[0].id)
    )
    steps.main(["draft", "--activities", "1", "--max-dollars", "1"])
    assert f"{drafts[0].task_ids[0]}.v2" in {one.id for one in archive.samples("draft")}
    for one in archive.samples("draft"):
        archive.save(decide(one, True, "Ana", ""))

    # Every system does every sample once.
    use(monkeypatch, lambda _: FakeAI(calls("write_file", path="a.md", text="A"), says("Done.")))
    assert steps.main(["run", "--max-dollars", "1"]) == 1  # one attempt might cost $5
    assert archive.attempts() == []
    assert steps.main(["run", "--max-dollars", "100"]) == 0
    approved = archive.samples("approved")
    assert len(archive.attempts()) == len(SYSTEMS) * len(approved)
    assert steps.main(["run", "--max-dollars", "100"]) == 0
    assert "spent $0.00" in capsys.readouterr().out

    answer = world / "mine"
    answer.mkdir()
    (answer / "mine.md").write_text("Mine")
    for one in approved:
        steps.main(["baseline", "--sample", one.id, "--job", "clerk", "--minutes", "60",
                    "--folder", str(answer)])  # fmt: skip
    with pytest.raises(ValueError, match="isn't an approved sample"):
        steps.baseline("nope", "clerk", 5, answer)

    use(monkeypatch, lambda _: FakeAI(gives(VERDICT)))
    assert steps.main(["grade", "--max-dollars", "1"]) == 0
    count = len(archive.grades())
    assert count >= len(archive.attempts())
    steps.main(["grade", "--max-dollars", "1"])
    assert len(archive.grades()) == count

    # Too few people have graded to trust the AI grader, so the results wait.
    use(monkeypatch, lambda _: FakeAI(estimate))
    with pytest.raises(ValueError, match="need a person's grade"):
        steps.main(["results", "--max-dollars", "1"])
    for attempt in archive.attempts():
        fix = 0 if attempt.system_id == "beta" else 30
        archive.add_grade(
            Grade(target_id=attempt.id, grader_id="ana", grader_kind="human",
                        rating="small_fixes", check_minutes=6, fix_minutes=fix)
        )  # fmt: skip
    assert steps.main(["results", "--max-dollars", "1"]) == 0
    summary = json.loads((world / "results" / "summary.json").read_text())
    assert summary["level_system"] == "beta"
    found = unpack(ExposureArrays, (world / "results" / "exposure.npz").read_bytes())
    desk = found.activity_status != ActivityStatus.PHYSICAL
    np.testing.assert_allclose(found.activity_saving[desk], 0.9)
    assert (found.activity_saving[~desk] == 0).all()
    assert found.H.shape == (len(base.occupations), 3)
    assert (found.H < 0.9).all()  # limits take some of it away
    assert (found.H >= 0).all()


def test_results_need_enough_systems(world: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(steps, "read_systems", lambda: SYSTEMS[:2])
    assert steps.main(["results", "--max-dollars", "1"]) == 1
