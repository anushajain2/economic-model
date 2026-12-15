from pathlib import Path

import pytest

from pipeline.registry import load_registry, missing_reasoning_files

ROOT = Path(__file__).resolve().parents[1]


def test_registry_file_is_valid_and_every_reasoning_file_exists() -> None:
    registry = load_registry(ROOT / "params" / "registry.yaml")
    assert missing_reasoning_files(registry, ROOT) == []


def test_unmeasured_parameters_are_marked_as_placeholders() -> None:
    registry = load_registry(ROOT / "params" / "registry.yaml")
    assert [e.id for e in registry.root if e.placeholder] == [
        "dividends.foreign_share",
        "prices.adjustment_speed",
        "work.gig_pay_ratio",
    ]


def test_missing_reasoning_file_is_reported(tmp_path: Path) -> None:
    path = tmp_path / "registry.yaml"
    path.write_text(
        "- {id: toy.rate, label: Toy, value: 0.5, range: null, distribution: null,\n"
        "   basis: reasoning, reference: docs/reasoning/toy.md, slider: null, used_by: [toy]}\n"
    )
    registry = load_registry(path)
    assert missing_reasoning_files(registry, tmp_path) == ["docs/reasoning/toy.md"]
    (tmp_path / "docs" / "reasoning").mkdir(parents=True)
    (tmp_path / "docs" / "reasoning" / "toy.md").write_text("Because.")
    assert missing_reasoning_files(registry, tmp_path) == []


def test_registry_file_must_be_a_list(tmp_path: Path) -> None:
    path = tmp_path / "registry.yaml"
    path.write_text("")
    with pytest.raises(ValueError, match="list"):
        load_registry(path)
