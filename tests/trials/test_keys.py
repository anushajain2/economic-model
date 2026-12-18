import os
from pathlib import Path

import pytest

from trials.keys import KeysFileError, load_keys, read_keys


def test_keys_are_read_as_name_and_value() -> None:
    text = "# a comment\n\nexport FIRST_KEY=abc\nSECOND_KEY = \"d=e\"\nTHIRD_KEY='f'\nEMPTY=\n"
    assert read_keys(text) == {
        "FIRST_KEY": "abc",
        "SECOND_KEY": "d=e",
        "THIRD_KEY": "f",
        "EMPTY": "",
    }


def test_a_broken_line_is_named_without_showing_what_it_holds() -> None:
    with pytest.raises(KeysFileError, match="line 2") as caught:
        read_keys("GOOD=1\nsecret-value-here\n")
    assert "secret" not in str(caught.value)


def test_the_terminal_wins_and_empty_values_are_skipped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RIPPLE_TEST_SET", "from terminal")
    monkeypatch.delenv("RIPPLE_TEST_NEW", raising=False)
    monkeypatch.delenv("RIPPLE_TEST_EMPTY", raising=False)
    keys = tmp_path / ".env"
    keys.write_text("RIPPLE_TEST_SET=from file\nRIPPLE_TEST_NEW=new\nRIPPLE_TEST_EMPTY=\n")
    assert load_keys(keys) == ["RIPPLE_TEST_NEW"]
    assert os.environ["RIPPLE_TEST_SET"] == "from terminal"
    assert os.environ["RIPPLE_TEST_NEW"] == "new"
    assert "RIPPLE_TEST_EMPTY" not in os.environ
    monkeypatch.delenv("RIPPLE_TEST_NEW")


def test_no_file_changes_nothing(tmp_path: Path) -> None:
    assert load_keys(tmp_path / ".env") == []


def test_the_example_file_lists_every_key_and_holds_none() -> None:
    example = read_keys((Path(__file__).resolve().parents[2] / ".env.example").read_text())
    assert set(example) >= {"ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY"}
    assert not any(example.values())
