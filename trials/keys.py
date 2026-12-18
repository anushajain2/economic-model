"""Keys for the AI providers, read from a `.env` file that git never commits."""

import os
from pathlib import Path

KEYS_FILE = ".env"  # in the project folder; listed in .gitignore


class KeysFileError(ValueError):
    """A line of the keys file can't be read. Says which line, never what it holds."""


def read_keys(text: str) -> dict[str, str]:
    """NAME=value lines. Blank lines and lines starting with # are skipped; an `export ` in
    front and quotes around the value are allowed."""
    found = {}
    for number, line in enumerate(text.splitlines(), start=1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        line = line.removeprefix("export ").strip()
        name, equals, value = line.partition("=")
        name, value = name.strip(), value.strip()
        if not equals or not name.isidentifier():
            raise KeysFileError(f"line {number} of the keys file is not NAME=value")
        if len(value) > 1 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        found[name] = value
    return found


def load_keys(path: Path) -> list[str]:
    """Put the file's keys in the environment and return their names.

    A variable already set in the environment wins over the file. No file: nothing happens.
    """
    if not path.is_file():
        return []
    added = []
    for name, value in read_keys(path.read_text(encoding="utf-8")).items():
        if value and name not in os.environ:
            os.environ[name] = value
            added.append(name)
    return added
