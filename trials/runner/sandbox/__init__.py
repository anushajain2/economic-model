"""A locked box for each attempt: no network, little memory, and only the sample's files."""

import json
import os
import shutil
import subprocess
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import Protocol, Self

IMAGE = "ripple-trials"
MOST_TEXT = 20_000  # characters shown from one tool call
LARGEST_FILE = 5_000_000  # bytes kept
_DOCKER_SECONDS = 60
_OUT_OF_TIME = 124  # what the `timeout` command returns


@dataclass(frozen=True)
class Outcome:
    text: str
    failed: bool


class Sandbox(Protocol):
    def run(self, code: str, data: str, seconds: float) -> Outcome:
        """Run Python inside the box, with `data` as its standard input."""
        ...

    def files(self) -> dict[str, bytes]:
        """Everything in the box's work folder."""
        ...


def start_command(folder: Path, image: str = IMAGE) -> list[str]:
    """How a box starts: no network, two processors, 2 GB, no privileges, a read-only system."""
    return [
        "docker", "run", "--detach", "--rm", "--init",
        "--network", "none",
        "--cpus", "2", "--memory", "2g", "--memory-swap", "2g", "--pids-limit", "256",
        "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
        "--read-only", "--tmpfs", "/tmp:size=512m",
        "--user", f"{os.getuid()}:{os.getgid()}",
        "--env", "HOME=/tmp", "--env", "MPLCONFIGDIR=/tmp",
        "--volume", f"{folder}:/work", "--workdir", "/work",
        image, "sleep", "infinity",
    ]  # fmt: skip


class DockerSandbox:
    """One container for one attempt. Use it in a `with` block, which always removes it."""

    def __init__(self, inputs: Mapping[str, bytes], image: str = IMAGE) -> None:
        self.inputs, self.image = inputs, image

    def __enter__(self) -> Self:
        self.folder = Path(tempfile.mkdtemp(prefix="ripple-trial-")).resolve()
        for name, content in self.inputs.items():
            (self.folder / Path(name).name).write_bytes(content)
        try:
            found = subprocess.run(
                start_command(self.folder, self.image),
                capture_output=True, text=True, check=True, timeout=_DOCKER_SECONDS,
            )  # fmt: skip
        except subprocess.CalledProcessError as error:
            shutil.rmtree(self.folder)
            raise RuntimeError(f"the sandbox didn't start: {error.stderr.strip()}") from error
        self.container = found.stdout.strip()
        return self

    def __exit__(
        self, kind: type[BaseException] | None, error: BaseException | None,
        trace: TracebackType | None,
    ) -> None:  # fmt: skip
        subprocess.run(
            ["docker", "kill", self.container],
            capture_output=True, check=False, timeout=_DOCKER_SECONDS,
        )  # fmt: skip
        shutil.rmtree(self.folder, ignore_errors=True)

    def run(self, code: str, data: str, seconds: float) -> Outcome:
        limit = max(1, round(seconds))
        command = ["docker", "exec", "--interactive", self.container]
        command += ["timeout", "--kill-after=5", str(limit), "python", "-c", code]
        found = subprocess.run(
            command, input=data.encode(), capture_output=True, check=False,
            timeout=limit + _DOCKER_SECONDS,
        )  # fmt: skip
        text = (found.stdout + found.stderr).decode(errors="replace")
        if found.returncode == _OUT_OF_TIME:
            text += f"\nStopped after {limit} seconds."
        return Outcome(text, found.returncode != 0)

    def files(self) -> dict[str, bytes]:
        return read_folder(self.folder)


def read_folder(folder: Path) -> dict[str, bytes]:
    """Ordinary files under a folder, by relative path. Links are skipped: one could point at a
    file outside the box."""
    found = {}
    for place, folders, names in os.walk(folder, followlinks=False):
        folders.sort()
        for name in sorted(names):
            path = Path(place) / name
            if path.is_symlink() or not path.is_file() or path.stat().st_size > LARGEST_FILE:
                continue
            found[path.relative_to(folder).as_posix()] = path.read_bytes()
    return found


# --- the tools every system gets ---

_LIST = """
import os
for place, folders, names in os.walk('.'):
    for name in sorted(names):
        path = os.path.join(place, name)
        print(os.path.relpath(path), os.path.getsize(path), 'bytes')
"""
_READ = """
import json, sys
print(open(json.load(sys.stdin)['path'], encoding='utf-8', errors='replace').read())
"""
_WRITE = """
import json, os, sys
asked = json.load(sys.stdin)
os.makedirs(os.path.dirname(asked['path']) or '.', exist_ok=True)
open(asked['path'], 'w', encoding='utf-8').write(asked['text'])
print('saved', asked['path'])
"""


def use_tool(box: Sandbox, name: str, arguments: Mapping[str, object], seconds: float) -> Outcome:
    """Do what a tool call asks, inside the box. A bad call is an answer, not a crash."""
    needed = {"list_files": (), "read_file": ("path",), "write_file": ("path", "text"),
              "run_python": ("code",)}  # fmt: skip
    if name not in needed:
        return Outcome(f"there is no tool called {name}", True)
    if missing := [one for one in needed[name] if not isinstance(arguments.get(one), str)]:
        return Outcome(f"{name} needs {' and '.join(missing)} as text", True)
    if name == "run_python":
        found = box.run(str(arguments["code"]), "", seconds)
    else:
        code = {"list_files": _LIST, "read_file": _READ, "write_file": _WRITE}[name]
        found = box.run(code, json.dumps(dict(arguments)), seconds)
    if len(found.text) > MOST_TEXT:
        rest = len(found.text) - MOST_TEXT
        text = f"{found.text[:MOST_TEXT]}\n[{rest} more characters not shown]"
        return Outcome(text, found.failed)
    return found
