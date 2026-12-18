"""No key file, and nothing that looks like a provider's key, may be committed.

Runs on every file git tracks or is about to commit, so it fails before a push.
"""

import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KEY_FILES = re.compile(r"(^|/)(\.env(\..*)?|\.dev\.vars(\..*)?)$")
ALLOWED = {".env.example"}
KEY_LOOKS = re.compile(
    r"sk-(?:ant)-[A-Za-z0-9_\-]{20,}"  # Anthropic
    r"|sk-(proj-)?[A-Za-z0-9_\-]{32,}"  # OpenAI and DeepSeek
    r"|AIza[0-9A-Za-z_\-]{35}"  # Google
)


def committed() -> list[str]:
    found = subprocess.run(
        ["git", "ls-files", "--cached", "-z"], cwd=ROOT, capture_output=True, check=True
    )
    return [name for name in found.stdout.decode().split("\0") if name]


def test_no_key_file_is_committed() -> None:
    files = [name for name in committed() if KEY_FILES.search(name)]
    assert set(files) <= ALLOWED, f"key files must never be committed: {files}"


def test_no_file_holds_something_that_looks_like_a_key() -> None:
    found = []
    for name in committed():
        path = ROOT / name
        if not path.is_file():
            continue
        text = path.read_bytes().decode("utf-8", errors="ignore")
        if KEY_LOOKS.search(text):
            found.append(name)
    assert not found, f"these files hold what looks like an API key: {found}"


def test_the_patterns_catch_keys_and_key_files() -> None:
    made_up = ["-".join(("sk", "ant", "api03", "x" * 40)), "sk-proj-" + "y" * 40, "AIza" + "z" * 35]
    assert all(KEY_LOOKS.search(one) for one in made_up)
    assert not KEY_LOOKS.search("ANTHROPIC_API_KEY=")
    for name in (".env", "web/.env.local", "workers/llm-proxy/.dev.vars"):
        assert KEY_FILES.search(name)
    assert not KEY_FILES.search("trials/keys.py")
