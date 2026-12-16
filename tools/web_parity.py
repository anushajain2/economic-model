"""Check that Python for browsers gives the same numbers as ordinary Python.

Needs `make web-data` first: both sides run the files that visitors get.
"""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from ripple_engine.browser import Session
from ripple_engine.scenario import Scenario, from_url_token

from tools.web_data import OUT, ROOT

LARGEST_DIFFERENCE = 1e-9  # of the largest value in the series


def differences(one: dict[str, np.ndarray], other: dict[str, np.ndarray]) -> dict[str, float]:
    """The largest relative difference in each array. Raises if the names differ."""
    if one.keys() != other.keys():
        raise ValueError(f"the two sides have different results: {one.keys() ^ other.keys()}")
    return {
        name: float(
            np.abs(np.asarray(one[name], float) - np.asarray(other[name], float)).max(initial=0)
            / max(np.abs(np.asarray(one[name], float)).max(initial=0), np.finfo(float).tiny)
        )
        for name in one
    }


def main() -> int:
    site = json.loads((OUT / "site.json").read_text())
    files = {name: (OUT / "snapshot" / name).read_bytes() for name in site["snapshot"]}
    registry = files.pop("registry.json").decode()
    session = Session(files, registry, site["households"])
    worst = 0.0
    with tempfile.TemporaryDirectory() as folder:
        subprocess.run(
            ["node", "scripts/parity.mjs", folder], check=True, cwd=ROOT / "web",
            env=os.environ | {"NODE_NO_WARNINGS": "1"},
        )  # fmt: skip
        made = json.loads((Path(folder) / "made.json").read_text())
        for place, one in enumerate(made):
            # The scenario travels through a link written by the website.
            scenario = from_url_token(one["token"])
            wanted = Scenario.model_validate(one["scenario"])
            if scenario != wanted:
                raise ValueError("a link made by the website opens a different scenario")
            result = session._central(scenario)
            mine = {f"baseline/{name}": values for name, values in result.baseline.items()}
            mine |= {f"scenario/{name}": values for name, values in result.scenario.items()}
            with np.load(Path(folder) / f"{place}.npz") as stored:
                found = differences(mine, dict(stored))
            name, size = max(found.items(), key=lambda item: item[1])
            worst = max(worst, size)
            sys.stdout.write(f"{one['name']}: at most {size:.1e} apart ({name})\n")
    if worst > LARGEST_DIFFERENCE:
        sys.stderr.write("browsers would show different numbers\n")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
