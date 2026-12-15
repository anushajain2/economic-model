"""The `ripple` command: run scenarios, build presets and make releases."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# The data steps aren't an installed package, so find them from any folder.
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
