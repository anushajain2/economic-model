"""Monthly consumer prices."""

from pathlib import Path

import pandas as pd

from pipeline.parse.reading import one_member, read_series


def parse(folder: Path) -> dict[str, pd.DataFrame]:
    file = one_member(folder, "cu.data.0.Current")
    return {"consumer_prices": read_series(file, "consumer prices")}
