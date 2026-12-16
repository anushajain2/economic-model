"""Monthly producer prices. Used only to check the model against past events."""

from pathlib import Path

import pandas as pd

from pipeline.parse.reading import one_member, read_series


def parse(folder: Path) -> dict[str, pd.DataFrame]:
    file = one_member(folder, "pc.data.0.Current")
    return {"producer_prices": read_series(file, "producer prices")}
