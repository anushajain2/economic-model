"""Monthly jobs by month. Used only to check the model against past events."""

from pathlib import Path

import pandas as pd

from pipeline.parse.reading import one_member, read_series


def parse(folder: Path) -> dict[str, pd.DataFrame]:
    file = one_member(folder, "ce.data.0.AllCESSeries")
    return {"monthly_series": read_series(file, "jobs by month")}
