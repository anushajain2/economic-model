"""People are conserved: adults change status, but nobody appears or disappears."""

import math
from dataclasses import dataclass

import numpy as np

from ripple_engine.conventions import POPULATION_TOLERANCE_RELATIVE, FloatArray, Status
from ripple_engine.types import PersonState


class PopulationError(Exception):
    """People don't add up. Nothing may catch this to carry on."""


@dataclass(frozen=True)
class Counts:
    """Number of adult records, and the number of real adults they stand for."""

    records: int
    weighted: float


def start_counts(persons: PersonState, weights: FloatArray) -> Counts:
    """Adults at the start of a run. weights: real adults per record."""
    return Counts(records=persons.status.size, weighted=float(weights.sum()))


def population_check(
    persons: PersonState, weights: FloatArray, start: Counts, quarter: int
) -> None:
    """Raise unless adults summed over every status equal the starting count.

    Exact on records; within 1e-9 relative on weighted totals.
    """
    status = persons.status
    if ((status < 0) | (status >= len(Status))).any():
        raise PopulationError(f"quarter {quarter}: someone has an unknown status")
    records = int(np.bincount(status, minlength=len(Status)).sum())
    if records != start.records:
        raise PopulationError(f"quarter {quarter}: {records} adults, started with {start.records}")
    if weights.shape != status.shape:
        raise PopulationError(f"quarter {quarter}: weights don't match the adult records")
    weighted = float(np.bincount(status, weights=weights, minlength=len(Status)).sum())
    if not math.isclose(weighted, start.weighted, rel_tol=POPULATION_TOLERANCE_RELATIVE):
        raise PopulationError(
            f"quarter {quarter}: weighted adults {weighted}, started with {start.weighted}"
        )
