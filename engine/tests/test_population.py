import numpy as np
import pytest
from ripple_engine.conventions import Status
from ripple_engine.population import PopulationError, population_check, start_counts
from ripple_engine.types import PersonState

WEIGHTS = np.array([10.0, 20.0, 30.0, 40.0, 50.0])


def people(*statuses: int) -> PersonState:
    n = len(statuses)
    codes, amounts = np.zeros(n, dtype=np.int64), np.zeros(n)
    return PersonState(
        status=np.array(statuses, dtype=np.int64),
        industry=codes,
        occupation=codes,
        state=codes,
        wage=amounts,
        hours=amounts,
        quarters_out=codes,
        ui_weeks_left=codes,
        reservation=amounts,
        retraining_left=codes,
    )


START = start_counts(people(0, 0, 0, 0, 1), WEIGHTS)


def test_start_counts() -> None:
    assert (START.records, START.weighted) == (5, 150.0)


def test_moving_three_people_out_of_work_passes() -> None:
    unemployed = Status.UNEMPLOYED
    population_check(people(unemployed, unemployed, unemployed, 0, 1), WEIGHTS, START, quarter=1)


def test_dropping_one_person_fails() -> None:
    with pytest.raises(PopulationError, match=r"quarter 3.*4.*5"):
        population_check(people(0, 0, 0, 0), WEIGHTS[:4], START, quarter=3)


def test_changing_a_weight_fails() -> None:
    with pytest.raises(PopulationError, match="weighted"):
        population_check(people(0, 0, 0, 0, 1), WEIGHTS + 1e-6, START, quarter=1)


def test_unknown_status_fails() -> None:
    for status in (-1, len(Status)):
        with pytest.raises(PopulationError, match="status"):
            population_check(people(0, 0, 0, 0, status), WEIGHTS, START, quarter=1)


def test_weights_must_match_the_records() -> None:
    with pytest.raises(PopulationError, match="weights"):
        population_check(people(0, 0, 0, 0, 1), WEIGHTS[:4], START, quarter=1)
