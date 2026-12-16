"""The invented country as a complete snapshot, and the engine run on it."""

from dataclasses import replace
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from ripple_engine.adoption import occupation_saving
from ripple_engine.conventions import ActivityStatus
from ripple_engine.run import run
from ripple_engine.store import load_snapshot, save_snapshot
from ripple_engine.types import (
    ContractError,
    ExposureArrays,
    PolicyArrays,
    Snapshot,
    SnapshotVersions,
    SourceRecord,
    SparseMatrix,
)

from pipeline.build import BaseYearData, build_base
from pipeline.crosswalks.industries import INDUSTRIES
from pipeline.labels import INDUSTRY_NAMES
from pipeline.laws import read_laws
from pipeline.release import SOURCES, TRIALS, assemble, load_base, save_base
from pipeline.sources import load_sources
from tests.fixtures import country
from tests.fixtures.toy.policies import toy_policies
from tests.fixtures.toy.snapshot import VERSIONS as TOY_VERSIONS
from tests.fixtures.toy.snapshot import toy_params, toy_scenario
from tests.pipeline.test_build import PARAMS, TABLES
from tests.pipeline.test_laws import toy_files, write

VERSIONS = SnapshotVersions.model_validate(TOY_VERSIONS)


@cache
def built(folder: Path) -> BaseYearData:
    laws = read_laws(write(folder, toy_files()))
    return build_base(
        TABLES, laws, country.STATES, PARAMS, 1, size=900, industries=country.INDUSTRIES
    )


@pytest.fixture(scope="module")
def base(tmp_path_factory: pytest.TempPathFactory) -> BaseYearData:
    return built(tmp_path_factory.mktemp("laws"))


def exposure(base: BaseYearData) -> ExposureArrays:
    """Made-up trials: AI saves 40% of planning time and 10% of explaining time."""
    work = base.tasks
    saving = np.array([[0.3, 0.4, 0.5], [0.05, 0.1, 0.15]])
    none = SparseMatrix(
        work.weights.rows, work.weights.cols, np.zeros_like(work.weights.values), work.weights.shape
    )
    by_job = [
        occupation_saving(
            work.weights.values, work.activity, work.weights.cols, saving[:, i],
            none.values, len(base.occupations),
        )
        for i in range(3)
    ]  # fmt: skip
    return ExposureArrays(
        task_weight=work.weights,
        task_activity=work.activity,
        activity_saving=saving,
        activity_status=np.full(2, ActivityStatus.TESTED, dtype=np.int64),
        limit_discount=none,
        limit_discount_low=none,
        limit_discount_high=none,
        H=np.array(by_job).T,
        ai_cost_share=np.full(3, 0.1),
        kappa=base.kappa[:, 1],
        kappa_low=base.kappa[:, 0],
        kappa_high=base.kappa[:, 2],
        adoption_today=base.adoption_today,
    )


def policies() -> PolicyArrays:
    toy = toy_policies()
    return replace(toy, company=np.tile(toy.company[:1], (len(country.INDUSTRIES), 1, 1)))


def sources() -> list[SourceRecord]:
    names = sorted({name for group in SOURCES.values() for name in group})
    return [
        SourceRecord.model_validate(
            {"id": n, "title": n, "source_type": "law", "release": "1", "sha256": {}}
        )
        for n in names
    ]


def snapshot(base: BaseYearData) -> Snapshot:
    return assemble(base, exposure(base), policies(), VERSIONS, sources(), placeholder=True)


def test_every_source_named_exists() -> None:
    known = {source.id for source in load_sources()} | {TRIALS, "ripple_behaviour"}
    assert {name for group in SOURCES.values() for name in group} <= known
    assert set(INDUSTRY_NAMES) == set(INDUSTRIES)


def test_made_up_measurements_are_marked(base: BaseYearData) -> None:
    whole = snapshot(base)
    assert whole.meta.placeholder
    marked = {name.split(".")[0] for name, entry in whole.meta.arrays.items() if entry.placeholder}
    assert marked == {"exposure", "policies"}
    assert [item.label for item in whole.meta.states] == ["California", "Ohio"]
    for name in ("limit_discount", "kappa"):
        ends = [whole.meta.arrays[f"exposure.{name}{end}"].source_ids for end in ("_low", "_high")]
        assert ends == [whole.meta.arrays[f"exposure.{name}"].source_ids] * 2
    with pytest.raises(ValueError, match="unknown sources"):
        assemble(base, exposure(base), policies(), VERSIONS, sources()[1:], placeholder=True)


def test_the_base_year_can_be_kept_between_steps(base: BaseYearData, tmp_path: Path) -> None:
    save_base(base, tmp_path)
    again = load_base(tmp_path)
    assert again.tasks.tasks == base.tasks.tasks
    assert again.foreign_share == base.foreign_share
    assert again.job_titles == base.job_titles
    np.testing.assert_array_equal(again.labour.emp, base.labour.emp)
    np.testing.assert_array_equal(again.kappa, base.kappa)
    pd.testing.assert_frame_equal(again.savings_gaps, base.savings_gaps, check_dtype=False)
    snapshot(again)


def test_the_engine_runs_on_it_and_its_baseline_stays_put(
    base: BaseYearData, tmp_path: Path
) -> None:
    save_snapshot(snapshot(base), tmp_path)
    whole = load_snapshot(tmp_path)
    result = run(whole, toy_scenario(horizon_quarters=12), toy_params(), seed=1)
    names = ("employment.total", "wages.total", "income.disposable.total")
    for name, most in zip(names, (0.01, 0.015, 0.015), strict=True):
        values = np.asarray(result.baseline[name])
        np.testing.assert_allclose(values, values[0], rtol=most, err_msg=name)
    unemployment = np.asarray(result.baseline["unemployment.total"])
    np.testing.assert_allclose(unemployment, unemployment[0], rtol=0.15)
    employment = result.baseline["employment.total"]
    assert employment[0] == pytest.approx(base.labour.emp.sum(), rel=0.01)
    assert result.diff["adoption.industry"][-1].min() > 0
    assert result.diff["freed_hours.industry"][-1].sum() > 0


def test_a_tampered_snapshot_is_refused(base: BaseYearData, tmp_path: Path) -> None:
    save_snapshot(snapshot(base), tmp_path)
    (tmp_path / "rules.npz").write_bytes(b"something else")
    with pytest.raises(ContractError, match="published with"):
        load_snapshot(tmp_path)
