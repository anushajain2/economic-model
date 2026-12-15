from pathlib import Path

import numpy as np
import pytest
from ripple_engine import store
from ripple_engine.conventions import SHARES_TOLERANCE
from ripple_engine.run import run
from ripple_engine.types import ContractError, Kind, array_specs

from tests.fixtures.toy.snapshot import toy_params, toy_scenario, toy_snapshot

SNAPSHOT = toy_snapshot()


def test_a_saved_snapshot_comes_back(tmp_path: Path) -> None:
    store.save_snapshot(SNAPSHOT, tmp_path)
    loaded = store.load_snapshot(tmp_path)
    assert loaded.meta.model_copy(update={"files": {}}) == SNAPSHOT.meta
    for group, bundle in store.bundle_types().items():
        before, after = getattr(SNAPSHOT, group), getattr(loaded, group)
        for name, spec in array_specs(bundle).items():
            old, new = getattr(before, name), getattr(after, name)
            if spec.kind is Kind.SPARSE:
                assert old.shape == new.shape
                np.testing.assert_array_equal(old.values, new.values)
                np.testing.assert_array_equal(old.rows, new.rows)
            elif name == "hh_budget_shares":
                np.testing.assert_allclose(new, old, rtol=1e-6)
                np.testing.assert_allclose(new.sum(axis=1), 1, atol=SHARES_TOLERANCE)
            else:
                np.testing.assert_array_equal(old, new)
                assert old.dtype == new.dtype


def test_results_are_the_same_after_loading(tmp_path: Path) -> None:
    store.save_snapshot(SNAPSHOT, tmp_path)
    scenario, params = toy_scenario(horizon_quarters=4), toy_params()
    before = run(SNAPSHOT, scenario, params, seed=1)
    after = run(store.load_snapshot(tmp_path), scenario, params, seed=1)
    for name, values in before.diff.items():
        np.testing.assert_allclose(after.diff[name], values, rtol=1e-4, atol=1.0)


def test_files_repeat_exactly_and_changes_are_noticed(tmp_path: Path) -> None:
    assert store.snapshot_files(SNAPSHOT) == store.snapshot_files(SNAPSHOT)
    store.save_snapshot(SNAPSHOT, tmp_path)
    (tmp_path / "economy.npz").write_bytes((tmp_path / "labour.npz").read_bytes())
    with pytest.raises(ContractError, match=r"economy\.npz isn't the file"):
        store.load_snapshot(tmp_path)
