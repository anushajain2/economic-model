import dataclasses
from typing import Any

import numpy as np
import pytest
from pydantic import ValidationError
from ripple_engine import types as t
from ripple_engine.conventions import Situation, SourceType, Unit

SIZES = {"I": 2, "O": 2, "D": 2, "T": 3, "S": 2, "K": 2, "H": 2, "P": 3, "B": 2, "R": 2}


def eye(n_rows: int, n_cols: int) -> t.SparseMatrix:
    n = min(n_rows, n_cols)
    return t.SparseMatrix(np.arange(n), np.arange(n), np.ones(n), (n_rows, n_cols))


def make_bundle(cls: type[Any], **overrides: Any) -> Any:
    """A bundle of zeros (or sparse identities) with the declared shapes."""
    values: dict[str, Any] = {}
    for name, spec in t.array_specs(cls).items():
        shape = tuple(SIZES[d] if isinstance(d, str) else d for d in spec.dims)
        values[name] = eye(*shape) if spec.kind is t.Kind.SPARSE else np.zeros(shape, spec.dtype)
    return cls(**(values | overrides))


GROUPS: dict[str, type[Any]] = {
    "economy": t.EconomyArrays,
    "labour": t.LabourArrays,
    "exposure": t.ExposureArrays,
    "households": t.HouseholdArrays,
    "rules": t.RulesArrays,
    "transitions": t.TransitionArrays,
    "bridge": t.BridgeArrays,
    "policies": t.PolicyArrays,
}


def meta_dict() -> dict[str, Any]:
    def codes(*names: str) -> list[dict[str, str]]:
        return [{"code": n, "label": f"Label {n}"} for n in names]

    return {
        "versions": {"data": "2024.1", "trials": "1.0", "behaviour": "1.0"},
        "base_year": 2024,
        "placeholder": True,
        "industries": codes("111CA", "HS"),
        "occupations": codes("43-4051", "47-2181"),
        "occupation_groups": codes("office", "manual"),
        "activities": codes("d1", "d2"),
        "tasks": codes("t1", "t2", "t3"),
        "states": codes("39", "06"),
        "spending_categories": codes("food", "rent"),
        "ai_supplier_mask": [False, True],
        "n_households": 2,
        "n_persons": 3,
        "n_household_types": 2,
        "n_tax_rates": 2,
        "sources": [
            {
                "id": "toy",
                "title": "Invented toy data",
                "source_type": "ripple_measurement",
                "release": "1",
                "sha256": {"toy.csv": "a" * 64},
            }
        ],
        "files": {"economy.npz": "b" * 64},
        "arrays": {
            f"{group}.{name}": {
                "dims": list(spec.dims),
                "unit": spec.unit.value,
                "source_ids": ["toy"],
                "placeholder": True,
            }
            for group, cls in GROUPS.items()
            for name, spec in t.array_specs(cls).items()
        },
    }


def make_snapshot(meta: dict[str, Any] | None = None, **overrides: Any) -> t.Snapshot:
    groups = {"households": make_households()}
    groups |= {g: make_bundle(cls) for g, cls in GROUPS.items() if g != "households"}
    return t.Snapshot(meta=t.Meta.model_validate(meta or meta_dict()), **(groups | overrides))


def make_households(**overrides: Any) -> t.HouseholdArrays:
    valid = {"hh_income_fifth": np.array([1, 5]), "hh_budget_shares": np.full((2, 2), 0.5)}
    bundle: t.HouseholdArrays = make_bundle(t.HouseholdArrays, **(valid | overrides))
    return bundle


# --- shapes, finiteness and immutability ---


def test_check_shape_names_the_array_and_both_shapes() -> None:
    t.check_shape("wage", np.zeros((2, 3)), (2, 3))
    with pytest.raises(t.ContractError, match=r"wage.*\(3, 2\).*\(2, 3\)"):
        t.check_shape("wage", np.zeros((3, 2)), (2, 3))


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_check_finite(bad: float) -> None:
    t.check_finite("wage", np.zeros(2))
    with pytest.raises(t.ContractError, match="wage"):
        t.check_finite("wage", np.array([1.0, bad]))


def test_check_shares() -> None:
    t.check_shares("rho", np.array([[0.1, 0.2, 0.7], [1.0, 0.0, 0.0]]))
    with pytest.raises(t.ContractError, match="rho"):
        t.check_shares("rho", np.array([[0.1, 0.2, 0.6]]))
    with pytest.raises(t.ContractError, match="rho"):
        t.check_shares("rho", np.array([[1.5, -0.5]]))


def test_bundles_cannot_be_modified_even_through_the_original_array() -> None:
    import_share = np.zeros(2)
    economy = make_bundle(t.EconomyArrays, import_share=import_share)
    with pytest.raises(ValueError, match="read-only"):
        economy.import_share[0] = 1.0
    with pytest.raises(dataclasses.FrozenInstanceError):
        economy.import_share = np.ones(2)
    import_share[0] = 1.0
    assert economy.import_share[0] == 0.0


def test_bundle_rejects_wrong_dtype_and_wrong_number_of_dimensions() -> None:
    with pytest.raises(t.ContractError, match="payout"):
        make_bundle(t.EconomyArrays, payout=np.zeros(2, dtype=np.float32))
    with pytest.raises(t.ContractError, match="payout"):
        make_bundle(t.EconomyArrays, payout=np.zeros((2, 1)))
    with pytest.raises(t.ContractError, match="p_status"):
        make_bundle(t.HouseholdArrays, p_status=np.zeros(3))


def test_bundle_rejects_a_dense_array_where_a_sparse_one_belongs() -> None:
    with pytest.raises(t.ContractError, match="transitions"):
        make_bundle(t.TransitionArrays, transitions=np.zeros((2, 2)))


def test_state_types_have_the_agreed_fields() -> None:
    households = make_bundle(t.HouseholdState)
    assert households.situations.shape == (2, len(Situation))
    assert set(t.array_specs(t.PersonState)) == {
        "status",
        "industry",
        "occupation",
        "state",
        "wage",
        "hours",
        "quarters_out",
        "ui_weeks_left",
        "reservation",
        "retraining_left",
        "retrained",
        "laid_off",
        "pay_before",
        "pension",
        "longer_hours",
        "low_offer",
        "can_retrain",
    }


def test_wages_are_per_quarter_everywhere() -> None:
    specs = [
        t.array_specs(t.LabourArrays)["wage"],
        t.array_specs(t.LabourArrays)["wage_state"],
        t.array_specs(t.HouseholdArrays)["p_wage"],
        t.array_specs(t.PersonState)["wage"],
    ]
    assert {s.unit for s in specs} == {Unit.DOLLARS_PER_QUARTER}


# --- sparse matrices ---


@pytest.mark.parametrize(
    ("rows", "cols", "values"),
    [
        ([0, 2], [0, 0], [1.0, 1.0]),  # row out of range
        ([0, 0], [0, 3], [1.0, 1.0]),  # column out of range
        ([0, -1], [0, 0], [1.0, 1.0]),  # negative index would wrap round
        ([0], [0, 1], [1.0, 1.0]),  # lengths differ
        ([0, 0], [1, 1], [1.0, 1.0]),  # same cell twice
    ],
)
def test_sparse_rejects_bad_entries(rows: list[int], cols: list[int], values: list[float]) -> None:
    with pytest.raises(t.ContractError):
        t.SparseMatrix(np.array(rows), np.array(cols), np.array(values), (2, 3))


# --- metadata ---


def test_meta_gives_sizes_in_file_order() -> None:
    meta = t.Meta.model_validate(meta_dict())
    assert dict(meta.sizes) == SIZES
    assert [i.code for i in meta.industries] == ["111CA", "HS"]
    assert [s.code for s in meta.states] == ["39", "06"]  # never re-sorted


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"industries": [{"code": "HS", "label": "a"}, {"code": "HS", "label": "b"}]}, "HS"),
        ({"industries": []}, "industries"),
        ({"ai_supplier_mask": [True]}, "ai_supplier_mask"),
        ({"placeholder": False}, "placeholder"),
        ({"versions": {"data": "2024", "trials": "1.0", "behaviour": "1.0"}}, "data"),
        ({"surprise": 1}, "surprise"),
        ({"sources": []}, "toy"),
    ],
)
def test_meta_rejects(change: dict[str, Any], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        t.Meta.model_validate(meta_dict() | change)


def test_meta_rejects_source_types_outside_the_evidence_rule() -> None:
    raw = meta_dict()
    raw["sources"][0]["source_type"] = "published_report"
    with pytest.raises(ValidationError, match="source_type"):
        t.Meta.model_validate(raw)
    assert "published_report" not in set(SourceType)


# --- snapshot ---


def test_snapshot_accepts_consistent_arrays() -> None:
    assert make_snapshot().meta.placeholder


def test_snapshot_rejects_wrong_size() -> None:
    with pytest.raises(t.ContractError, match=r"economy\.payout"):
        make_snapshot(economy=make_bundle(t.EconomyArrays, payout=np.zeros(3)))


def test_snapshot_rejects_non_finite_values() -> None:
    with pytest.raises(t.ContractError, match=r"economy\.payout"):
        make_snapshot(economy=make_bundle(t.EconomyArrays, payout=np.array([0.0, np.nan])))


def test_snapshot_rejects_wrong_unit_dims_or_missing_description() -> None:
    raw = meta_dict()
    raw["arrays"]["labour.wage"]["unit"] = Unit.DOLLARS.value
    with pytest.raises(t.ContractError, match=r"labour\.wage.*unit"):
        make_snapshot(raw)
    raw = meta_dict()
    raw["arrays"]["labour.wage"]["dims"] = ["O", "I"]
    with pytest.raises(t.ContractError, match=r"labour\.wage.*dims"):
        make_snapshot(raw)
    raw = meta_dict()
    del raw["arrays"]["labour.wage"]
    with pytest.raises(t.ContractError, match=r"labour\.wage"):
        make_snapshot(raw)


@pytest.mark.parametrize(
    "override",
    [
        {"p_household": np.array([0, 1, 2])},  # only households 0 and 1 exist
        {"p_household": np.array([0, 1, -1])},  # every adult lives in a household
        {"p_occupation": np.array([0, 1, 2])},
        {"p_industry": np.array([0, 1, -2])},  # only -1 means "none"
        {"p_status": np.array([0, 1, 6])},
        {"hh_income_fifth": np.array([0, 5])},
        {"hh_state": np.array([0, 2])},
        {"hh_budget_shares": np.array([[0.5, 0.5], [0.5, 0.4]])},
        {"hh_weight": np.array([1.0, -1.0])},
    ],
)
def test_snapshot_rejects_bad_household_codes(override: dict[str, Any]) -> None:
    with pytest.raises(t.ContractError, match=next(iter(override))):
        make_snapshot(households=make_households(**override))


def test_snapshot_allows_people_without_a_job() -> None:
    make_snapshot(households=make_households(p_occupation=np.array([0, 1, -1])))


# --- parameter registry ---


def entry(**changes: Any) -> dict[str, Any]:
    return {
        "id": "toy.elasticity",
        "label": "Toy elasticity",
        "value": 0.5,
        "range": [0.3, 0.7],
        "distribution": "uniform",
        "basis": "reasoning",
        "reference": "docs/reasoning/toy.md",
        "slider": None,
        "used_by": ["engine.toy"],
    } | changes


def test_registry_looks_up_by_id() -> None:
    fixed = entry(id="toy.fixed", range=None, distribution=None)
    registry = t.Registry.model_validate([entry(), fixed])
    assert registry.get("toy.elasticity").range == (0.3, 0.7)
    with pytest.raises(t.UnknownParameterError, match=r"toy\.missing"):
        registry.get("toy.missing")


@pytest.mark.parametrize(
    "changes",
    [
        {"basis": "published_estimate"},
        {"reference": ""},
        {"reference": "somebody's paper"},  # reasoning must point at a reasoning file
        {"value": 0.8},  # outside its own range
        {"range": [0.7, 0.3]},
        {"distribution": None},  # a range needs a distribution
        {"range": None},  # and the other way round
        {"value": float("nan")},
        {"value": "0.5"},
        {"value": True},
        {"id": "NoDots"},
        {"used_by": []},
    ],
)
def test_registry_rejects(changes: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        t.Registry.model_validate([entry(**changes)])


def test_registry_rejects_missing_reference_and_duplicate_ids() -> None:
    incomplete = entry()
    del incomplete["reference"]
    with pytest.raises(ValidationError, match="reference"):
        t.Registry.model_validate([incomplete])
    with pytest.raises(ValidationError, match=r"toy\.elasticity"):
        t.Registry.model_validate([entry(), entry()])


# --- run results ---

VERSIONS = t.Versions(data="2024.1", trials="1.0", behaviour="1.0", engine="0.1.0")


def test_series_difference_and_result() -> None:
    base = t.Series({"jobs.total": np.array([1.0, 2.0]), "jobs.state": np.zeros((2, 3))})
    scen = t.Series({"jobs.total": np.array([1.0, 5.0]), "jobs.state": np.ones((2, 3))})
    result = t.RunResult(
        baseline=base, scenario=scen, diff=scen - base, versions=VERSIONS, seed=1, scenario_hash="x"
    )
    np.testing.assert_array_equal(result.diff["jobs.total"], [0.0, 3.0])
    with pytest.raises(ValueError, match="read-only"):
        result.diff["jobs.total"][0] = 9.0


def test_result_rejects_a_difference_that_does_not_add_up() -> None:
    base = t.Series({"jobs.total": np.array([1.0, 2.0])})
    scen = t.Series({"jobs.total": np.array([1.0, 5.0])})
    with pytest.raises(t.ContractError, match=r"jobs\.total"):
        t.RunResult(
            baseline=base, scenario=scen, diff=base, versions=VERSIONS, seed=1, scenario_hash="x"
        )


def test_result_rejects_a_difference_with_other_ids() -> None:
    base = t.Series({"jobs.total": np.zeros(2)})
    other = t.Series({"jobs.other": np.zeros(2)})
    with pytest.raises(t.ContractError, match="same ids"):
        t.RunResult(
            baseline=base, scenario=base, diff=other, versions=VERSIONS, seed=1, scenario_hash="x"
        )


def test_series_rejects_bad_contents() -> None:
    with pytest.raises(t.ContractError, match="trace id"):
        t.Series({"Jobs": np.zeros(2)})
    with pytest.raises(t.ContractError, match="quarters"):
        t.Series({"jobs.total": np.zeros(2), "jobs.other": np.zeros(3)})
    with pytest.raises(t.ContractError, match=r"jobs\.total"):
        t.Series({"jobs.total": np.zeros((2, 2, 2))})
    with pytest.raises(t.ContractError, match="same ids"):
        t.Series({"jobs.total": np.zeros(2)}) - t.Series({"jobs.other": np.zeros(2)})


@pytest.mark.parametrize("engine", ["1.0", "v1.0.0", "1.0.0 "])
def test_versions_reject_malformed(engine: str) -> None:
    with pytest.raises(ValidationError, match="engine"):
        t.Versions(data="2024.1", trials="1.0", behaviour="1.0", engine=engine)
