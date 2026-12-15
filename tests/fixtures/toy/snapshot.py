"""The toy economy as a complete snapshot, and scenarios to run on it."""

from dataclasses import replace
from typing import Any

import numpy as np
from ripple_engine.conventions import ENGINE_VERSION, ActivityStatus, SourceType
from ripple_engine.params import Params, build_params
from ripple_engine.scenario import Scenario
from ripple_engine.types import (
    BridgeArrays,
    EconomyArrays,
    ExposureArrays,
    LabourArrays,
    Meta,
    Registry,
    RulesArrays,
    Snapshot,
    SparseMatrix,
    TransitionArrays,
    array_specs,
)

from tests.fixtures.toy import economy as toy
from tests.fixtures.toy import make_households as people

VERSIONS = {"data": "2024.1", "trials": "1.0", "behaviour": "1.0"}


def sparse(dense: list[list[float]]) -> SparseMatrix:
    matrix = np.array(dense)
    rows, cols = np.nonzero(matrix)
    return SparseMatrix(rows, cols, matrix[rows, cols], (matrix.shape[0], matrix.shape[1]))


def toy_snapshot(size: float = 1.0) -> Snapshot:
    """The toy economy. `size` multiplies how many people and how much output there are."""
    output = people.exact_output() * toy.DOLLARS_PER_UNIT * size
    jobs = toy.WORKERS_PER_UNIT * people.exact_output()[:, None] * size
    quarterly_wage = toy.HOURLY_WAGE * toy.HOURS
    compensation = jobs @ quarterly_wage
    surplus = toy.VALUE_ADDED * output - compensation
    uses = [toy.CONSUMPTION, toy.INVESTMENT, toy.GOVERNMENT, toy.EXPORTS, np.zeros(3), np.zeros(3)]
    final_demand = np.array(uses).T * toy.DOLLARS_PER_UNIT * size
    households = people.make_households()
    # Dividends are whatever lets households spend 42 and pay 5 of tax ($ million) on their pay.
    dividends = final_demand[:, 0].sum() + people.TAXES * size - compensation.sum()

    groups: dict[str, Any] = {
        "economy": EconomyArrays(
            A=toy.A,
            A_dom=toy.A,
            va=np.array([compensation, surplus, np.zeros(3), np.zeros(3)]).T,
            final_demand=final_demand,
            import_share=toy.NO_IMPORTS,
            payout=np.full(3, dividends / surplus.sum()),
        ),
        "labour": LabourArrays(
            emp=jobs,
            wage=np.tile(quarterly_wage, (3, 1)),
            emp_state=np.outer(people.STATE_SHARES, jobs.sum(axis=1)),
            wage_state=np.tile(quarterly_wage, (2, 1)),
            quit_rate=np.full(3, 0.05),
            hours=np.full(2, toy.HOURS),
        ),
        "exposure": ExposureArrays(
            task_weight=sparse([[0.6, 0.0], [0.4, 0.0], [0.0, 1.0]]),
            task_activity=np.array([0, 1, 1]),
            activity_saving=np.array([[0.4, 0.5, 0.6], [0.0, 0.0, 0.0]]),
            activity_status=np.array([ActivityStatus.TESTED, ActivityStatus.PHYSICAL]),
            limit_discount=sparse([[0.0, 0.0]] * 3),
            H=np.array([[0.24, 0.30, 0.36], [0.0, 0.0, 0.0]]),
            ai_cost_share=toy.AI_COST_SHARE,
            kappa=np.ones(3),
            adoption_today=toy.ADOPTION_TODAY,
        ),
        "households": replace(households, hh_weight=households.hh_weight * size),
        "rules": RulesArrays(price_parities=np.ones((2, 3))),
        "transitions": TransitionArrays(
            transitions=sparse([[0.8, 0.2], [0.1, 0.9]]),
            retrain_neighbours=sparse([[0.0, 1.0], [1.0, 0.0]]),
        ),
        "bridge": BridgeArrays(pce_to_industry=people.PCE_TO_INDUSTRY),
    }
    return Snapshot(meta=_meta(groups), **groups)


def _meta(groups: dict[str, Any]) -> Meta:
    def codes(*names: str) -> list[dict[str, str]]:
        return [{"code": name, "label": name} for name in names]

    return Meta.model_validate(
        {
            "versions": VERSIONS,
            "base_year": 2024,
            "placeholder": True,
            "industries": codes(*toy.INDUSTRIES),
            "occupations": codes(*toy.OCCUPATIONS),
            "activities": codes("paperwork", "handling"),
            "tasks": codes("file", "answer", "build"),
            "states": codes("39", "06"),
            "spending_categories": codes(*people.CATEGORIES),
            "ai_supplier_mask": toy.AI_SUPPLIER.tolist(),
            "n_households": people.N_HOUSEHOLDS,
            "n_persons": groups["households"].p_household.size,
            "sources": [
                {
                    "id": "toy",
                    "title": "Invented toy economy",
                    "source_type": SourceType.RIPPLE_MEASUREMENT,
                    "release": "1",
                    "sha256": {},
                }
            ],
            "files": {},
            "arrays": {
                f"{group}.{name}": {
                    "dims": spec.dims,
                    "unit": spec.unit,
                    "source_ids": ["toy"],
                    "placeholder": True,
                }
                for group, bundle in groups.items()
                for name, spec in array_specs(type(bundle)).items()
            },
        }
    )


def scenario_dict(**changes: Any) -> dict[str, Any]:
    """Full AI adoption over five years and no policy."""
    return {
        "scenario": "toy",
        "label": "Toy scenario",
        "version": VERSIONS | {"engine": ENGINE_VERSION},
        "start": "2027Q1",
        "horizon_quarters": 20,
        "ai": {
            "evidence": "tested_and_reasoned",
            "spread": 1.0,
            "years_to_peak": 5,
            "ai_cost_scale": 1.0,
        },
        "companies": {"behaviour": "reasoned_default"},
        "new_work_per_job_automated": 0.0,
        "policy": {},
        "uncertainty": {"runs": 1, "seed": 42},
    } | changes


def toy_scenario(**changes: Any) -> Scenario:
    return Scenario.model_validate(scenario_dict(**changes))


TOY_REGISTRY = Registry.model_validate(
    [
        {
            "id": "prices.adjustment_speed",
            "label": "Toy price speed",
            "value": 0.5,
            "range": [0.25, 1.0],
            "distribution": "uniform",
            "basis": "reasoning",
            "reference": "docs/reasoning/toy.md",
            "used_by": ["tests"],
            "placeholder": True,
        },
        {
            "id": "imports.price_response",
            "label": "Toy import response",
            "value": 1.0,
            "range": [0.5, 2.0],
            "distribution": "uniform",
            "basis": "reasoning",
            "reference": "docs/reasoning/toy.md",
            "used_by": ["tests"],
            "placeholder": True,
        },
        {
            "id": "adoption.steepness",
            "label": "Toy adoption curve",
            "value": 8.0,
            "range": [4.0, 12.0],
            "distribution": "uniform",
            "basis": "reasoning",
            "reference": "docs/reasoning/toy.md",
            "used_by": ["tests"],
        },
        {
            "id": "tax.corporate_rate",
            "label": "Toy corporate tax rate",
            "value": 0.21,
            "range": None,
            "distribution": None,
            "basis": "law",
            "reference": "Toy law",
            "used_by": ["tests"],
        },
    ]
)


def toy_params(scenario: Scenario | None = None) -> Params:
    return build_params(TOY_REGISTRY, scenario or toy_scenario())
