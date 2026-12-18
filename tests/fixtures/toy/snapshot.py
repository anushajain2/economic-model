"""The toy economy as a complete snapshot, and scenarios to run on it."""

from dataclasses import replace
from typing import Any

import numpy as np
from ripple_engine.conventions import (
    ENGINE_VERSION,
    ActivityStatus,
    CategoryGroup,
    SourceType,
)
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
from tests.fixtures.toy import law
from tests.fixtures.toy import make_households as people
from tests.fixtures.toy.policies import toy_policies

VERSIONS = {"data": "2024.1", "trials": "1.0", "behaviour": "1.0"}


def sparse(dense: list[list[float]]) -> SparseMatrix:
    matrix = np.array(dense)
    rows, cols = np.nonzero(matrix)
    return SparseMatrix(rows, cols, matrix[rows, cols], (matrix.shape[0], matrix.shape[1]))


# Set so that households, companies and government can be worked out by hand.
PRODUCTION_TAX_RATE = 0.01  # of output
CORPORATE_SHARE = 0.75  # of profit
CORPORATE_RATE = 0.21
FOREIGN_SHARE = 0.2  # of dividends
CASH_SHARES = np.full(3, law.CASH_SHARE)


def toy_snapshot(size: float = 1.0, copies: int = 1, rules: RulesArrays = law.SIMPLE) -> Snapshot:
    """The toy economy. `size` multiplies how many people and how much output there are, and
    `copies` how many records stand for them."""
    output = people.exact_output() * toy.DOLLARS_PER_UNIT * size
    jobs = toy.WORKERS_PER_UNIT * people.exact_output()[:, None] * size
    quarterly_wage = toy.HOURLY_WAGE * toy.HOURS
    compensation = jobs @ quarterly_wage
    production_taxes = PRODUCTION_TAX_RATE * output
    surplus = toy.VALUE_ADDED * output - compensation - production_taxes
    uses = [toy.CONSUMPTION, toy.INVESTMENT, toy.GOVERNMENT, toy.EXPORTS, np.zeros(3), np.zeros(3)]
    final_demand = np.array(uses).T * toy.DOLLARS_PER_UNIT * size
    households = people.make_households(copies)
    # Dividends are whatever lets households spend exactly what is produced for them.
    weights = households.hh_weight
    pensions = weights @ (households.hh_public_income + households.hh_private_income) * size
    taxed = law.CASH_SHARE * law.PAYROLL_RATE
    to_households = final_demand[:, 0].sum() - compensation.sum() * (1 - taxed) - pensions
    after_tax = surplus.sum() * (1 - CORPORATE_SHARE * CORPORATE_RATE)

    groups: dict[str, Any] = {
        "economy": EconomyArrays(
            A=toy.A,
            A_dom=toy.A,
            va=np.array([compensation, surplus, production_taxes, np.zeros(3)]).T,
            final_demand=final_demand,
            import_share=toy.NO_IMPORTS,
            payout=np.full(3, to_households / (1 - FOREIGN_SHARE) / after_tax),
            corporate_share=np.full(3, CORPORATE_SHARE),
            state_corporate_tax=np.zeros(3),
        ),
        "labour": LabourArrays(
            emp=jobs,
            wage=np.tile(quarterly_wage, (3, 1)),
            emp_state=np.outer(people.STATE_SHARES, jobs.sum(axis=1)),
            wage_state=np.tile(quarterly_wage, (2, 1)),
            quit_rate=np.full(3, 0.05),
            leave_rate=np.full(3, 0.05),
            job_loss_share=np.zeros(3),
            ui_take_up=np.ones(3),
            vacancy_rate=np.array([0.03, 0.04, 0.05]),
            cash_share=CASH_SHARES,
            occupation_group=np.array([0, 1]),
            hours=np.full(2, toy.HOURS),
        ),
        "exposure": ExposureArrays(
            task_weight=sparse([[0.6, 0.0], [0.4, 0.0], [0.0, 1.0]]),
            task_activity=np.array([0, 1, 1]),
            activity_saving=np.array([[0.4, 0.5, 0.6], [0.0, 0.0, 0.0]]),
            activity_status=np.array([ActivityStatus.TESTED, ActivityStatus.PHYSICAL]),
            limit_discount=sparse([[0.0, 0.0]] * 3),
            limit_discount_low=sparse([[0.0, 0.0]] * 3),
            limit_discount_high=sparse([[0.0, 0.0]] * 3),
            H=np.array([[0.24, 0.30, 0.36], [0.0, 0.0, 0.0]]),
            ai_cost_share=toy.AI_COST_SHARE,
            kappa=np.ones(3),
            kappa_low=np.full(3, 0.8),
            kappa_high=np.ones(3),
            adoption_today=toy.ADOPTION_TODAY,
        ),
        "households": replace(households, hh_weight=households.hh_weight * size),
        "rules": rules,
        "transitions": TransitionArrays(
            transitions=sparse([[0.8, 0.2], [0.1, 0.9]]),
            retrain_neighbours=sparse([[0.0, 1.0], [1.0, 0.0]]),
            rehire_pay_drop=np.array([0.0, 0.02, 0.05, 0.08, 0.1, 0.12, 0.14, 0.15, 0.16]),
        ),
        "bridge": BridgeArrays(
            pce_to_industry=people.PCE_TO_INDUSTRY,
            category_group=np.array([CategoryGroup[name.upper()] for name in people.CATEGORIES]),
        ),
        "policies": toy_policies(),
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
            "occupation_groups": codes("office", "manual"),
            "activities": codes("paperwork", "handling"),
            "tasks": codes("file", "answer", "build"),
            "states": codes("39", "06"),
            "spending_categories": codes(*people.CATEGORIES),
            "ai_supplier_mask": toy.AI_SUPPLIER.tolist(),
            "n_households": groups["households"].hh_weight.size,
            "n_persons": groups["households"].p_household.size,
            "n_household_types": groups["policies"].type_keys.shape[0],
            "n_tax_rates": groups["rules"].federal_rate.shape[1],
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


def _reasoned(name: str, value: float, low: float, high: float) -> dict[str, Any]:
    return {
        "id": name,
        "label": f"Toy value for {name}",
        "value": value,
        "range": [low, high],
        "distribution": "uniform",
        "basis": "reasoning",
        "reference": "docs/reasoning/toy.md",
        "used_by": ["engine.toy"],
        "placeholder": name in ("prices.adjustment_speed", "imports.price_response"),
    }


TOY_REGISTRY = Registry.model_validate(
    [
        _reasoned("prices.adjustment_speed", 0.5, 0.25, 1.0),
        _reasoned("prices.fall_noticed", 0.005, 0.002, 0.01),
        _reasoned("imports.price_response", 1.0, 0.5, 2.0),
        _reasoned("adoption.steepness", 8.0, 4.0, 12.0),
        _reasoned("dividends.foreign_share", FOREIGN_SHARE, 0.1, 0.3),
        _reasoned("work.gig_pay_ratio", 0.55, 0.4, 0.7),
        _reasoned("work.similar_pay", 0.95, 0.9, 1.0),
        _reasoned("matching.elasticity", 0.5, 0.3, 0.7),
        _reasoned("wages.response", 0.01, 0.0, 0.02),
        _reasoned("jobs.subsidy_response", 0.3, 0.0, 1.0),
        _reasoned("retraining.scarcity", 0.8, 0.5, 0.95),
        _reasoned("retraining.quarters", 2.0, 1.0, 4.0),
        *(
            _reasoned(name, 0.5, 0.5, 0.5) | {"range": None, "distribution": None}
            for name in ("uncertainty.saving_link", "uncertainty.behaviour_link")
        ),
        {
            "id": "tax.corporate_rate",
            "label": "Toy corporate tax rate",
            "value": CORPORATE_RATE,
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
