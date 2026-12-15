"""Draws stay within their ranges, belong together where they should, and repeat exactly."""

from dataclasses import replace

import numpy as np
import pytest
from ripple_engine import uncertainty as un
from ripple_engine.conventions import CompanyChoice, Level, normal_share
from ripple_engine.params import Params
from ripple_engine.run import run
from ripple_engine.scenario import Scenario
from ripple_engine.types import ContractError, Registry, RunResult, Snapshot, SparseMatrix

from tests.fixtures.toy.policies import toy_policies
from tests.fixtures.toy.snapshot import TOY_REGISTRY, toy_params, toy_scenario, toy_snapshot

SHARES = np.linspace(0, 1, 100_001)
SMALL = toy_scenario(horizon_quarters=4)


def rng(seed: int = 1) -> np.random.Generator:
    return np.random.default_rng(seed)


def test_every_tenth_of_every_range_is_drawn_once() -> None:
    draws = un.latin_hypercube(10, 4, rng())
    for column in draws.T:
        assert sorted((column * 10).astype(int).tolist()) == list(range(10))
    assert not np.array_equal(draws[:, 0].argsort(), draws[:, 1].argsort())


def test_distributions_against_their_known_averages() -> None:
    uniform = un.Dist("a", "uniform", 2.0, 2.5, 6.0).at(SHARES)
    assert uniform.mean() == pytest.approx(4)
    triangle = un.Dist("a", "triangular", 0.0, 1.0, 5.0).at(SHARES)
    assert triangle.mean() == pytest.approx((0 + 1 + 5) / 3, abs=1e-4)
    assert triangle.var() == pytest.approx((25 + 1 - 5) / 18, rel=1e-3)
    beta = un.Dist("a", "beta", 0.0, 1.0, 5.0).at(SHARES)
    assert beta.mean() == pytest.approx((0 + 4 * 1 + 5) / 6, abs=1e-3)
    for values, low, high in ((uniform, 2, 6), (triangle, 0, 5), (beta, 0, 5)):
        assert values.min() == pytest.approx(low)
        assert values.max() == pytest.approx(high)
        assert (np.diff(values) >= 0).all()


def test_triangles_with_an_end_at_the_centre_or_no_width() -> None:
    low, central, high = np.array([1.0, 0, 3]), np.array([1.0, 2, 3]), np.array([2.0, 2, 3])
    np.testing.assert_allclose(un.triangular(np.zeros(3), low, central, high), low)
    np.testing.assert_allclose(un.triangular(np.ones(3), low, central, high), high)
    np.testing.assert_allclose(
        un.triangular(np.full(3, 0.25), low, central, high), [2 - np.sqrt(0.75), 1, 3]
    )


def test_normal_share() -> None:
    np.testing.assert_allclose(
        normal_share(np.array([[0.0, 1.0], [-1.0, 8.0]])),
        [[0.5, 0.8413447], [0.1586553, 1]], atol=1e-7,
    )  # fmt: skip


def test_similar_activities_come_out_high_or_low_together() -> None:
    saving = np.tile([0.0, 0.2, 0.6], (4, 1))
    group = np.array([0, 0, 1, 1])
    draws = un.exposure_draws(4_000, saving, group, 0.6, rng())
    assert draws.shape == (4_000, 4)
    assert draws.min() >= 0
    assert draws.max() <= 0.6
    assert draws.mean() == pytest.approx(0.8 / 3, abs=0.01)
    link = np.corrcoef(draws.T)
    assert link[0, 1] == pytest.approx(0.58, abs=0.05)
    assert abs(link[0, 2]) < 0.05
    alone = np.corrcoef(un.exposure_draws(4_000, saving, group, 0.0, rng()).T)
    assert abs(alone[0, 1]) < 0.05
    same = un.exposure_draws(5, saving, group, 1.0, rng())
    np.testing.assert_allclose(same[:, 0], same[:, 1])


def test_only_uncertain_parameters_that_the_engine_reads_are_drawn() -> None:
    def entry(name: str, **changes: object) -> dict[str, object]:
        return {
            "id": name, "label": name, "value": 0.5, "range": [0.0, 1.0],
            "distribution": "uniform", "basis": "data", "reference": "a",
            "used_by": ["engine.toy"],
        } | changes  # fmt: skip

    registry = Registry.model_validate(
        [
            entry("a.drawn"),
            entry("b.fixed", range=None, distribution=None),
            entry("c.chosen", slider="ai.spread"),
            entry("d.elsewhere", used_by=["trials.run"]),
        ]
    )
    assert un.uncertain_parameters(registry) == (un.Dist("a.drawn", "uniform", 0, 0.5, 1),)


def test_behaviour_stays_between_the_reasoned_answers() -> None:
    raw = toy_policies()
    found = un.draw_behaviour(raw, 0.9, 0.5, 0.5, rng())
    for name in ("cut_share", "stop_search", "move"):
        old, new = getattr(raw, name), getattr(found, name)
        low, high = old[..., Level.LOW], old[..., Level.HIGH]
        assert (new[..., 1] >= low - 1e-12).all()
        assert (new[..., 1] <= high + 1e-12).all()
        np.testing.assert_array_equal(new[..., Level.HIGH], high)

    def along(name: str) -> np.ndarray:
        old, new = getattr(raw, name), getattr(found, name)
        wide = (old[..., 2] - old[..., 0]).reshape(len(old), -1)
        moved = (new[..., 1] - old[..., 0]).reshape(len(old), -1)
        place = wide.argmax(axis=1)
        rows = np.arange(len(old))
        return moved[rows, place] / wide[rows, place]

    # One type's choices all come out equally far along.
    np.testing.assert_allclose(along("cut_share"), along("move"))
    assert np.unique(along("move").round(6)).size == 4
    together = un.draw_behaviour(raw, 0.9, 0.5, 1.0, rng())
    np.testing.assert_allclose(
        together.move[..., 1], raw.move[..., 0] + 0.9 * (raw.move[..., 2] - raw.move[..., 0])
    )


def test_drawn_company_shares_still_add_up() -> None:
    raw = toy_policies()
    company = raw.company.copy()
    company[:, : CompanyChoice.PRICES] = [[[0.1, 0.3, 0.9]], [[0, 0.3, 0.8]], [[0.2, 0.4, 1]]][0]
    company[:, CompanyChoice.PRICES] = [0.2, 0.5, 1.0]
    company[:, CompanyChoice.RAISES] = [0.1, 0.1, 0.5]
    for seed in range(5):
        found = un.draw_behaviour(replace(raw, company=company), 0.5, 0.98, 0.5, rng(seed))
        central = found.company[:, :, 1]
        np.testing.assert_allclose(central[:, :3].sum(axis=1), 1)
        assert (central[:, 3:6].sum(axis=1) <= 1 + 1e-12).all()


def test_savings_shares_that_fit_are_left_alone() -> None:
    raw = toy_policies()
    company = raw.company.copy()
    company[:, CompanyChoice.PRICES : CompanyChoice.TAX_RESPONSE] = [0.1, 0.2, 0.3]
    found = un.draw_behaviour(replace(raw, company=company), 0.5, 0.5, 1.0, rng())
    np.testing.assert_allclose(found.company[:, 3:6, 1], 0.2)


def test_each_shared_driver_moves_its_own_inputs() -> None:
    """One driver at a time goes to the top of its range while the others stay at the bottom."""
    snapshot = limited()
    plan = un.plan_runs(TOY_REGISTRY, 1, seed=1)
    first = plan.drivers.index(un.LIMITS)

    def drawn(*high: str) -> tuple[float, float, float, float]:
        shares = plan.shares.copy()
        shares[0, first:] = 0.0
        for name in high:
            shares[0, plan.drivers.index(name)] = 1.0
        found, _, _ = un.draw_inputs(snapshot, TOY_REGISTRY, SMALL, replace(plan, shares=shares), 0)
        move, freed = found.policies.move, found.policies.company
        return (
            float(found.exposure.limit_discount.values[0]),
            float(found.exposure.kappa[0]),
            float(move[..., Level.CENTRAL].sum()),
            float(freed[:, CompanyChoice.PRICES, Level.CENTRAL].sum()),
        )

    lowest = drawn()
    for place, name in enumerate((un.LIMITS, un.READINESS, un.HOUSEHOLDS, un.COMPANIES)):
        moved = [new > old for new, old in zip(drawn(name), lowest, strict=True)]
        assert moved == [number == place for number in range(4)], name


def test_each_run_uses_its_own_random_numbers(monkeypatch: pytest.MonkeyPatch) -> None:
    used = []

    def note(snapshot: Snapshot, scenario: Scenario, params: Params, seed: int) -> RunResult:
        used.append(seed)
        return run(snapshot, scenario, params, seed)

    monkeypatch.setattr(un, "run", note)
    plan = un.plan_runs(TOY_REGISTRY, 3, seed=8)
    un.ensemble(toy_snapshot(), TOY_REGISTRY, SMALL, plan, keep=("employment.total",))
    assert tuple(used) == plan.seeds


def limited() -> Snapshot:
    """The toy economy with limits that may be a little, usually or very strict."""
    snapshot = toy_snapshot()
    weights = snapshot.exposure.task_weight

    def at(value: float) -> SparseMatrix:
        return SparseMatrix(
            weights.rows, weights.cols, np.full(weights.values.size, value), weights.shape
        )

    exposure = replace(
        snapshot.exposure, limit_discount_low=at(0.1), limit_discount=at(0.2),
        limit_discount_high=at(0.5), kappa_low=np.full(3, 0.5), kappa=np.full(3, 0.9),
    )  # fmt: skip
    return replace(snapshot, exposure=exposure)


def test_limits_and_readiness_are_drawn_once_for_everyone() -> None:
    snapshot = limited()
    low, _ = un.draw_exposure(snapshot, 0.0, 0.0, 0.5, rng())
    high, _ = un.draw_exposure(snapshot, 1.0, 1.0, 0.5, rng())
    np.testing.assert_allclose(low.limit_discount.values, 0.1)
    np.testing.assert_allclose(high.limit_discount.values, 0.5)
    np.testing.assert_allclose(low.kappa, 0.5)
    np.testing.assert_allclose(high.kappa, 1.0)


def test_ranges_must_fit_their_central_values() -> None:
    snapshot = limited()
    exposure, sizes = snapshot.exposure, snapshot.meta.sizes
    exposure.check("exposure", sizes)
    least = exposure.limit_discount_low
    moved = SparseMatrix(least.rows[:-1], least.cols[:-1], least.values[:-1], least.shape)
    for message, broken in (
        ("kappa is outside", replace(exposure, kappa_low=np.ones(3))),
        ("limit_discount is outside", replace(exposure, limit_discount_high=least)),
        (
            "activity_saving is outside",
            replace(exposure, activity_saving=exposure.activity_saving[:, ::-1].copy()),
        ),
        ("different cells", replace(exposure, limit_discount_low=moved)),
    ):
        with pytest.raises(ContractError, match=message):
            broken.check("exposure", sizes)


def test_the_saving_driver_is_the_share_of_all_hours() -> None:
    snapshot = toy_snapshot()
    drawn, saved = un.draw_exposure(snapshot, 0.5, 0.5, 0.5, rng())
    hours = snapshot.labour.emp.sum(axis=0) * snapshot.labour.hours
    # Only clerks' paperwork, 60% of their time, can be saved.
    expected = hours[0] * 0.6 * drawn.activity_saving[0, 1] / hours.sum()
    assert saved == pytest.approx(expected)
    assert 0.4 < drawn.activity_saving[0, 1] < 0.6


def test_runs_can_be_shared_out_and_repeat_exactly() -> None:
    snapshot = toy_snapshot()
    plan = un.plan_runs(TOY_REGISTRY, 4, seed=3)
    assert len(set(plan.seeds)) == 4
    keep = ("employment.total", "income.real.fifth")
    whole = un.ensemble(snapshot, TOY_REGISTRY, SMALL, plan, keep=keep)
    parts = [
        un.ensemble(snapshot, TOY_REGISTRY, SMALL, plan, part, keep) for part in ([0, 1], [2, 3])
    ]
    joined = un.join(parts)
    np.testing.assert_array_equal(joined.draws, whole.draws)
    for name in keep:
        np.testing.assert_array_equal(joined.effects[name], whole.effects[name])
        np.testing.assert_array_equal(joined.changes[name], whole.changes[name])
    assert whole.effects["employment.total"].shape == (4, 4)
    assert whole.effects["income.real.fifth"].shape == (4, 4, 5)
    assert whole.draws.shape == (4, len(whole.drivers))
    assert np.unique(whole.effects["employment.total"][:, -1]).size > 1
    assert whole.drivers[-1] == un.SAVING
    assert set(un.DRIVER_LABELS) <= set(whole.drivers)
    low, high = un.likely_range(whole.draws[:, whole.drivers.index("adoption.steepness")])
    assert 4 <= low < high <= 12


def test_parameters_reach_the_engine() -> None:
    plan = un.plan_runs(TOY_REGISTRY, 3, seed=3)
    _, params, drivers = un.draw_inputs(toy_snapshot(), TOY_REGISTRY, SMALL, plan, 1)
    for name, value in zip(plan.drivers, drivers, strict=True):
        if name in params.values:
            assert params[name] == value
    assert params["tax.corporate_rate"] == toy_params()["tax.corporate_rate"]


def test_no_change_gives_no_range() -> None:
    quiet = toy_scenario(horizon_quarters=3, ai=toy_scenario().ai.model_dump() | {"spread": 0.0})
    plan = un.plan_runs(TOY_REGISTRY, 3, seed=1)
    found = un.ensemble(toy_snapshot(), TOY_REGISTRY, quiet, plan)
    assert all((values == 0).all() for values in found.effects.values())


def test_every_headline_is_a_number_the_engine_records() -> None:
    result = run(toy_snapshot(), SMALL, toy_params(SMALL), 1)
    assert set(un.HEADLINES) <= set(result.diff)
    change = un.share_of_baseline(result, ("employment.total", "taxes.total", "payments.total"))
    np.testing.assert_allclose(
        change["employment.total"],
        result.scenario["employment.total"] / result.baseline["employment.total"] - 1,
        atol=1e-12,
    )
    assert np.isnan(change["payments.total"]).all()  # nothing is paid in the baseline


def test_the_likely_range_and_its_flag() -> None:
    values = np.arange(1.0, 101.0)
    np.testing.assert_allclose(un.likely_range(values), [10.9, 90.1])
    assert un.outside(np.array([10.0, 50.0, 91.0]), np.tile(values[:, None], 3)).tolist() == [
        True, False, True,
    ]  # fmt: skip


def test_noise_is_measured_against_the_range() -> None:
    values = np.arange(1.0, 101.0)  # a range 79.2 wide
    seeds = np.array([50.0, 51.0, 52.0, 53.0, 54.0])  # standard deviation sqrt(2.5)
    assert un.noise(seeds, values) == pytest.approx(np.sqrt(2.5) / 79.2)
    assert un.quiet_enough(seeds, values)
    assert not un.quiet_enough(seeds * 3, values)
    assert un.noise(np.zeros(5), np.zeros(9)) == 0
    assert un.noise(seeds, np.zeros(9)) == np.inf
