"""The files behind the website and the command line."""

import io
import json
from dataclasses import replace

import numpy as np
import pytest
from ripple_engine import results as r
from ripple_engine.browser import Session, read_token, token
from ripple_engine.decompose import every_order
from ripple_engine.nodes import engine_graph
from ripple_engine.params import build_params
from ripple_engine.run import run
from ripple_engine.scenario import ScenarioError
from ripple_engine.sensitivity import rank_drivers
from ripple_engine.store import snapshot_files
from ripple_engine.trace import RunValues
from ripple_engine.uncertainty import HEADLINES, join, likely_range

from tests.fixtures.toy.snapshot import TOY_REGISTRY, toy_scenario, toy_snapshot

SNAPSHOT = toy_snapshot(copies=3)
SCENARIO = toy_scenario(
    horizon_quarters=5,
    policy={"ai_usage_tax": 0.1, "revenue_use": {"equal_payment_per_adult": 1.0,
                                                 "deficit_reduction": 0.0}},
    uncertainty={"runs": 24, "seed": 5},
)  # fmt: skip
TEXT = SCENARIO.model_dump_json()
CENTRAL = r.central(SNAPSHOT, TOY_REGISTRY, SCENARIO)


def test_tiles_are_numbers_that_can_be_traced() -> None:
    graph = engine_graph(TOY_REGISTRY)
    values = RunValues(CENTRAL, SNAPSHOT.meta, graph)
    for tile, shown in zip(r.TILES, r.tile_values(CENTRAL), strict=True):
        quarter = tile.quarter(CENTRAL)
        assert values.value(tile.node_id, tile.view, quarter) == shown
    assert "middle fifth" in values.label("income.real.fifth.3")


def test_the_unemployment_tile_is_the_worst_quarter() -> None:
    tile = r.TILES[2]
    assert tile.name == "unemployment"
    rates = CENTRAL.scenario["unemployment.rate"]
    assert r.tile_values(CENTRAL)[2] == rates.max()
    assert tile.quarter(CENTRAL) == rates.argmax()


@pytest.mark.parametrize("orders", [None, list(every_order())[::240]])
def test_causes_add_up_to_each_headline(orders: list[tuple[str, ...]] | None) -> None:
    found = r.causes(SNAPSHOT, TOY_REGISTRY, SCENARIO, CENTRAL, orders)
    for tile in r.TILES:
        change = tile.series(CENTRAL, "diff")[tile.quarter(CENTRAL)]
        assert sum(found[tile.name].values()) == pytest.approx(change, rel=1e-6, abs=1e-9)


def test_files_hold_ranges_and_name_made_up_data() -> None:
    runs = r.part(SNAPSHOT, TOY_REGISTRY, SCENARIO, range(24))
    top = r.drivers(TOY_REGISTRY, runs)
    made = json.loads(r.to_text(r.describe(SNAPSHOT, SCENARIO, CENTRAL, runs, None, top)))
    assert made["placeholder"] is True
    assert made["runs"] == 24
    assert made["scenario"] == SCENARIO.model_dump(mode="json")
    assert json.loads(read_token(made["token"])) == made["scenario"]
    for place, tile in enumerate(made["tiles"]):
        low, high = likely_range(runs.effects["tiles"][:, place])
        assert (tile["low"], tile["high"]) == (low, high)
        assert tile["outside"] == (not low <= tile["central"] <= high)
        quarter = r.TILES[place].quarter(CENTRAL)
        assert tile["unit"] == (
            "fraction"
            if tile["name"] == "unemployment"
            else "count"
            if tile["name"] in ("jobs", "ai_work")
            else "dollars per quarter"
        )
        assert tile["baseline"] == r.TILES[place].series(CENTRAL, "baseline")[quarter]
        ranking = rank_drivers(runs.drivers, runs.draws, runs.effects["tiles"][:, place])
        shown = made["drivers"][tile["name"]]["top"]
        assert [(one["id"], one["effect"]) for one in shown] == [
            (one.driver, one.effect) for one in ranking.top
        ]
    with np.load(io.BytesIO(r.values_file(CENTRAL, runs)), allow_pickle=False) as stored:
        for name in HEADLINES:
            assert stored[f"low/{name}"].shape == CENTRAL.diff[name].shape
            assert (stored[f"low/{name}"] <= stored[f"high/{name}"]).all()
        np.testing.assert_allclose(
            stored["diff/wages.total"], CENTRAL.diff["wages.total"], rtol=1e-6
        )


def test_without_uncertainty_runs_there_is_no_range() -> None:
    made = r.describe(SNAPSHOT, SCENARIO, CENTRAL)
    assert made["runs"] == 0
    assert {tile["low"] for tile in made["tiles"]} == {None}


# --- in the browser ---


@pytest.fixture(scope="module")
def session() -> Session:
    registry = TOY_REGISTRY.model_dump_json()
    return Session(snapshot_files(SNAPSHOT), registry, households=15_000)


def test_shared_out_runs_give_the_same_files_as_one_go(session: Session) -> None:
    text, values = session.central(TEXT)
    assert json.loads(text)["tiles"][0]["low"] is None
    parts = [session.part(TEXT, numbers) for numbers in (range(10), range(10, 24))]
    causes = session.causes(TEXT)
    finished, full_values = session.finish(TEXT, parts, causes)

    data = session.snapshot  # as saved, with budget shares in single precision
    result = r.central(data, TOY_REGISTRY, SCENARIO)
    runs = r.part(data, TOY_REGISTRY, SCENARIO, range(24))
    whole = r.describe(
        data, SCENARIO, result, runs, r.causes(data, TOY_REGISTRY, SCENARIO, result),
        r.drivers(TOY_REGISTRY, runs),
    )  # fmt: skip
    assert json.loads(finished) == json.loads(r.to_text(whole))
    assert full_values == r.values_file(result, runs)
    assert len(full_values) > len(values)


def test_a_new_scenario_replaces_the_last_run(session: Session) -> None:
    less = SCENARIO.model_copy(update={"ai": SCENARIO.ai.model_copy(update={"spread": 0.5})})
    first = json.loads(session.central(TEXT)[0])
    second = json.loads(session.central(less.model_dump_json())[0])
    assert second["tiles"][0]["central"] < first["tiles"][0]["central"]
    assert json.loads(session.central(TEXT)[0]) == first


def test_too_few_runs_name_no_drivers(session: Session) -> None:
    few = session.finish(TEXT, [session.part(TEXT, [0, 1, 2])], session.causes(TEXT))[0]
    assert json.loads(few)["drivers"] is None
    assert json.loads(few)["tiles"][1]["low"] is not None


def test_a_session_can_use_fewer_households() -> None:
    small = Session(snapshot_files(SNAPSHOT), TOY_REGISTRY.model_dump_json(), households=100)
    assert small.snapshot.meta.n_households <= 100


def test_links_hold_the_whole_scenario() -> None:
    assert json.loads(read_token(token(TEXT))) == json.loads(TEXT)
    with pytest.raises(ScenarioError):
        read_token("not-a-scenario")


def test_one_household_can_be_followed(session: Session) -> None:
    path = json.loads(session.follow(TEXT, 3))
    assert len(path["scenario"]) == len(path["baseline"]) == 5


# --- households like one that someone describes ---


def test_parts_of_a_run_can_be_joined() -> None:
    parts = [r.part(SNAPSHOT, TOY_REGISTRY, SCENARIO, [number]) for number in (0, 1)]
    both = r.part(SNAPSHOT, TOY_REGISTRY, SCENARIO, [0, 1])
    np.testing.assert_array_equal(join(parts).effects["tiles"], both.effects["tiles"])


def test_the_central_run_uses_the_scenario_seed() -> None:
    params = build_params(TOY_REGISTRY, SCENARIO)
    again = run(SNAPSHOT, SCENARIO, params, 5)
    np.testing.assert_array_equal(again.diff["wages.total"], CENTRAL.diff["wages.total"])
    other = replace(CENTRAL, seed=6)
    assert other.seed != CENTRAL.seed
