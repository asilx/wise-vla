import json
from types import SimpleNamespace

import numpy as np
import pytest

from wise_vla.data.dataset import EpisodeDataset, PolicyCollator
from wise_vla.graph_reach import Layout
from wise_vla.pick_place import (
    CONTACT_RADIUS,
    MAX_STEPS,
    REASSIGN_STEP,
    Scene,
    State,
    benchmark,
    generate,
)


def test_gripper_requires_contact_and_a_new_close_command():
    scene = Scene.sample(9, "train", 0)
    s, event = scene.step(scene.initial(), [0.0, 0.0, 1.0], 0)
    assert s.closed and not s.holding and event is None
    for _ in range(6):
        s, event = scene.step(s, [*(s.part - s.hand), 1.0], 0)
    np.testing.assert_allclose(s.hand, s.part)
    assert not s.holding and event is None
    s, _ = scene.step(s, [0, 0, -1], 0)
    s, event = scene.step(s, [0, 0, 1], 0)
    assert event == "grasp" and s.holding
    s, event = scene.step(s, [0.04, 0, 1], 0)
    np.testing.assert_array_equal(s.part, s.hand)
    assert event is None
    s, event = scene.step(s, [0.0, 0.0, -1], 0)
    assert event == "early_release" and not s.holding
    for bad in ([np.nan, 0, 1], [0.0, 0.0], [0.0, 0.0, np.inf]):
        with pytest.raises(ValueError, match="finite"):
            scene.step(s, bad, 0)


@pytest.mark.parametrize("held", [False, True])
def test_only_releasing_a_held_part_scores_a_tray(held):
    scene = Scene.sample(1, "val", 0)
    hand = scene.table.bins[0]
    s = State(hand, hand if held else scene.part_start, closed=True, holding=held)
    for goal in (0, 1):
        _, event = scene.step(s, [0, 0, -1], goal)
        expected = ("success", "wrong_tray")[goal] if held else None
        assert event == expected


class GraphOracle:
    """Act from the online interface, with a fixed tray choice for an ambiguous work order."""

    model = SimpleNamespace(config=SimpleNamespace(action=SimpleNamespace(dim=3, state_dim=3)))

    def reset(self):
        pass

    def act(self, *, state, graph, **kwargs):
        assert "target_id" not in graph
        nodes = {n["id"]: np.array(n["features"][:2]) for n in graph["nodes"]}
        edges = {e["relation"]: e["target"] for e in graph["edges"]}
        held = "holding" in edges
        target = nodes[edges.get("part_of", "kit0") if held else "part"]
        motion = Layout.displacement(target - state[:2])
        # Approach either contact point fully before changing the gripper command.
        arrived = np.linalg.norm(target - state[:2]) < CONTACT_RADIUS / 2
        close = not arrived if held else arrived and not state[2]
        return [*motion, 1 if close else -1]


def test_paired_work_orders_and_one_shot_slip_metrics():
    class Recorder(GraphOracle):
        def reset(self):
            self.trace = []
            traces.append(self.trace)

        def act(self, *, state, seed, **obs):
            graph = obs["graph"]
            held = any(e["relation"] == "holding" for e in graph["edges"])
            part = next(n["features"][:2] for n in graph["nodes"] if n["id"] == "part")
            self.trace.append((tuple(state), seed, held, tuple(part)))
            return super().act(state=state, **obs)

    traces = []
    result = benchmark(Recorder(), pairs=3, seed=13)
    for scenario, conditions in result["metrics"].items():
        assert conditions["full"]["successes"] == conditions["full"]["grasps"] == 6
        assert conditions["full"]["both_goals_solved"] == 3
        assert conditions["no_assignment"]["successes"] == 3
        assert conditions["no_assignment"]["both_goals_solved"] == 0
        assert conditions["no_assignment"]["wrong_trays"] == 3
        if scenario == "slip":
            assert conditions["full"]["regrasps"] == conditions["full"]["slips"] == 6
            assert conditions["full"]["recovery_rate"] == 1
        else:
            assert conditions["full"]["slips"] == 0
            assert conditions["full"]["recovery_rate"] is None
    for start in range(0, len(traces), 4):
        nominal, slip = traces[start], traces[start + 2]
        event = result["runs"][start + 2]["events"]
        assert event["grasp"] < event["slip"] < event["regrasp"]
        tick = event["slip"]
        assert nominal[:tick] == slip[:tick]
        assert nominal[tick][:2] == slip[tick][:2]
        assert nominal[tick][2] and not slip[tick][2]
        assert nominal[tick][3] != slip[tick][3]
    for start in range(0, len(traces), 8):
        for same_tick in zip(*traces[start : start + 8]):
            assert len({row[1] for row in same_tick}) == 1


def test_missed_grasps_do_not_count_as_recovery_opportunities():
    class Stationary(GraphOracle):
        def act(self, **kwargs):
            return [0, 0, -1]

    report = benchmark(Stationary(), pairs=1, seed=7)
    m = report["metrics"]["slip"]["full"]
    assert m["timeouts"] == m["episodes"] == 2
    assert m["grasps"] == m["slips"] == m["recovered_placements"] == 0
    assert m["recovery_rate"] is None
    assert all(r["steps"] == MAX_STEPS for r in report["runs"])


def test_sparse_orders_and_revisions_reach_the_policy_only_on_message_steps():
    traces = []

    class Recorder(GraphOracle):
        def reset(self):
            self.trace = []
            traces.append(self.trace)

        def act(self, *, state, graph, seed, task_memory=None, **obs):
            assert "target_id" not in graph
            edges = [e["target"] for e in graph["edges"] if e["relation"] == "part_of"]
            effective = task_memory.overlay(graph) if task_memory is not None else graph
            self.trace.append((edges, effective, tuple(state), seed))
            return super().act(state=state, graph=effective)

    report = benchmark(Recorder(), pairs=3, seed=9, sparse_orders=True)
    assert report["task"] == "pick_place_memory"
    dense = {}
    for run, trace in zip(report["runs"], traces, strict=True):
        pair, goal, condition, view = (run[k] for k in ("pair", "goal", "condition", "graph"))
        orders = {1: goal}
        if condition == "reassigned":
            orders[REASSIGN_STEP] = 1 - goal
        assert run["order_updates"] == [{"step": t, "goal": g} for t, g in orders.items()]
        assert run["scored_goal"] == (1 - goal if condition == "reassigned" else goal)
        if view == "full":
            dense[pair, goal, condition] = trace
        else:
            for tick, (edges, *_) in enumerate(trace, 1):
                assert edges == ([f"kit{orders[tick]}"] if tick in orders else [])
        if view == "task_memory":
            # The graph sent to the model, proprioception and action noise match at every step.
            assert [t[1:] for t in trace] == [t[1:] for t in dense[pair, goal, condition]]
            assert run["outcome"] == "success"
    m = report["metrics"]
    assert m["nominal"]["message_only"]["wrong_trays"] == 3
    assert m["slip"]["task_memory"]["recovered_placements"] == 6
    assert m["reassigned"]["task_memory"]["both_goals_solved"] == 3
    assert m["reassigned"]["first_order_only"]["wrong_trays"] == 6


def test_native_nominal_and_post_slip_demonstrations(tmp_path, config):
    options = dict(train_pairs=2, val_pairs=1, seed=7)
    nominal = generate(tmp_path / "nominal", **options)
    mixed = generate(tmp_path / "mixed", recoveries=True, **options)
    entries = json.loads(mixed.read_text())["episodes"]
    assert len(entries) == 10
    assert all(e["kind"] == "nominal" for e in entries if e["split"] == "val")
    ds = EpisodeDataset(mixed, horizon=4, split="train")
    index = {e["id"]: idx for idx, e in enumerate(ds.episodes)}
    for entry in entries:
        path = mixed.parent / entry["path"]
        if entry["kind"] == "nominal":
            ref = nominal.parent / entry["path"]
            assert all(f.read_bytes() == (path / f.name).read_bytes() for f in ref.iterdir())
            continue
        scene = Scene.sample(7, "train", entry["layout"])
        goal, state = entry["goal"], scene.initial()
        for _ in range(entry["takeover_step"]):
            state, event = scene.step(state, scene.expert(state, goal), goal, disturb=True)
        assert event == "slip" and state.closed and not state.holding
        assert entry["nominal_episode"] in index
        ep = ds.episodes[index[entry["id"]]]
        states, actions = ds.arrays(index[entry["id"]])
        for i, (s, a) in enumerate(zip(states, actions)):
            obs = scene.observation(state, goal)
            np.testing.assert_allclose(s, obs["state"])
            expected_target = f"kit{goal}" if state.holding else "part"
            saved = ep["observations"][i]["graph"]
            assert saved["target_id"] == expected_target and saved["edges"] == obs["graph"]["edges"]
            for node, expected in zip(saved["nodes"], obs["graph"]["nodes"]):
                assert node["id"] == expected["id"]
                np.testing.assert_allclose(node["features"], expected["features"], atol=1e-7)
            np.testing.assert_allclose(a, scene.expert(state, goal), atol=1e-7)
            state, event = scene.step(state, a, goal, disturb=True)
            if i + 1 < len(states):
                assert event in (None, "grasp")
            else:
                assert event == "success"
    left = ds[ds.index.index((index["train_00000_0_nominal"], 0))]
    right = ds[ds.index.index((index["train_00000_1_nominal"], 0))]
    np.testing.assert_array_equal(left["images"]["top"], right["images"]["top"])
    assert left["graph"]["nodes"] == right["graph"]["nodes"]
    assert left["graph"]["edges"] != right["graph"]["edges"]
    config.action.state_dim = config.action.dim = 3
    batch = PolicyCollator(config)([left, right])
    assert batch["actions"].shape == (2, 4, 3) and batch["state"].shape == (2, 3)
    with pytest.raises(FileExistsError):
        generate(mixed.parent, **options)
