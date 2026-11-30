import copy
import json

import numpy as np
import pytest

from wise_vla import TaskMemory
from wise_vla.data.normalization import NormalizationStats
from wise_vla.graph import WorldGraph
from wise_vla.policy import WISEPolicy


def test_update_replay_conflict_and_retraction_survive_restart():
    memory = TaskMemory("order-8")
    key = dict(scope="order-8", source="part", relation="part_of")
    assert memory.update(**key, target="left", revision=0)
    assert memory.update(**key, target="right", revision=4)
    assert not memory.update(**key, target="left", revision=3)
    assert not memory.update(**key, target="right", revision=4)
    with pytest.raises(ValueError, match="Conflicting"):
        memory.update(**key, target="left", revision=4)
    assert memory.update(**key, target=None, revision=5)
    saved = json.loads(json.dumps(memory.state_dict()))
    restored = TaskMemory.from_state_dict(saved)
    assert not restored.update(**key, target="right", revision=4)
    assert not restored.update(**key, target=None, revision=5)
    assert restored.state_dict() == saved
    assert restored.update(**key, target="left", revision=6)
    assert saved["facts"][0]["target"] is None
    with pytest.raises(ValueError, match="Duplicate"):
        TaskMemory.from_state_dict({**saved, "facts": saved["facts"] * 2})
    with pytest.raises(ValueError, match="version"):
        TaskMemory.from_state_dict({**saved, "version": 2})


@pytest.mark.parametrize(
    "change",
    [
        {"scope": "another-order"},
        {"source": ""},
        {"relation": "holding"},
        {"target": "part"},
        {"revision": -1},
        {"revision": True},
    ],
)
def test_invalid_task_updates_leave_work_order_intact(change):
    memory = TaskMemory("A")
    update = dict(scope="A", source="part", relation="part_of", target="kit", revision=0)
    with pytest.raises(ValueError):
        memory.update(**(update | change))
    assert memory.state_dict()["facts"] == []


def test_revisions_are_independent_for_each_source_and_relation():
    memory = TaskMemory("A", relations=("part_of", "inside"))
    for source, relation, target, revision in (
        ("part", "part_of", "kit", 12),
        ("part", "inside", "bin", 2),
        ("spare", "part_of", "kit", 0),
        ("part", "part_of", None, 13),
    ):
        memory.update(scope="A", source=source, relation=relation, target=target, revision=revision)
    restored = TaskMemory.from_state_dict(memory.state_dict())
    frame = {"nodes": [{"id": id_} for id_ in ("part", "kit", "spare", "bin")]}
    edges = restored.overlay(frame)["edges"]
    assert [(e["source"], e["relation"], e["target"]) for e in edges] == [
        ("part", "inside", "bin"),
        ("spare", "part_of", "kit"),
    ]


def test_overlay_resolves_live_nodes_and_preserves_only_current_contact():
    tracker = WorldGraph(max_age=1)

    def observe(ids, t):
        for uid in ids:
            tracker.upsert_node(uid, label=uid, node_type=1, position=(t, 0, 0), timestamp=t)

    memory = TaskMemory("A")
    key = dict(scope="A", source="part", relation="part_of")
    memory.update(**key, target="kit1", revision=1)
    assert memory.overlay(tracker.snapshot(0)) == {"nodes": [], "edges": []}
    observe(["part", "other", "kit0", "kit1", "hand"], 0)
    tracker.set_relation("part", "part_of", "kit0", timestamp=0)
    tracker.set_relation("other", "part_of", "kit0", timestamp=0)
    tracker.set_relation("hand", "holding", "part", timestamp=0)
    frame = tracker.snapshot(0)
    original = copy.deepcopy(frame)
    other_job = TaskMemory("B")
    assert other_job.overlay(frame) == frame
    assert other_job.overlay({**frame, "edges": []})["edges"] == []
    resolved = memory.overlay(frame)
    assert resolved["edges"] == [{**frame["edges"][0], "target": "kit1"}, *frame["edges"][1:]]
    assert frame == original

    # Tracker expires kit1 and contact. Remembering a destination cannot restore its pose.
    observe(["part", "kit0"], 2)
    tracker.set_relation("part", "part_of", "kit0", timestamp=2)
    frame = tracker.snapshot(2)
    assert memory.overlay(frame) == {**frame, "edges": []}
    observe(["kit1"], 2)
    frame = tracker.snapshot(2)
    expected = [{**frame["edges"][0], "target": "kit1"}]
    restored = TaskMemory.from_state_dict(json.loads(json.dumps(memory.state_dict())))
    assert restored.overlay(frame) == {**frame, "edges": expected}
    restored.update(**key, target=None, revision=2)
    assert restored.overlay(frame)["edges"] == []
    assert memory.overlay(frame)["edges"] == expected


def test_policy_resolves_memory_before_sampling_and_checking_cached_actions(model, samples):
    model.config.action.execute_steps = 3
    stats = NormalizationStats([0.0] * 7, [1.0] * 7, [0.0] * 7, [1.0] * 7)
    policy = WISEPolicy(model, stats)
    obs = {k: samples[0][k] for k in ("images", "instruction", "state", "graph")}
    frame = obs["graph"]
    frame.pop("target_id")
    frame["nodes"].append({**frame["nodes"][1], "id": "other"})
    memory = TaskMemory("A")
    key = dict(scope="A", source="cube", relation="part_of")
    memory.update(**key, target="tray", revision=1)
    dense = {**obs, "graph": memory.overlay(frame)}
    chunk = policy.predict(**dense, seed=3)
    np.testing.assert_array_equal(policy.predict(**obs, seed=3, task_memory=memory), chunk)
    np.testing.assert_array_equal(policy.act(**dense, seed=3, task_memory=memory), chunk[0])
    memory.update(**key, target="tray", revision=2)
    np.testing.assert_array_equal(policy.act(**obs, seed=17, task_memory=memory), chunk[1])
    memory.update(**key, target="other", revision=3)
    changed = policy.predict(**{**obs, "graph": memory.overlay(frame)}, seed=4)
    np.testing.assert_array_equal(policy.act(**obs, seed=4, task_memory=memory), changed[0])
    memory.update(**key, target=None, revision=4)
    np.testing.assert_array_equal(
        policy.act(**obs, seed=5, task_memory=memory), policy.predict(**obs, seed=5)[0]
    )
    np.testing.assert_array_equal(
        policy.act(**obs, seed=6, task_memory=TaskMemory("B")), policy.predict(**obs, seed=6)[0]
    )
