import copy
import json
from dataclasses import replace

import numpy as np
import pytest
import torch

from wise_vla.graph import GraphTensorizer, WorldGraph
from wise_vla.model import WISEVLA


def test_multi_relational_directed_edges(config, snapshot):
    snapshot["edges"].append(
        {"source": "cube", "target": "tray", "relation": "on", "confidence": 0.8}
    )
    graph = GraphTensorizer(config.graph)([snapshot])
    assert graph.edges[0, 0, 1].count_nonzero() == 2
    assert graph.edges[0, 1, 0].count_nonzero() == 0
    assert graph.target.item() == 0


@pytest.mark.parametrize(
    "mutation", ["duplicate", "unknown_relation", "nan", "bad_target", "too_many", "self_edge"]
)
def test_graph_rejects_invalid(config, snapshot, mutation):
    if mutation == "duplicate":
        snapshot["nodes"].append(copy.deepcopy(snapshot["nodes"][0]))
    elif mutation == "unknown_relation":
        snapshot["edges"][0]["relation"] = "imaginary"
    elif mutation == "nan":
        snapshot["nodes"][0]["features"][0] = float("nan")
    elif mutation == "bad_target":
        snapshot["target_id"] = "missing"
    elif mutation == "too_many":
        config.graph.max_nodes = 1
    else:
        snapshot["edges"][0]["target"] = "cube"
    with pytest.raises(ValueError):
        GraphTensorizer(config.graph)([snapshot])


def test_permutation_equivariance_and_direction(config, batch):
    config.action.condition_on_target = True
    model = WISEVLA(config).eval()
    graph = batch["graph"]
    original = model.encode(batch["vlm_inputs"], graph)
    perm = torch.tensor([1, 0])
    shuffled = replace(
        graph,
        features=graph.features[:, perm],
        node_types=graph.node_types[:, perm],
        node_mask=graph.node_mask[:, perm],
        edges=graph.edges[:, perm][:, :, perm],
    )
    inputs = dict(batch["vlm_inputs"])
    for key in ("node_input_ids", "node_attention_mask"):
        inputs[key] = inputs[key][:, perm]
    result = model.encode(inputs, shuffled)
    torch.testing.assert_close(original.graph[:, 0], result.graph[:, 0], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(
        original.graph[:, 1:][:, perm], result.graph[:, 1:], atol=1e-5, rtol=1e-5
    )
    torch.testing.assert_close(
        original.target_logits[:, perm], result.target_logits, atol=1e-5, rtol=1e-5
    )
    torch.testing.assert_close(original.target_condition, result.target_condition)
    reversed_graph = graph.with_edges(graph.edges.transpose(1, 2))
    assert not torch.allclose(
        original.graph, model.encode(batch["vlm_inputs"], reversed_graph).graph
    )


def test_empty_and_padded_graphs_finite(config, model, samples):
    from wise_vla.data.dataset import PolicyCollator

    samples = copy.deepcopy(samples)
    samples[0]["graph"] = {"nodes": [], "edges": []}
    batch = PolicyCollator(config)(samples)
    result = model(**batch)
    assert torch.isfinite(result["loss"])
    model.eval()
    action = model.sample_actions(**{k: batch[k] for k in ("vlm_inputs", "graph", "state")})
    assert torch.isfinite(action).all()


def test_world_graph_expiry_and_order():
    with pytest.raises(ValueError, match="max_age"):
        WorldGraph(max_age=float("nan"))
    world = WorldGraph(max_age=1)
    for uid in ("a", "b"):
        world.upsert_node(uid, label=uid, node_type=1, position=(0, 0, 0), timestamp=0)
    world.set_relation("a", "near", "b", timestamp=0)
    assert world.snapshot(0.5)["nodes"][0]["features"][11] == 0.5
    assert not world.snapshot(2)["nodes"]
    assert not world.snapshot(2)["edges"]
    with pytest.raises(ValueError, match="Out-of-order"):
        world.upsert_node("a", label="a", node_type=1, position=(0, 0, 0), timestamp=-1)
    with pytest.raises(ValueError, match="stale"):
        world.snapshot(2, target_id="a")
    world.remove_node("a")
    assert not world.edges


def test_tracker_numpy_values_produce_a_json_and_tensor_ready_snapshot(config):
    world = WorldGraph(max_age=np.float32(2))
    for uid in ("part", "kit"):
        world.upsert_node(
            uid,
            label=uid,
            node_type=np.int64(1),
            position=np.array([0.25, 0, 0], np.float32),
            confidence=np.float32(0.75),
            timestamp=np.float32(4),
        )
    world.set_relation(
        "part", "part_of", "kit", confidence=np.float32(0.5), timestamp=np.float32(4)
    )
    snapshot = world.snapshot(np.float32(5))
    assert json.loads(json.dumps(snapshot, allow_nan=False)) == snapshot
    batch = GraphTensorizer(config.graph)([snapshot])
    assert batch.node_types.tolist() == [[1, 1]]
    assert batch.features[0, 0, [0, 10, 11]].tolist() == [0.25, 0.75, 0.5]
    assert batch.edges[0, 0, 1, config.graph.relations.index("part_of")].item() == 0.5


def test_snapshot_freezes_the_metric_command_for_each_observation(config):
    world = WorldGraph()
    world.upsert_node("part", label="part", node_type=1, position=(0, 0, 0), timestamp=0)
    goal = {
        "object_id": "part",
        "position": np.array([0.05, 0, 0], np.float32),
        "quaternion": [0, 0, 0, 1],
    }
    before = world.snapshot(0, metric_goal=goal)
    goal["position"][0] = 0.10
    goal["quaternion"][:] = [0, 0, 1, 0]
    after = world.snapshot(1, metric_goal=goal)

    assert before["metric_goal"]["position"][0] == pytest.approx(0.05)
    assert before["metric_goal"]["quaternion"] == [0, 0, 0, 1]
    recorded = json.loads(json.dumps([before, after], allow_nan=False))
    batch = GraphTensorizer(config.graph)(recorded)
    assert batch.metric_goal.pose[:, 0].tolist() == pytest.approx([0.05, 0.10])
    assert batch.metric_goal.pose[:, 3:].tolist() == [[0, 0, 0, 1], [0, 0, 1, 0]]


@pytest.mark.parametrize("bad_time", [float("nan"), float("inf"), float("-inf")])
def test_invalid_tracker_times_preserve_last_observation(bad_time):
    world = WorldGraph()
    fields = dict(label="part", node_type=1, position=(0, 0, 0))
    world.upsert_node("a", **fields, timestamp=0)
    world.upsert_node("b", **fields, timestamp=0)
    world.set_relation("a", "near", "b", timestamp=0)
    previous = world.snapshot(0)
    with pytest.raises(ValueError, match="finite"):
        world.upsert_node("a", **fields, timestamp=bad_time)
    with pytest.raises(ValueError, match="finite"):
        world.set_relation("a", "near", "b", timestamp=bad_time)
    with pytest.raises(ValueError, match="finite"):
        world.snapshot(bad_time)
    assert world.snapshot(0) == previous
    world.upsert_node("a", **fields, timestamp=1)
    world.set_relation("a", "near", "b", timestamp=1)


def test_invalid_tracker_geometry_leaves_last_pose_intact():
    world = WorldGraph()
    fields = dict(label="part", node_type=1)
    world.upsert_node("part", **fields, position=(1, 2, 3), timestamp=10)
    previous = world.snapshot(10)
    with pytest.raises(ValueError, match="finite"):
        world.upsert_node("part", **fields, position=(np.nan, 2, 3), timestamp=11)
    assert world.snapshot(10) == previous
