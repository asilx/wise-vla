"""Geometry, causal grounding, attention, feedback and migration contracts."""

import copy
import math

import numpy as np
import pytest
import torch

from wise_vla import WISEVLA, ObjectPoseTracker, TaskMemory, WISEConfig, displacement_goal
from wise_vla.checkpoint import (
    EMA,
    load_policy_model,
    read_checkpoint,
    restore_weights,
    save_checkpoint,
)
from wise_vla.data.dataset import PolicyCollator
from wise_vla.data.normalization import NormalizationStats
from wise_vla.geometry import IDENTITY
from wise_vla.graph import GraphTensorizer
from wise_vla.policy import WISEPolicy
from wise_vla.tracking import fit_visual_pose

S = math.sqrt(0.5)
X90 = (S, 0, 0, S)
Z90 = (0, 0, S, S)
COMMAND = {"object_id": "cube", "relation": "near", "position": [0.1, 0, 0]}
STATS = NormalizationStats([0.0] * 7, [1.0] * 7, [0.0] * 7, [1.0] * 7)


def test_noncommuting_frames_and_identity_centered_residual(config, snapshot):
    obj, anchor = snapshot["nodes"]
    obj["features"][:7] = [1, 2, 3, *X90]
    anchor["features"][:7] = [3, 1, 3, *Z90]
    snapshot["metric_goal"] = dict(COMMAND, quaternion=X90, observer_pose=[1, 1, 3, *Z90])
    graph = GraphTensorizer(config.graph)([snapshot]).to("cpu")
    pose = graph.metric_goal.features(graph, 0.1)
    # Observer sees Rz^-1 Rx. In base: goal (3,1.1,3), Rg=Rz Rx; Rg Rt^-1=Rz.
    torch.testing.assert_close(pose.current[0], torch.tensor([10.0, 0, 0, -1, -1, 0, 0, -1, 1]))
    torch.testing.assert_close(pose.residual[0], torch.tensor([20.0, -9, 0, -1, 1, 0, -1, -1, 0]))
    graph.features[..., 3:7] *= -2
    same = graph.metric_goal.features(graph, 0.1)
    torch.testing.assert_close(same.current, pose.current)
    torch.testing.assert_close(same.residual, pose.residual)
    graph.metric_goal.orient.fill_(False)
    assert graph.metric_goal.features(graph, 1).residual[:, 3:].count_nonzero() == 0


def test_displacement_freezes_goal_in_base(config, snapshot):
    start = snapshot["nodes"][0]["features"][:7]
    command = displacement_goal("cube", start, [0.2, 0, 0], X90, observer_pose=[1, 0, 0, *Z90])
    np.testing.assert_allclose(command["position"], [0.1, 0.4, 0.3], atol=1e-6)
    np.testing.assert_allclose(command["quaternion"], [0, S, 0, S], atol=1e-6)
    snapshot["metric_goal"] = command
    reached = copy.deepcopy(snapshot)
    reached["nodes"][0]["features"][:7] = command["position"] + command["quaternion"]
    graph = GraphTensorizer(config.graph)([snapshot, reached])
    pose = graph.metric_goal.features(graph, 0.1)
    assert pose.roles.tolist() == [[0, -100], [0, -100]]
    assert pose.residual[0, 1].item() == pytest.approx(2)
    assert pose.residual[1].abs().max() < 1e-6


@pytest.mark.parametrize(
    "change",
    [
        {"object_id": "missing"},
        {"object_id": ""},
        {"anchor_id": "tray"},
        {"relation": "inside"},
        {"relation": "unknown"},
        {"observer_pose": [0] * 7},
        {"quaternion": [0] * 4},
        {"position": [0, 0, float("inf")]},
        {"position": [1, 2]},
        {"position_cm": [1, 2, 3]},
    ],
)
def test_invalid_metric_commands_fail_before_inference(config, snapshot, change):
    snapshot["metric_goal"] = {**COMMAND, **change}
    with pytest.raises(ValueError):
        GraphTensorizer(config.graph)([snapshot])


def test_command_requires_unambiguous_positive_fresh_evidence(config, snapshot):
    tensorize = GraphTensorizer(config.graph)
    snapshot["metric_goal"] = COMMAND
    snapshot["nodes"].append({**copy.deepcopy(snapshot["nodes"][1]), "id": "other"})
    snapshot["edges"].append({**snapshot["edges"][0], "target": "other"})
    with pytest.raises(ValueError, match="unique"):
        tensorize([snapshot])
    snapshot["edges"][1]["confidence"] = 0.0
    tensorize([snapshot])
    tray = snapshot["nodes"][1]["features"]
    for i, value in ((10, 0), (11, 1.01), (6, 0)):
        saved = tray[i]
        tray[i] = value
        with pytest.raises(ValueError, match="fresh poses"):
            tensorize([snapshot])
        tray[i] = saved
    snapshot["metric_goal"] = {"object_id": "cube", "anchor_id": "cube"}
    with pytest.raises(ValueError, match="distinct"):
        tensorize([snapshot])


def test_mixed_batch_gradients_and_nonmetric_fallback(model, config, samples):
    samples[0]["graph"]["metric_goal"] = COMMAND
    samples[1]["graph"] = {}
    batch = PolicyCollator(config)(samples)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        context = model.encode(batch["vlm_inputs"], batch["graph"])
        losses = model(**batch, mask_relations=False)
    assert context.pose.valid.tolist() == [True, False]
    assert context.pose.roles.tolist() == [[0, 1], [-100, -100]]
    assert context.pose_tokens[1].count_nonzero() == 0
    assert context.pose_condition[1].count_nonzero() == 0
    assert not context.for_actions().action_memory_mask[1, -2:].any()
    losses["flow_loss"].backward(retain_graph=True)
    for layer in (
        model.pose_encoder.current,
        model.pose_encoder.residual,
        model.pose_encoder.modulation,
    ):
        assert layer[0].weight.grad.abs().sum() > 0
    losses["goal_loss"].backward()
    assert model.goal_head.readout[-1].weight.grad.abs().sum() > 0
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
    model.eval()
    inputs = {k: batch[k] for k in ("vlm_inputs", "graph", "state")}
    noise = torch.randn_like(batch["actions"])
    full = model.sample_actions(**inputs, noise=noise)
    base = model.sample_actions(**inputs, noise=noise, conditioning="graph")
    torch.testing.assert_close(full[1], base[1])
    assert not torch.allclose(full[0], base[0])


def test_masked_relation_cannot_leak_via_pose_or_role_loss(model, config, samples):
    for sample in samples:
        sample["graph"]["metric_goal"] = COMMAND
    batch = PolicyCollator(config)(samples)
    config.graph.relation_mask_probability = 1.0
    args = dict(noise=torch.randn_like(batch["actions"]), time=torch.tensor([0.1, 0.7]))
    hidden = model(**batch, **args)
    assert hidden["goal_loss"] == 0
    assert batch["graph"].metric_goal.features(batch["graph"], 1).valid.all()
    batch["graph"].metric_goal = None
    torch.testing.assert_close(hidden["flow_loss"], model(**batch, **args)["flow_loss"])


def test_actions_are_permutation_invariant_and_ablation_removes_both_metric_paths(config, samples):
    config.action.condition_on_target = True
    model = WISEVLA(config).eval()
    a, b = samples
    a["graph"]["metric_goal"] = b["graph"]["metric_goal"] = COMMAND
    b["graph"]["nodes"].reverse()
    b["graph"]["target_id"] = "tray"
    collate = PolicyCollator(config)
    noise = torch.randn(1, 8, 7).expand(2, -1, -1)

    def sample(mode, **kwargs):
        batch = collate(samples)
        return model.sample_actions(
            batch["vlm_inputs"],
            batch["graph"],
            batch["state"],
            noise=noise,
            conditioning=mode,
            steps=2,
            **kwargs,
        )

    baseline = sample("full")
    torch.testing.assert_close(baseline[0], baseline[1])
    b["graph"]["metric_goal"] = dict(COMMAND, position=[0.1, 0.3, 0.4], quaternion=Z90)
    for mode in ("full", "pose"):
        new = sample(mode)
        assert not torch.allclose(new[0], new[1])
    for mode in ("graph", "none"):
        new = sample(mode)
        torch.testing.assert_close(new[0], new[1])
    torch.testing.assert_close(new, sample("full", ablate_graph=True), rtol=0, atol=0)
    with pytest.raises(ValueError):
        sample("pose", ablate_graph=True)


def test_contact_propagates_rigid_motion_and_vision_corrects_slip():
    tracker = ObjectPoseTracker(max_occlusion=0.5)

    def update(t, hand=IDENTITY, visual=None, holding=True):
        return tracker.update(timestamp=t, hand_pose=hand, visual_pose=visual, holding=holding)

    assert update(0) is None
    update(0, visual=[1, 0, 0, *X90])
    propagated = update(0.1, [2, 0, 0, *Z90])
    assert tracker.source == "kinematic"
    np.testing.assert_allclose(propagated, [2, 1, 0, 0.5, 0.5, 0.5, 0.5], atol=1e-6)
    update(0.2, visual=[0, 0.1, 0, 0, 0, 0, 1])
    assert tracker.source == "visual"
    np.testing.assert_allclose(update(0.3)[:3], [0, 0.1, 0], atol=1e-6)
    assert update(0.35, holding=False) is None
    assert update(0.4) is None  # No resurrection after an unobserved regrasp.
    update(0.5, visual=IDENTITY)
    assert update(0.6, hand=None) is None
    assert update(0.7) is None
    update(0.8, visual=IDENTITY)
    assert update(1.31) is None
    for t in (float("nan"), 0):
        with pytest.raises(ValueError, match="timestamps"):
            update(t)
    tracker.reset()
    assert update(0) is None


def test_visual_alignment_accepts_planar_tracks_and_rejects_degeneracy_and_bad_fits():
    reference = np.array([[0.0, 0, 0], [0.03, 0, 0], [0.0, 0.06, 0], [-0.02, 0, 0]])
    # A quarter turn about z followed by a translation.
    measured = reference[:, [1, 0, 2]] * [-1, 1, 1] + [0.1, 0.4, 0.6]
    pose = fit_visual_pose(reference, measured)
    np.testing.assert_allclose(pose, [0.1, 0.4, 0.6, *Z90], atol=1e-6)
    assert fit_visual_pose(reference[:2], measured[:2]) is None
    assert fit_visual_pose([], []) is None
    assert fit_visual_pose(reference[:0], []) is None
    with pytest.raises(ValueError, match="corresponding"):
        fit_visual_pose([], measured[:1])
    with pytest.raises(ValueError, match="corresponding"):
        fit_visual_pose(np.empty((0, 2)), [])
    assert fit_visual_pose(reference[[0, 1, 3]], measured[[0, 1, 3]]) is None
    measured[2, 0] += 1
    assert fit_visual_pose(reference, measured) is None
    with pytest.raises(ValueError, match="corresponding"):
        fit_visual_pose(reference, measured[:3])


def test_occlusion_expires_when_the_sensor_reuses_its_timestamp_buffer():
    tracker = ObjectPoseTracker(max_occlusion=0.5)
    clock = np.array(1.0)
    tracker.update(timestamp=clock, holding=True, hand_pose=IDENTITY, visual_pose=IDENTITY)
    clock[...] = 1.75
    assert tracker.update(timestamp=clock, holding=True, hand_pose=IDENTITY) is None
    clock[...] = 1.5
    with pytest.raises(ValueError, match="timestamps"):
        tracker.update(timestamp=clock, holding=True, hand_pose=IDENTITY)


@pytest.mark.parametrize("scalar", [np.bool_, torch.tensor])
def test_boolean_sensor_contact_supports_kinematics_and_release(scalar):
    tracker = ObjectPoseTracker()
    tracker.update(timestamp=0, holding=scalar(True), visual_pose=IDENTITY, hand_pose=IDENTITY)
    assert tracker.update(timestamp=0.1, holding=scalar(True), hand_pose=IDENTITY) == list(IDENTITY)
    assert tracker.update(timestamp=0.2, holding=scalar(False), hand_pose=IDENTITY) is None
    for invalid in (1, np.array([True]), torch.tensor(1)):
        with pytest.raises(ValueError, match="boolean contact"):
            tracker.update(timestamp=0.3, holding=invalid)


def test_learned_displacement_ignores_labels_and_needs_no_reference(model, samples):
    policy = WISEPolicy(model, STATS)
    obs = {k: samples[0][k] for k in ("images", "instruction")}
    graph = {
        "nodes": [samples[0]["graph"]["nodes"][0]],
        "target_id": "invalid",
        "metric_goal": {"object_id": "ignore"},
    }
    goal = policy.ground_displacement(**obs, graph=graph, translation=[0, 0, 0.1])
    assert goal["object_id"] == "cube"
    np.testing.assert_allclose(goal["position"], [0.1, 0.2, 0.4])
    with pytest.raises(ValueError, match="eligible"):
        policy.ground_goal(**obs, graph=graph)
    with pytest.raises(ValueError, match="eligible"):
        policy.ground_displacement(**obs, graph={}, translation=[0, 0, 0.1])


def test_grounding_assignment_change_and_withdrawal_invalidate_queue(model, samples):
    policy = WISEPolicy(model, STATS)
    snap = samples[0]["graph"]
    snap["edges"] = []
    other = {**copy.deepcopy(snap["nodes"][1]), "id": "other"}
    other["features"][0] += 1
    snap["nodes"].append(other)
    mem = TaskMemory("job")
    obs = {key: samples[0][key] for key in ("images", "instruction", "graph")}
    obs["task_memory"] = mem

    def assign(revision, target):
        mem.update(scope="job", relation="part_of", source="cube", target=target, revision=revision)

    assign(1, "tray")
    command = policy.ground_goal(**obs, relation="part_of", position=(0, 0, 0.1))
    assert command["object_id"] == "cube" and command["relation"] == "part_of"
    assert "anchor_id" not in command
    snap["metric_goal"] = command
    obs["state"] = samples[0]["state"]
    first = policy.act(**obs, seed=42)
    assert policy.queue
    assign(2, "other")
    after = policy.act(**obs, seed=42)
    np.testing.assert_array_equal(after, policy.predict(**obs, seed=42)[0])
    assert not np.allclose(first, after)
    assign(3, None)
    with pytest.raises(ValueError, match="Unresolved"):
        policy.act(**obs, seed=42)
    assert not policy.queue


def test_v1_weights_and_ema_load_exactly_and_only_new_stage_adds_heads(config, batch, tmp_path):
    old = copy.deepcopy(config)
    old.action.condition_on_pose = False
    v1 = WISEVLA(old).eval()
    path = tmp_path / "old.pt"
    ema = EMA(v1)
    save_checkpoint(path, v1, stats=STATS, ema=ema)
    payload = read_checkpoint(path)
    del payload["config"]["action"]["condition_on_pose"]
    del payload["config"]["action"]["pose_scale"]
    del payload["config"]["graph"]["goal_loss_weight"]
    torch.save(payload, path)
    loaded, _ = load_policy_model(path)
    assert loaded.pose_encoder is None and loaded.goal_head is None
    inputs = {key: batch[key] for key in ("vlm_inputs", "graph", "state")}
    inputs["noise"] = torch.randn_like(batch["actions"])
    expected = v1.sample_actions(**inputs)
    torch.testing.assert_close(expected, loaded.sample_actions(**inputs), rtol=0, atol=0)
    new = WISEVLA(config).eval()
    with pytest.raises(ValueError, match="configuration mismatch"):
        restore_weights(new, payload)
    initial = new.pose_encoder.residual[0].weight.detach().clone()
    restore_weights(new, payload, new_stage=True, use_ema=True)
    torch.testing.assert_close(new.pose_encoder.residual[0].weight, initial, rtol=0, atol=0)
    torch.testing.assert_close(expected, new.sample_actions(**inputs), rtol=0, atol=0)
    payload["model"].pop("action_expert.out.weight")
    with pytest.raises(ValueError, match="checkpoint keys"):
        restore_weights(new, payload, new_stage=True)


def test_metric_configuration():
    for action in ({"condition_on_pose": "false"}, {"pose_scale": 0}, {"pose_scale": float("nan")}):
        with pytest.raises(ValueError):
            WISEConfig(action=action)
    with pytest.raises(ValueError, match="goal_loss_weight"):
        WISEConfig(graph={"goal_loss_weight": -1})
