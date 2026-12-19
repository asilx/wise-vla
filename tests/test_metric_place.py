import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from wise_vla import WISEConfig
from wise_vla.data.dataset import EpisodeDataset
from wise_vla.evaluate import evaluate
from wise_vla.metric_place import STEPS, Scene, advance, benchmark, error, generate, main, rollout
from wise_vla.policy import WISEPolicy
from wise_vla.train import TrainingConfig, run_training


def test_commands_are_paired_and_expert_reaches_both_goals(tmp_path):
    root = tmp_path / "data"
    path = generate(root, train_scenes=1, val_scenes=1)
    with pytest.raises(FileExistsError):
        generate(root)
    data = EpisodeDataset(path, 2, split="train")
    assert len(data) == 2 * STEPS
    a, b = data[0], data[STEPS]
    assert a["graph"]["nodes"] == b["graph"]["nodes"]
    assert a["graph"]["edges"] == b["graph"]["edges"]
    assert a["graph"]["metric_goal"] != b["graph"]["metric_goal"]
    assert "target_id" not in a["graph"]
    np.testing.assert_array_equal(a["images"]["top"], b["images"]["top"])
    np.testing.assert_array_equal(a["state"], b["state"])
    assert not np.allclose(a["actions"], b["actions"])
    assert not data[STEPS - 1]["action_mask"][1].any()
    scene = Scene.sample(42, "train", 0)
    assert not torch.allclose(scene.start, Scene.sample(42, "val", 0).start)
    for episode, sign in enumerate((-1, 1)):
        hand = part = scene.start
        for t in range(STEPS):
            action = torch.from_numpy(data[STEPS * episode + t]["actions"][0])
            hand, part = advance(hand, part, action)
        delta = error(part, scene.command(sign)[0])
        assert delta[:3].norm() < 0.01
        assert delta[3:].norm() < np.deg2rad(5)


@pytest.fixture
def metric_run(tmp_path):
    config = WISEConfig.load(Path(__file__).parents[1] / "configs" / "metric_place.yaml")
    config.action.inference_steps = 1
    manifest = generate(tmp_path / "data", train_scenes=1, val_scenes=1)
    settings = TrainingConfig(
        manifest=str(manifest),
        output_dir=str(tmp_path / "train"),
        batch_size=2,
        max_steps=2,
        warmup_steps=1,
    )
    return manifest, run_training(config, settings)


def test_train_reload_and_paired_evaluation(metric_run):
    manifest, checkpoint = metric_run
    policy = WISEPolicy.from_checkpoint(checkpoint)
    val = EpisodeDataset(manifest, 2, split="val")
    offline = evaluate(policy.model, val, policy.stats, batch_size=2, max_batches=1)
    assert offline["metric_goal_examples"] == 2
    assert set(offline["metric_goal_normalized_mse"]) == {"full", "pose", "graph", "none"}
    assert offline["metric_goal_normalized_mse"]["full"] == offline["normalized_action_mse"]
    report = benchmark(policy, scenes=1)
    for key in ("full", "pose", "graph", "none", "learned", "slip", "slip_no_correction"):
        assert np.isfinite(report["results"][key]["mean_position_error_m"])
    # Identical inputs without the numeric command cannot solve separated goals.
    for key in ("graph", "none"):
        assert report["results"][key]["pairs_both_successful"] == 0


def test_rgbd_cli_compares_feedback_with_matched_commands(metric_run, tmp_path, monkeypatch):
    _, checkpoint = metric_run
    output = tmp_path / "feedback.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "wise-vla-metric-place",
            "evaluate",
            "--checkpoint",
            str(checkpoint),
            "--rgbd",
            "--scenes",
            "1",
            "--output",
            str(output),
        ],
    )
    main()
    report = json.loads(output.read_text())
    assert report["synthetic_only"] and report["commands"] == 2
    results = report["results"]
    assert set(results) == {"rgbd_clean", "rgbd_all_points", "rgbd_robust"}
    for row in results.values():
        assert sum(row["tracking_updates"].values()) == 2 * STEPS
        assert np.isfinite(row["mean_position_error_m"])


def test_rgbd_slip_updates_the_graph_only_when_observed():
    class StationaryPolicy:
        def __init__(self):
            self.positions = []

        def predict(self, *, graph, **kwargs):
            part = next(node for node in graph["nodes"] if node["id"] == "part")
            self.positions.append(part["features"][:3])
            return np.zeros((1, 6))

    scene = Scene.sample(42, "test", 0)
    clean, unfiltered, robust = StationaryPolicy(), StationaryPolicy(), StationaryPolicy()
    rollout(clean, scene, 1, "rgbd_clean", 42)
    rollout(unfiltered, scene, 1, "rgbd_all_points", 42)
    rollout(robust, scene, 1, "rgbd_robust", 42)
    # A stationary hand cannot reveal the slip. Only reliable visual feedback can.
    np.testing.assert_allclose(robust.positions, clean.positions, atol=0.001)
    np.testing.assert_allclose(unfiltered.positions[3:6], [unfiltered.positions[1]] * 3, atol=1e-7)
    assert np.linalg.norm(np.subtract(robust.positions[3], unfiltered.positions[3])) > 0.04
    np.testing.assert_allclose(unfiltered.positions[6:], clean.positions[6:], atol=0.001)


def test_rgbd_waits_for_a_first_fix_without_exposing_simulator_pose(monkeypatch):
    monkeypatch.setattr("wise_vla.metric_place.fit_rgbd_pose", lambda *args, **kwargs: None)
    scene = Scene.sample(42, "test", 0)
    counts = {"visual": 0, "kinematic": 0, "unavailable": 0}
    # No policy is needed because no action can be requested without a pose.
    rollout(None, scene, 1, "rgbd_robust", 42, tracking_counts=counts)
    assert counts == {"visual": 0, "kinematic": 0, "unavailable": STEPS}
