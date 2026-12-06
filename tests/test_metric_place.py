from pathlib import Path

import numpy as np
import pytest
import torch

from wise_vla import WISEConfig
from wise_vla.data.dataset import EpisodeDataset
from wise_vla.evaluate import evaluate
from wise_vla.metric_place import STEPS, Scene, advance, benchmark, error, generate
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


def test_train_reload_and_paired_evaluation(tmp_path):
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
    policy = WISEPolicy.from_checkpoint(run_training(config, settings))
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
