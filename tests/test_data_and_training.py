import copy
import hashlib
import json
from dataclasses import replace

import numpy as np
import pytest
import torch

from wise_vla.checkpoint import (
    EMA,
    checkpoint_sha256,
    load_policy_model,
    read_checkpoint,
    save_checkpoint,
)
from wise_vla.config import WISEConfig
from wise_vla.data.dataset import EpisodeDataset, PolicyCollator, safe_path
from wise_vla.data.normalization import NormalizationStats, fit_stats
from wise_vla.demo import make_demo_dataset
from wise_vla.evaluate import evaluate
from wise_vla.policy import ActionBounds, WISEPolicy
from wise_vla.train import TrainingConfig, run_training


@pytest.fixture
def dataset(tmp_path, config):
    manifest = make_demo_dataset(tmp_path / "dataset", episodes=3, length=5)
    return EpisodeDataset(manifest, config.action.horizon, split="train")


def test_episode_boundaries_and_split(dataset):
    last = dataset[4]
    assert last["action_mask"].sum() == 7
    assert np.count_nonzero(last["actions"][1:]) == 0
    assert dataset[5]["timestep"] == 0
    val = EpisodeDataset(dataset.manifest, 8, split="val")
    assert {e["id"] for e in val.episodes}.isdisjoint({e["id"] for e in dataset.episodes})


@pytest.mark.parametrize("symlink", [False, True])
def test_one_episode_directory_cannot_cross_splits(dataset, symlink):
    manifest = dataset.manifest
    content = json.loads(manifest.read_text())
    train, val = content["episodes"][0], content["episodes"][-1]
    val["path"] = "./" + train["path"]
    if symlink:
        alias = manifest.parent / "alias"
        try:
            alias.symlink_to(train["path"], target_is_directory=True)
        except OSError as exc:
            pytest.skip(f"Directory symlinks unavailable: {exc}")
        val["path"] = alias.name
    manifest.write_text(json.dumps(content))
    for split in ("train", "val", None):
        with pytest.raises(ValueError, match="multiple splits") as error:
            EpisodeDataset(manifest, 1, split=split)
        assert train["id"] in str(error.value) and val["id"] in str(error.value)


def test_split_selection_only_opens_selected_recordings(dataset):
    content = json.loads(dataset.manifest.read_text())
    content["episodes"][-1]["path"] = "unavailable-validation-recording"
    dataset.manifest.write_text(json.dumps(content))
    train = EpisodeDataset(dataset.manifest, 1, split="train")
    assert len(train) == len(dataset)


@pytest.mark.parametrize("file_backed", [False, True])
def test_edits_to_sample_graph_do_not_change_next_read(dataset, file_backed):
    episode = dataset.episodes[0]
    row = episode["observations"][0]
    expected = copy.deepcopy(row["graph"])
    if file_backed:
        (episode["path"] / "graph.json").write_text(json.dumps(expected))
        row["graph"] = "graph.json"
    graph = dataset[0]["graph"]
    graph["metric_goal"]["anchor_id"] = "other-fixture"
    graph["nodes"][0]["features"][0] += 1
    graph["edges"].clear()
    assert dataset[0]["graph"] == expected


@pytest.mark.parametrize(("on", "off"), [(True, False), (1, 0)])
def test_action_dimension_mask_follows_future_timestep(dataset, on, off):
    dataset.episodes[0]["observations"][3]["action_dim_mask"] = [on] * 6 + [off]
    sample = dataset[0]
    assert sample["action_mask"][2, 6]
    assert not sample["action_mask"][3, 6]
    values = np.concatenate([dataset.arrays(i)[1][:, 6] for i in range(len(dataset.episodes))])
    assert fit_stats(dataset).action_mean[6] == pytest.approx(np.delete(values, 3).mean())


@pytest.mark.parametrize("mask", [[True] * 6 + ["false"], [1] * 6 + [2], [True]])
def test_loader_and_normalization_reject_invalid_action_masks(dataset, mask):
    dataset.episodes[0]["observations"][1]["action_dim_mask"] = mask
    with pytest.raises(ValueError, match="action_dim_mask"):
        dataset[0]
    with pytest.raises(ValueError, match="action_dim_mask"):
        fit_stats(dataset)


@pytest.mark.parametrize("name", ["states", "actions"])
def test_fit_stats_rejects_mixed_channel_widths(dataset, name):
    episode = dataset.episodes[1]
    np.save(episode["path"] / f"{name}.npy", np.ones((episode["length"], 1), dtype=np.float32))
    mixed = EpisodeDataset(dataset.manifest, 1, split="train")
    with pytest.raises(ValueError, match=episode["id"]):
        fit_stats(mixed)


def test_statistics_count_timesteps_once(dataset):
    stats = fit_stats(dataset)
    all_actions = np.concatenate([dataset.arrays(i)[1] for i in range(len(dataset.episodes))])
    np.testing.assert_allclose(stats.action_mean, all_actions.mean(0), atol=1e-6)
    np.testing.assert_allclose(stats.action_std, all_actions.std(0).clip(1e-3), atol=1e-6)
    actions = torch.randn(3, 8, 7)
    torch.testing.assert_close(stats.denormalize_action(stats.normalize_action(actions)), actions)


def test_evaluation_only_reads_requested_batches(model, dataset):
    stats = fit_stats(dataset)
    dataset.episodes[0]["observations"][2]["images"] = {"front": "missing.png"}
    result = evaluate(model, dataset, stats, batch_size=2, max_batches=1)
    assert result["examples"] == 2
    with pytest.raises(FileNotFoundError, match="missing.png"):
        evaluate(model, dataset, stats, batch_size=2, max_batches=2)


@pytest.mark.parametrize("fail", [False, True])
def test_evaluation_preserves_training_mode_and_rng(model, dataset, fail):
    model.train()
    stats = fit_stats(dataset)
    before = torch.get_rng_state()
    if fail:
        dataset.episodes[0]["observations"][0]["images"] = {"front": "missing.png"}
        with pytest.raises(FileNotFoundError):
            evaluate(model, dataset, stats, max_batches=1)
    else:
        evaluate(model, dataset, stats, max_batches=1)
    assert model.training and model.action_expert.training
    assert not model.backbone.training
    assert torch.equal(torch.get_rng_state(), before)


@pytest.mark.parametrize("layer", ["action_expert.out", "graph_encoder.target_query"])
def test_evaluation_rejects_nonfinite_predictions(model, dataset, layer):
    model.eval()
    with torch.no_grad():
        model.get_submodule(layer).bias.fill_(float("nan"))
    with pytest.raises(FloatingPointError, match="Non-finite"):
        evaluate(model, dataset, fit_stats(dataset), max_batches=1)
    assert not model.training


def test_dataset_root_and_invalid_stats(tmp_path):
    with pytest.raises(ValueError, match="escapes"):
        safe_path(tmp_path, "../outside")
    with pytest.raises(ValueError):
        NormalizationStats([0], [0], [0], [1])


def test_checkpoint_roundtrip_preserves_frozen_tiny(model, batch, tmp_path):
    stats = NormalizationStats([0.0] * 7, [1.0] * 7, [0.0] * 7, [1.0] * 7)
    model.eval()
    noise = torch.randn_like(batch["actions"])
    inputs = {k: batch[k] for k in ("vlm_inputs", "graph", "state")}
    before = model.sample_actions(**inputs, noise=noise)
    path = tmp_path / "policy.pt"
    save_checkpoint(path, model, stats=stats)
    torch.manual_seed(999)
    with path.open("rb") as stream:
        stream.read(16)
        assert checkpoint_sha256(stream) == hashlib.sha256(path.read_bytes()).hexdigest()
        assert stream.tell() == 0
        restored, restored_stats = load_policy_model(stream)
    after = restored.sample_actions(**inputs, noise=noise)
    torch.testing.assert_close(before, after, rtol=0, atol=0)
    assert restored_stats == stats
    assert not read_checkpoint(path)["excluded_frozen_backbone"]


def test_overlapping_checkpoint_saves_publish_complete_payloads(
    model, dataset, tmp_path, monkeypatch
):
    path = tmp_path / "checkpoints" / "latest.pt"
    stats = fit_stats(dataset)
    serialize = torch.save

    def interleave(payload, destination):
        serialize(payload, destination)
        if payload["trainer"]["step"] == 1:
            # Finish the other save between this writer's serialization and its rename.
            save_checkpoint(path, model, stats=stats, trainer_state={"step": 2})
            assert read_checkpoint(path)["trainer"]["step"] == 2

    monkeypatch.setattr(torch, "save", interleave)
    save_checkpoint(path, model, stats=stats, trainer_state={"step": 1})
    assert read_checkpoint(path)["trainer"]["step"] == 1
    assert list(path.parent.iterdir()) == [path]


def test_failed_checkpoint_save_keeps_previous_file_and_cleans_staging(
    model, dataset, tmp_path, monkeypatch
):
    path = tmp_path / "checkpoints" / "latest.pt"
    stats = fit_stats(dataset)
    save_checkpoint(path, model, stats=stats)
    previous = path.read_bytes()

    def interrupt(payload, destination):
        with open(destination, "wb") as stream:
            stream.write(b"partial")
        raise OSError("interrupted write")

    monkeypatch.setattr(torch, "save", interrupt)
    with pytest.raises(OSError, match="interrupted write"):
        save_checkpoint(path, model, stats=stats)
    assert path.read_bytes() == previous
    assert list(path.parent.iterdir()) == [path]


def test_ema_load_rejects_broadcastable_weight_shapes(model, dataset, tmp_path):
    ema = EMA(model)
    name = "visual_projection.0.weight"
    ema.shadow[name] = ema.shadow[name][:1]
    path = tmp_path / "policy.pt"
    save_checkpoint(path, model, stats=fit_stats(dataset), ema=ema)
    with pytest.raises(ValueError, match="EMA.*shape"):
        load_policy_model(path)
    restored, _ = load_policy_model(path, use_ema=False)
    torch.testing.assert_close(restored.state_dict()[name], model.state_dict()[name])


def test_ema_context_restores_even_on_error(model):
    ema = EMA(model, decay=0.5)
    parameter = next(p for p in model.parameters() if p.requires_grad)
    original = parameter.detach().clone()
    with torch.no_grad():
        parameter.add_(2)
    ema.update(model)
    with pytest.raises(RuntimeError):
        with ema.apply(model):
            torch.testing.assert_close(parameter, original + 1)
            raise RuntimeError("intentional")
    torch.testing.assert_close(parameter, original + 2)


def test_training_requires_a_named_split():
    with pytest.raises(ValueError, match="train_split"):
        TrainingConfig(train_split=None)


@pytest.mark.parametrize("steps", [float("nan"), 1.5])
def test_step_budget_requires_whole_updates(steps):
    with pytest.raises(ValueError, match="max_steps"):
        TrainingConfig(max_steps=steps)


@pytest.mark.parametrize("key", ["learning_rate", "weight_decay", "grad_clip"])
@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_training_rejects_nonfinite_optimizer_settings(key, value):
    with pytest.raises(ValueError, match="optimizer"):
        TrainingConfig(**{key: value})


@pytest.mark.parametrize("key", ["relation_loss_weight", "target_loss_weight"])
def test_nonfinite_graph_loss_weights_are_rejected(key):
    with pytest.raises(ValueError, match=key):
        WISEConfig(graph={key: float("nan")})


def test_logged_learning_rate_is_the_rate_used_for_the_update(config, dataset, tmp_path):
    settings = TrainingConfig(
        manifest=str(dataset.manifest),
        output_dir=str(tmp_path / "run"),
        max_steps=4,
        warmup_steps=2,
        learning_rate=0.001,
        log_every=1,
    )
    path = run_training(config, settings, stop_after=1)
    run_training(config, settings, resume=path)
    rows = (path.parent / "metrics.jsonl").read_text().splitlines()
    assert [json.loads(row)["lr"] for row in rows] == pytest.approx([0.0005, 0.001, 0.001, 0.00055])


def test_finished_resume_returns_source_without_claiming_another_run(config, dataset, tmp_path):
    settings = TrainingConfig(
        manifest=str(dataset.manifest), output_dir=str(tmp_path / "run"), max_steps=1
    )
    source = run_training(config, settings)
    other = tmp_path / "other"
    redirected = replace(settings, output_dir=str(other))
    assert run_training(config, redirected, resume=str(source)) == source
    assert not other.exists()
    other.mkdir()
    (other / "latest.pt").write_bytes(b"unrelated run")
    assert run_training(config, redirected, resume=source) == source
    assert (other / "latest.pt").read_bytes() == b"unrelated run"
    assert not (other / "training_config.json").exists()


def test_resume_rejects_export_and_incomplete_training_state(model, config, dataset, tmp_path):
    settings = TrainingConfig(
        manifest=str(dataset.manifest), output_dir=str(tmp_path / "run"), max_steps=2
    )
    source = tmp_path / "export.pt"
    save_checkpoint(source, model, stats=fit_stats(dataset))
    with pytest.raises(ValueError, match="init-from"):
        run_training(config, settings, resume=source)
    assert not (tmp_path / "run").exists()
    path = run_training(config, settings, stop_after=1)
    payload = read_checkpoint(path)
    payload["rng_states"] = []
    torch.save(payload, source)
    with pytest.raises(ValueError, match="RNG"):
        run_training(config, settings, resume=source)
    payload = read_checkpoint(path)
    payload["ema"].pop("visual_projection.0.weight")
    torch.save(payload, source)
    with pytest.raises(ValueError, match="EMA"):
        run_training(config, settings, resume=source)
    assert read_checkpoint(path)["trainer"]["step"] == 1


@pytest.mark.parametrize("condition_on_target", [False, True])
def test_training_resume_matches_uninterrupted(config, dataset, tmp_path, condition_on_target):
    config.action.condition_on_target = condition_on_target
    settings = TrainingConfig(
        manifest=str(dataset.manifest),
        output_dir=str(tmp_path / "full"),
        max_steps=6,
        batch_size=3,
        grad_accumulation=2,
        warmup_steps=2,
        checkpoint_every=2,
        log_every=10,
        learning_rate=0.001,
    )
    full = run_training(copy.deepcopy(config), settings)
    partial_settings = replace(settings, output_dir=str(tmp_path / "resumed"))
    partial = run_training(copy.deepcopy(config), partial_settings, stop_after=3)
    if not condition_on_target:
        # A format-v1 checkpoint written before the optional target readout existed.
        legacy = read_checkpoint(partial)
        del legacy["config"]["action"]["condition_on_target"]
        torch.save(legacy, partial)
        old_model, _ = load_policy_model(partial)
        assert old_model.target_projection is None
    resumed = run_training(copy.deepcopy(config), partial_settings, resume=partial)
    a, b = read_checkpoint(full), read_checkpoint(resumed)
    assert a["trainer"]["step"] == b["trainer"]["step"] == 6
    for key in a["model"]:
        torch.testing.assert_close(a["model"][key], b["model"][key], rtol=0, atol=0, msg=key)
    for key in a["ema"]:
        torch.testing.assert_close(a["ema"][key], b["ema"][key], rtol=0, atol=0)
    with pytest.raises(ValueError, match="settings"):
        run_training(copy.deepcopy(config), replace(partial_settings, batch_size=2), resume=resumed)


def test_posttraining_from_ema_matches_exported_policy_and_resumes_without_source(
    config, dataset, tmp_path
):
    base = TrainingConfig(
        manifest=str(dataset.manifest),
        output_dir=str(tmp_path / "base"),
        max_steps=4,
        batch_size=2,
        warmup_steps=1,
        ema_decay=0.8,
        seed=17,
    )
    source = run_training(config, base)
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    deployed, stats = load_policy_model(source)
    saved = read_checkpoint(source)
    assert any(not torch.equal(saved["model"][k], v) for k, v in saved["ema"].items())
    exported = tmp_path / "export.pt"
    save_checkpoint(exported, deployed, stats=stats)

    target_data = make_demo_dataset(tmp_path / "target", episodes=4, length=4)
    new_dataset = EpisodeDataset(target_data, config.action.horizon, split="train")
    actions_path = new_dataset.episodes[0]["path"] / "actions.npy"
    np.save(actions_path, np.load(actions_path) + 0.5)
    assert fit_stats(new_dataset) != stats
    stage_config = copy.deepcopy(config)
    stage_config.graph.relation_loss_weight = 0.0
    stage = replace(
        base,
        manifest=str(target_data),
        output_dir=str(tmp_path / "stage"),
        max_steps=3,
        batch_size=3,
        seed=55,
    )
    stage_ckpt = run_training(stage_config, stage, init_from=source, stop_after=1)
    first = read_checkpoint(stage_ckpt)
    origin = {"checkpoint_sha256": digest, "step": 4, "weights": "ema"}
    assert first["trainer"]["init_from"] == origin
    assert first["trainer"]["step"] == first["scheduler"]["last_epoch"] == 1
    assert {v["step"].item() for v in first["optimizer"]["state"].values()} == {1}
    assert NormalizationStats(**first["normalization"]) == stats
    assert first["trainer"]["manifest_sha256"] != saved["trainer"]["manifest_sha256"]
    with pytest.raises(ValueError, match="unused output"):
        run_training(stage_config, stage, init_from=source)
    source.unlink()
    resumed = read_checkpoint(run_training(stage_config, stage, resume=stage_ckpt))
    assert resumed["trainer"]["init_from"] == origin
    assert resumed["trainer"]["step"] == 3
    # An inference-only export contains the deployed weights and no optimizer, EMA or RNG.
    full = read_checkpoint(
        run_training(
            stage_config,
            replace(stage, output_dir=str(tmp_path / "export-stage")),
            init_from=exported,
        )
    )
    assert full["trainer"]["init_from"]["weights"] == "model"
    for group in ("model", "ema"):
        for key, value in full[group].items():
            torch.testing.assert_close(value, resumed[group][key], rtol=0, atol=0, msg=key)


def test_new_stage_checks_output_architecture_and_demo_dimensions(model, config, dataset, tmp_path):
    stats = fit_stats(dataset)
    source = tmp_path / "parent" / "latest.pt"
    save_checkpoint(source, model, stats=stats)
    stage = TrainingConfig(manifest=str(dataset.manifest), output_dir=str(tmp_path / "stage"))
    with pytest.raises(ValueError, match="either"):
        run_training(config, stage, init_from=source, resume=source)
    with pytest.raises(ValueError, match="separate"):
        run_training(config, replace(stage, output_dir=str(source.parent)), init_from=source)
    claimed = tmp_path / "claimed"
    claimed.mkdir()
    (claimed / "training_config.json").write_text("another stage")
    with pytest.raises(ValueError, match="unused output"):
        run_training(config, replace(stage, output_dir=str(claimed)), init_from=source)
    assert (claimed / "training_config.json").read_text() == "another stage"
    changed = copy.deepcopy(config)
    changed.action.horizon += 1
    with pytest.raises(ValueError, match="configuration mismatch"):
        run_training(changed, stage, init_from=source)
    changed_stats = replace(stats, action_mean=[10.0] * config.action.dim)
    changed_stats.save(tmp_path / "different.json")
    with pytest.raises(ValueError, match="normalization"):
        run_training(
            config, replace(stage, normalization=str(tmp_path / "different.json")), init_from=source
        )
    actions_path = dataset.episodes[-1]["path"] / "actions.npy"
    np.save(actions_path, np.load(actions_path)[:, :-1])
    with pytest.raises(ValueError, match="dimensions"):
        run_training(config, stage, init_from=source)
    assert not (tmp_path / "stage").exists()


def test_tiny_model_learns_fixed_flow_batch(model, batch):
    noise, time = torch.randn_like(batch["actions"]), torch.full((2,), 0.5)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=0.003)
    initial = float(
        model(**batch, noise=noise, time=time, mask_relations=False)["flow_loss"].detach()
    )
    for _ in range(35):
        loss = model(**batch, noise=noise, time=time, mask_relations=False)["flow_loss"]
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    final = float(
        model(**batch, noise=noise, time=time, mask_relations=False)["flow_loss"].detach()
    )
    assert final < initial * 0.2, (initial, final)


@pytest.mark.parametrize("annotation", [{"target_id": "tray"}, {"target_id": "old-id"}, {}])
def test_training_target_cannot_change_predictions_or_replan_a_chunk(model, dataset, annotation):
    policy = WISEPolicy(model, fit_stats(dataset))
    sample = dataset[0]
    obs = {k: sample[k] for k in ("images", "instruction", "state")}
    graph = sample["graph"]
    chunk = policy.predict(**obs, graph=graph, seed=5)
    np.testing.assert_array_equal(policy.act(**obs, graph=graph, seed=5), chunk[0])
    updated = {key: value for key, value in graph.items() if key != "target_id"} | annotation
    np.testing.assert_array_equal(policy.act(**obs, graph=updated, seed=19), chunk[1])
    np.testing.assert_array_equal(policy.predict(**obs, graph=updated, seed=5), chunk)
    assert graph["target_id"] == "cube"


def test_policy_reuses_queued_chunk_for_equivalent_numpy_and_json_graphs(model, dataset):
    policy = WISEPolicy(model, fit_stats(dataset))
    sample = dataset[0]
    obs = {key: sample[key] for key in ("images", "instruction", "state")}
    graph = sample["graph"]
    node = graph["nodes"][0]
    node["features"] = np.asarray(node["features"], dtype=np.float32)
    node["type"] = np.int64(node["type"])
    graph["edges"][0]["confidence"] = np.float32(0.75)
    native = json.loads(json.dumps(graph, default=lambda value: value.tolist()))
    chunk = policy.predict(**obs, graph=native, seed=5)
    np.testing.assert_array_equal(policy.predict(**obs, graph=graph, seed=5), chunk)
    np.testing.assert_array_equal(policy.act(**obs, graph=graph, seed=5), chunk[0])
    np.testing.assert_array_equal(policy.act(**obs, graph=native, seed=19), chunk[1])


def test_policy_and_evaluation(config, model, dataset, tmp_path):
    stats = fit_stats(dataset)
    policy = WISEPolicy(model, stats)
    sample = dataset[0]
    observation = {key: sample[key] for key in ("images", "instruction", "state", "graph")}
    chunk = policy.predict(**observation, seed=5)
    assert chunk.shape == (config.action.horizon, config.action.dim)
    np.testing.assert_array_equal(policy.act(**observation, seed=5), chunk[0])
    np.testing.assert_array_equal(policy.act(**observation, seed=5), chunk[1])
    observation["graph"] = copy.deepcopy(observation["graph"])
    observation["graph"]["edges"] = []
    new_chunk = policy.predict(**observation, seed=5)
    np.testing.assert_array_equal(policy.act(**observation, seed=5), new_chunk[0])
    policy.reset()
    assert len(policy.queue) == 0
    result = evaluate(model, dataset, stats, max_batches=1)
    assert result["task_success_rate"] is None
    assert result["paired_graph_effect_mse"] > 0
    assert result["normalized_action_mse"] >= 0
    json.dumps(result, allow_nan=False)
    with pytest.raises(ValueError, match="violates"):
        ActionBounds([0] * 7, [0] * 7).validate(chunk)


def test_multicamera_and_partial_graph_batch(config, samples):
    samples = copy.deepcopy(samples)
    samples[0]["images"]["wrist"] = samples[0]["images"]["front"]
    samples[1]["graph"] = {"nodes": [], "edges": []}
    batch = PolicyCollator(config)(samples)
    assert batch["vlm_inputs"]["view_mask"].tolist() == [[True, True], [True, False]]
    assert not batch["graph"].node_mask[1].any()
