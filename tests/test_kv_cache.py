from collections import Counter
from contextlib import ExitStack

import numpy as np
import pytest
import torch

from wise_vla.checkpoint import save_checkpoint
from wise_vla.data.dataset import PolicyCollator
from wise_vla.data.normalization import NormalizationStats
from wise_vla.model import WISEVLA
from wise_vla.policy import WISEPolicy


@pytest.mark.parametrize("solver", ["euler", "heun"])
@pytest.mark.parametrize("amp", [False, True])
@torch.no_grad()
def test_cached_solver_matches_reference_with_mixed_masks(config, samples, solver, amp):
    config.action.condition_on_target = True
    model = WISEVLA(config).eval()
    samples[0]["images"]["wrist"] = samples[0]["images"]["front"]
    samples[0]["graph"]["metric_goal"] = {"object_id": "cube", "relation": "near"}
    samples[1]["instruction"] = "Move."
    samples[1]["graph"] = {"nodes": [], "edges": []}
    batch = PolicyCollator(config)(samples)
    mask = batch["action_mask"]
    mask[0, -2:] = False
    mask[1, :, 1] = False
    noise = torch.randn_like(batch["actions"])
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=amp):
        observation = model.encode(batch["vlm_inputs"], batch["graph"])
        for mode in ("full", "graph", "pose", "none"):
            inputs = dict(
                observation=observation,
                state=batch["state"],
                solver=solver,
                conditioning=mode,
                noise=noise,
                action_mask=mask,
            )
            reference = model.sample_encoded(**inputs, use_kv_cache=False)
            cached = model.sample_encoded(**inputs)
            torch.testing.assert_close(cached, reference, atol=0, rtol=0)
            assert cached[~mask].count_nonzero() == 0


@pytest.mark.parametrize("solver, steps, calls", [("heun", 3, 6), ("heun", 1, 2), ("euler", 3, 3)])
def test_only_fixed_keys_and_values_are_reused_per_solve(model, batch, solver, steps, calls):
    model.eval()
    counts = Counter()

    def count(module, inputs, output):
        counts[module] += 1

    dynamic, fixed = [], []
    for block in model.action_expert.blocks:
        dynamic.extend([block.self_attn.q, block.self_attn.k, block.self_attn.v])
        for attention in (block.vlm_attn, block.graph_attn):
            dynamic.append(attention.q)
            fixed.extend([attention.k, attention.k_norm, attention.v])
    inputs = {key: batch[key] for key in ("vlm_inputs", "graph", "state")}
    noise = torch.randn_like(batch["actions"])
    with ExitStack() as stack:
        for layer in dynamic + fixed:
            stack.enter_context(layer.register_forward_hook(count))
        for use_cache in (True, True, False):
            counts.clear()
            model.sample_actions(
                **inputs, noise=noise, solver=solver, steps=steps, use_kv_cache=use_cache
            )
            assert all(counts[layer] == calls for layer in dynamic)
            assert all(counts[layer] == (1 if use_cache else calls) for layer in fixed)


def test_training_and_single_euler_evaluation_skip_cache(model, batch, monkeypatch):
    def unexpected_cache(*args):
        pytest.fail("A single field evaluation has no reusable projections")

    monkeypatch.setattr(model.action_expert, "project_kv", unexpected_cache)
    model.train()
    model(**batch, mask_relations=False)["flow_loss"].backward()
    for block in model.action_expert.blocks:
        for attention in (block.vlm_attn, block.graph_attn):
            for layer in (attention.k, attention.v):
                assert layer.weight.grad.abs().sum() > 0
    model.eval()
    model.sample_actions(
        batch["vlm_inputs"], batch["graph"], batch["state"], solver="euler", steps=1
    )


def test_policy_rebuilds_projections_after_a_changed_goal(tmp_path, model, samples, monkeypatch):
    path = tmp_path / "model.pt"
    stats = NormalizationStats([0.0] * 7, [1.0] * 7, [0.0] * 7, [1.0] * 7)
    save_checkpoint(path, model, stats=stats)
    policy = WISEPolicy.from_checkpoint(path)
    reference = WISEPolicy.from_checkpoint(path, use_kv_cache=False)

    def unexpected_cache(*args):
        pytest.fail("The policy requested uncached sampling")

    monkeypatch.setattr(reference.model.action_expert, "project_kv", unexpected_cache)
    obs = {key: samples[0][key] for key in ("images", "instruction", "state", "graph")}
    obs["graph"]["metric_goal"] = {"object_id": "cube", "anchor_id": "tray"}
    initial = policy.act(**obs, seed=42)
    obs["graph"]["metric_goal"]["position"] = [0, 0, 0.1]
    revised = policy.act(**obs, seed=42)
    assert not np.allclose(initial, revised)
    np.testing.assert_array_equal(revised, reference.predict(**obs, seed=42)[0])
