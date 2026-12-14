"""Held-out imitation error and paired graph ablation; not task-success evaluation."""

import argparse
import json
import math
from itertools import islice
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .checkpoint import load_policy_model
from .data.dataset import EpisodeDataset, PolicyCollator, batch_to


@torch.inference_mode()
def evaluate(model, dataset, stats, *, batch_size=4, seed=42, max_batches=None, ablations=True):
    if max_batches is not None and max_batches < 1:
        raise ValueError("max_batches must be positive")
    training = model.training
    try:
        model.eval()
        return _evaluate(model, dataset, stats, batch_size, seed, max_batches, ablations)
    finally:
        model.train(training)


def _evaluate(model, dataset, stats, batch_size, seed, max_batches, ablations):
    device = next(model.parameters()).device
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        # DataLoader draws a worker base seed even with zero workers.
        generator=torch.Generator().manual_seed(seed),
        collate_fn=PolicyCollator(model.config, stats),
    )
    generator = torch.Generator(device=device).manual_seed(seed)
    totals = {
        "squared_error_normalized": 0.0,
        "absolute_error_physical": 0.0,
        "ablated_squared_error_normalized": 0.0,
        "graph_effect_squared": 0.0,
    }
    count, examples, correct, labeled = 0, 0, 0, 0
    metric_examples, metric_values = 0, 0
    metric_errors = dict.fromkeys(("full", "graph", "pose", "none"), 0.0)
    for batch in islice(loader, max_batches):
        batch = batch_to(batch, device)
        targets, valid = batch["actions"], batch["action_mask"]
        noise = torch.randn(targets.shape, device=device, generator=generator)
        context = model.encode(batch["vlm_inputs"], batch["graph"])
        inputs = dict(observation=context, state=batch["state"], noise=noise, action_mask=valid)
        predicted = model.sample_encoded(**inputs)
        totals["squared_error_normalized"] += float(((predicted - targets).square() * valid).sum())
        physical = stats.denormalize_action(predicted) - stats.denormalize_action(targets)
        totals["absolute_error_physical"] += float((physical.abs() * valid).sum())
        if ablations:
            ablated = model.sample_encoded(**inputs, conditioning="none")
            totals["ablated_squared_error_normalized"] += float(
                ((ablated - targets).square() * valid).sum()
            )
            totals["graph_effect_squared"] += float(((ablated - predicted).square() * valid).sum())
        if context.pose is not None:
            metric_examples += int(context.pose.valid.sum())
            if ablations:
                metric_mask = valid & context.pose.valid[:, None, None]
                metric_values += int(metric_mask.sum())
                predictions = {"full": predicted, "none": ablated}
                for mode in ("graph", "pose"):
                    predictions[mode] = model.sample_encoded(**inputs, conditioning=mode)
                for mode, estimate in predictions.items():
                    metric_errors[mode] += float(
                        ((estimate - targets).square() * metric_mask).sum()
                    )
        if not all(math.isfinite(x) for x in (*totals.values(), *metric_errors.values())):
            raise FloatingPointError("Non-finite action error during evaluation")
        has_target = batch["graph"].target.ne(-100)
        logits = context.target_logits[has_target]
        if not torch.isfinite(logits).all():
            raise FloatingPointError("Non-finite target logits during evaluation")
        correct += int((logits.argmax(-1) == batch["graph"].target[has_target]).sum())
        labeled += int(has_target.sum())
        count += int(valid.sum())
        examples += targets.shape[0]
    if count == 0:
        raise ValueError("No valid evaluation actions")
    result = {
        "examples": examples,
        "valid_action_values": count,
        "normalized_action_mse": totals["squared_error_normalized"] / count,
        "physical_action_mae": totals["absolute_error_physical"] / count,
        "target_accuracy": correct / labeled if labeled else None,
        "target_labeled_examples": labeled,
        "metric_goal_examples": metric_examples,
        "task_success_rate": None,
        "note": "Offline imitation metrics; physical MAE mixes configured action units. No rollout success measured.",
    }
    if ablations:
        result.update(
            ablated_graph_normalized_mse=totals["ablated_squared_error_normalized"] / count,
            paired_graph_effect_mse=totals["graph_effect_squared"] / count,
        )
        if metric_values:
            result["metric_goal_normalized_mse"] = {
                mode: total / metric_values for mode, total in metric_errors.items()
            }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--split", default="val")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-batches", type=int)
    parser.add_argument("--output")
    parser.add_argument("--no-ema", action="store_true")
    args = parser.parse_args()
    model, stats = load_policy_model(args.checkpoint, args.device, use_ema=not args.no_ema)
    data = EpisodeDataset(args.manifest, model.config.action.horizon, split=args.split)
    result = evaluate(model, data, stats, batch_size=args.batch_size, max_batches=args.max_batches)
    rendered = json.dumps(result, indent=2, allow_nan=False)
    print(rendered)
    if args.output:
        Path(args.output).write_text(rendered + "\n")


if __name__ == "__main__":
    main()
