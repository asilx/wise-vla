"""Atomic resumable checkpoints; frozen pretrained weights are referenced, not copied."""

import hashlib
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from .config import WISEConfig
from .data.normalization import NormalizationStats
from .model import WISEVLA


class EMA:
    def __init__(self, model, decay=0.999):
        if not 0 <= decay < 1:
            raise ValueError("EMA decay must be in [0,1)")
        self.decay = decay
        self.shadow = {
            n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad
        }

    @torch.no_grad()
    def update(self, model):
        for name, parameter in model.named_parameters():
            if name in self.shadow:
                self.shadow[name].lerp_(parameter.detach(), 1 - self.decay)

    @contextmanager
    def apply(self, model):
        parameters = dict(model.named_parameters())
        original = {name: parameters[name].detach().clone() for name in self.shadow}
        try:
            with torch.no_grad():
                for name, value in self.shadow.items():
                    parameters[name].copy_(value)
            yield
        finally:
            with torch.no_grad():
                for name, value in original.items():
                    parameters[name].copy_(value)


@torch.no_grad()
def load_ema(parameters, shadow):
    """Validate all EMA tensors before copying them into a model or a resumed trainer."""
    if not isinstance(shadow, dict) or shadow.keys() != parameters.keys():
        raise ValueError("EMA parameter set mismatch")
    for name, value in shadow.items():
        if not isinstance(value, torch.Tensor) or value.shape != parameters[name].shape:
            raise ValueError(f"EMA shape mismatch for {name}")
    for name, value in shadow.items():
        parameters[name].copy_(value)


def save_checkpoint(
    path,
    model,
    *,
    stats,
    optimizer=None,
    scheduler=None,
    ema=None,
    trainer_state=None,
    rng_states=None,
):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    skip_backbone = model.config.vlm.frozen and model.config.vlm.backend != "tiny"
    model_state = {
        name: value.detach().cpu()
        for name, value in model.state_dict().items()
        if not (skip_backbone and name.startswith("backbone."))
    }
    payload = {
        "format_version": 1,
        "config": model.config.to_dict(),
        "model": model_state,
        "excluded_frozen_backbone": skip_backbone,
        "normalization": asdict(stats),
        "torch_version": str(torch.__version__),
        "optimizer": None if optimizer is None else optimizer.state_dict(),
        "scheduler": None if scheduler is None else scheduler.state_dict(),
        "ema": None if ema is None else {k: v.detach().cpu() for k, v in ema.shadow.items()},
        "ema_decay": None if ema is None else ema.decay,
        "trainer": trainer_state or {},
        "rng_states": rng_states,
    }
    with TemporaryDirectory(dir=path.parent, prefix=".wise-checkpoint-") as staging:
        # PyTorch includes the basename in the archive, so only the directory varies per writer.
        temporary = Path(staging) / (path.name + ".tmp")
        torch.save(payload, temporary)
        temporary.replace(path)


def read_checkpoint(path):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload.get("format_version") != 1:
        raise ValueError("Unsupported checkpoint version")
    return payload


def checkpoint_sha256(stream):
    """Hash the entire open checkpoint and rewind the same file for loading."""
    stream.seek(0)
    digest = hashlib.sha256()
    try:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    finally:
        stream.seek(0)
    return digest.hexdigest()


def checkpoint_config(payload):
    # A missing key in an archived v1 payload must not enable untrained heads.
    saved = payload["config"]
    return WISEConfig(**{**saved, "action": {"condition_on_pose": False, **saved["action"]}})


def check_model_config(config, payload, *, new_stage=False):
    saved = checkpoint_config(payload)
    upgrade = new_stage and config.action.condition_on_pose and not saved.action.condition_on_pose
    if upgrade:
        saved.action.condition_on_pose = True
        saved.action.pose_scale = config.action.pose_scale
    if new_stage:
        # A new dataset may have different graph supervision coverage.
        saved.graph.relation_loss_weight = config.graph.relation_loss_weight
        saved.graph.target_loss_weight = config.graph.target_loss_weight
        saved.graph.goal_loss_weight = config.graph.goal_loss_weight
        saved.graph.relation_mask_probability = config.graph.relation_mask_probability
    if config != saved:
        raise ValueError("Checkpoint/model configuration mismatch")
    return upgrade


def restore_weights(model, payload, *, use_ema=False, new_stage=False):
    upgrade = check_model_config(model.config, payload, new_stage=new_stage)
    added = {
        name
        for name in model.state_dict()
        if upgrade and name.startswith(("pose_encoder.", "goal_head."))
    }
    incompat = model.load_state_dict(payload["model"], strict=False)
    allowed_missing = {name for name in model.state_dict() if name.startswith("backbone.")}
    missing = set(incompat.missing_keys)
    expected = added | (allowed_missing if payload["excluded_frozen_backbone"] else set())
    if incompat.unexpected_keys or missing != expected:
        raise ValueError(f"Incompatible checkpoint keys: {incompat}")
    if use_ema and payload["ema"] is not None:
        parameters = {
            name: parameter
            for name, parameter in model.named_parameters()
            if parameter.requires_grad and name not in added
        }
        load_ema(parameters, payload["ema"])


def load_policy_model(path, device="cpu", *, use_ema=True):
    payload = read_checkpoint(path)
    model = WISEVLA(checkpoint_config(payload)).to(device)
    restore_weights(model, payload, use_ema=use_ema)
    return model.eval(), NormalizationStats(**payload["normalization"])
