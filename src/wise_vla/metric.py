"""Resolve command-time goal literals against the *observed* graph at each replan."""

from dataclasses import dataclass, fields

import torch
from torch import Tensor

from .geometry import (
    IDENTITY,
    centered_rotation,
    checked_pose,
    compose,
    conjugate,
    inverse,
    multiply,
    pose_from_parts,
)


def pose_mask(graph) -> Tensor:
    """Nodes with usable xyz+xyzw and, for the standard schema, positive fresh evidence."""
    if graph.features.shape[-1] < 7:
        raise ValueError("Metric goals require node features starting with xyz+xyzw")
    norm = graph.features[..., 3:7].norm(dim=-1)
    mask = graph.node_mask & norm.isfinite() & (norm >= 1e-8)
    if graph.features.shape[-1] == 16:
        confidence, age = graph.features[..., 10], graph.features[..., 11]
        mask = mask & (confidence > 0) & (confidence <= 1) & (age >= 0) & (age <= 1)
    return mask


@dataclass
class PoseFeatures:
    current: Tensor  # B,9 in observer frame
    residual: Tensor  # B,9 in robot base frame
    valid: Tensor  # B, also false when a required edge is hidden for reconstruction
    roles: Tensor  # B,2 subject and anchor indices, -100 for unsupervised roles


@dataclass
class MetricGoalBatch:
    subject: Tensor  # -1 for samples without a command
    anchor: Tensor  # -1 for base frame or a relation-bound anchor
    relation: Tensor  # -1 for direct commands
    pose: Tensor  # B,7 base-frame goal or anchor-local offset
    orient: Tensor  # B, whether orientation is constrained
    observer: Tensor  # B,7 base-from-observer transform

    def to(self, device):
        return MetricGoalBatch(**{f.name: getattr(self, f.name).to(device) for f in fields(self)})

    @classmethod
    def parse(cls, snapshots, graph, relation_ids):
        commands = [snapshot.get("metric_goal") for snapshot in snapshots]
        if all(cmd is None for cmd in commands):
            return None
        b = len(commands)
        identity = torch.tensor(IDENTITY).repeat(b, 1)
        goal = cls(
            torch.full((b,), -1),
            torch.full((b,), -1),
            torch.full((b,), -1),
            identity.clone(),
            torch.zeros(b, dtype=torch.bool),
            identity,
        )
        keys = {"object_id", "anchor_id", "relation", "position", "quaternion", "observer_pose"}
        for i, cmd in enumerate(commands):
            if cmd is None:
                continue
            if not isinstance(cmd, dict) or set(cmd) - keys or "object_id" not in cmd:
                raise ValueError("Invalid metric_goal fields or missing object_id")
            if "anchor_id" in cmd and "relation" in cmd:
                raise ValueError("Choose either anchor_id or relation for the metric goal")
            if not {"anchor_id", "relation", "position"} & cmd.keys():
                raise ValueError("A base-frame metric_goal needs position")
            for key, slot in (("object_id", goal.subject), ("anchor_id", goal.anchor)):
                if key in cmd:
                    uid = cmd[key]
                    if not isinstance(uid, str) or not uid or uid not in graph.node_ids[i]:
                        raise ValueError(f"metric_goal {key} must name a visible node")
                    slot[i] = graph.node_ids[i].index(uid)
            if "relation" in cmd:
                name = cmd["relation"]
                if not isinstance(name, str) or name not in relation_ids:
                    raise ValueError("Unknown metric_goal relation")
                goal.relation[i] = relation_ids[name]
            goal.pose[i] = pose_from_parts(cmd.get("position", IDENTITY[:3]), cmd.get("quaternion"))
            goal.orient[i] = cmd.get("quaternion") is not None
            if "observer_pose" in cmd:
                goal.observer[i] = checked_pose(cmd["observer_pose"], "observer_pose")
        _, valid = goal.resolve(graph)
        if ((goal.subject >= 0) & ~valid).any():
            raise ValueError(
                "Unresolved metric_goal: need fresh poses with nonzero quaternions "
                "and a unique, distinct anchor for anchored goals"
            )
        return goal

    def resolve(self, graph) -> tuple[Tensor, Tensor]:
        # Resolve relation commands from the current edge tensor. A randomly hidden
        # training relation cannot be reconstructed from a cached goal or role label.
        row = torch.arange(len(self.subject), device=self.subject.device)
        source = self.subject.clamp_min(0)
        outgoing = graph.edges[row, source, :, self.relation.clamp_min(0)]
        linked = self.relation >= 0
        anchor = torch.where(linked, outgoing.argmax(-1), self.anchor)
        visible = pose_mask(graph)
        valid = (self.subject >= 0) & visible[row, source]
        valid &= ~linked | (outgoing.gt(0).sum(-1) == 1)
        valid &= (anchor < 0) | ((source != anchor) & visible[row, anchor.clamp_min(0)])
        return anchor, valid

    def features(self, graph, scale: float) -> PoseFeatures:
        anchor, valid = self.resolve(graph)
        row = torch.arange(len(anchor), device=anchor.device)

        def pose(index):
            raw = graph.features[row, index.clamp_min(0), :7].float()
            raw = torch.where((valid & (index >= 0))[:, None], raw, raw.new_tensor(IDENTITY))
            return torch.cat((raw[:, :3], torch.nn.functional.normalize(raw[:, 3:], dim=-1)), -1)

        current = pose(self.subject)
        goal = compose(pose(anchor), self.pose)
        observed = compose(inverse(self.observer), current)
        residual_rot = centered_rotation(multiply(goal[:, 3:], conjugate(current[:, 3:])))
        q = torch.cat((observed[:, :3] / scale, centered_rotation(observed[:, 3:])), dim=-1)
        g = torch.cat(
            ((goal[:, :3] - current[:, :3]) / scale, residual_rot * self.orient[:, None]), -1
        )
        roles = torch.stack((self.subject, anchor), dim=-1)
        return PoseFeatures(
            q.masked_fill(~valid[:, None], 0),
            g.masked_fill(~valid[:, None], 0),
            valid,
            roles.masked_fill(~valid[:, None] | (roles < 0), -100),
        )
