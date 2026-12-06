"""Graph-conditioned role prediction and continuous object-pose conditioning."""

import torch
from torch import nn

from ..metric import PoseFeatures


class GoalPoseHead(nn.Module):
    """Score subject and reference roles on VLM-conditioned graph nodes.

    Selecting discrete roles keeps stated distances and rotations exact. The
    metric transform itself is composed analytically by MetricGoalBatch.
    """

    def __init__(self, dim):
        super().__init__()
        self.readout = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, 2))

    def forward(self, nodes, mask):
        logits = self.readout(nodes[:, 1:]).transpose(1, 2).float()
        return logits.masked_fill(~mask[:, None, 1:], torch.finfo(logits.dtype).min)


class GoalPoseEncoder(nn.Module):
    """Two distinct attention tokens and a residual update to flow-time modulation."""

    def __init__(self, dim):
        super().__init__()

        def project():
            return nn.Sequential(nn.Linear(9, dim), nn.SiLU(), nn.Linear(dim, dim))

        self.current = project()
        self.residual = project()
        self.modulation = project()

    def forward(self, pose: PoseFeatures):
        dtype = self.current[0].weight.dtype
        q, g = pose.current.to(dtype), pose.residual.to(dtype)
        tokens = torch.stack((self.current(q), self.residual(g)), dim=1)
        mask = pose.valid[:, None].expand(-1, 2)
        update = self.modulation(g).masked_fill(~pose.valid[:, None], 0)
        return tokens.masked_fill(~mask[..., None], 0), update
