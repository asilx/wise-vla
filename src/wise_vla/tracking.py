"""Object tracking from external measurements and gripper kinematics."""

import math
import random
from itertools import combinations

import numpy as np
import torch

from .geometry import checked_pose, compose, inverse, rotate


def _horn(a, b):
    """Solve one or a batch of rigid fits, with points along axis -2."""
    ca, cb = a.mean(-2), b.mean(-2)
    covariance = (a - ca.unsqueeze(-2)).mT @ (b - cb.unsqueeze(-2))
    skew = covariance - covariance.mT
    z = torch.stack((skew[..., 1, 2], skew[..., 2, 0], skew[..., 0, 1]), dim=-1)
    # The dominant eigenvector is a proper rotation in xyzw order.
    trace = covariance.diagonal(dim1=-2, dim2=-1).sum(-1)
    k = a.new_empty(*a.shape[:-2], 4, 4)
    identity = torch.eye(3, dtype=a.dtype, device=a.device)
    k[..., :3, :3] = covariance + covariance.mT - identity * trace[..., None, None]
    k[..., :3, 3], k[..., 3, :3], k[..., 3, 3] = z, z, trace
    values, vectors = torch.linalg.eigh(k)
    valid = values[..., -1] - values[..., -2] > 1e-6 * values[..., -1]
    q = vectors[..., :, -1]
    q = torch.where(q[..., 3:] < 0, -q, q)
    return cb - rotate(q, ca), q, valid


def _consensus(a, b, radius):
    """Score nondegenerate triples by support, breaking ties by inlier error."""
    indices = range(len(a))
    trials = 96
    if math.comb(len(a), 3) <= trials:
        triples = list(combinations(indices, 3))
    else:
        # Bound work for larger track sets without advancing training or policy RNGs.
        rng = random.Random(0)
        triples = [rng.sample(indices, 3) for _ in range(trials)]
    samples = torch.tensor(triples, device=a.device)
    p, q, valid = _horn(a[samples], b[samples])
    residual = rotate(q[:, None], a[None]) + p[:, None] - b
    squared = residual.square().sum(-1)
    inliers = valid[:, None] & (squared <= radius**2)
    support = inliers.sum(-1)
    cost = squared.masked_fill(~inliers, 0).sum(-1)
    best = cost.masked_fill(support != support.max(), torch.inf).argmin()
    return inliers[best]


@torch.no_grad()
def fit_visual_pose(object_points, base_points, *, max_rms_m=0.005, robust=False):
    """Fit a rigid pose from matched, depth-lifted 3D points in metres.

    By default, apply Horn's fit and the RMS limit to all correspondences.
    With robust=True, use the same limit as a per-point inlier radius and
    require at least four inliers and a strict majority after refitting.
    Return None for insufficient, degenerate or inconsistent measurements.
    """
    if not math.isfinite(max_rms_m) or max_rms_m <= 0:
        raise ValueError("max_rms_m must be finite and positive")
    a = torch.as_tensor(object_points, dtype=torch.float64, device="cpu")
    b = torch.as_tensor(base_points, dtype=torch.float64, device="cpu")
    # An empty list of matches and an empty [0,3] array denote the same measurement.
    if a.shape in ((0,), (0, 3)) and b.shape in ((0,), (0, 3)):
        return None
    if a.ndim != 2 or a.shape != b.shape or a.shape[1] != 3:
        raise ValueError("Expected corresponding [N,3] point sets")
    if not a.isfinite().all() or not b.isfinite().all():
        raise ValueError("Point tracks must be finite")
    if len(a) < 3:
        return None
    if robust:
        required = max(4, len(a) // 2 + 1)
        if len(a) < required:
            return None
        mask = _consensus(a, b, max_rms_m)
        if mask.sum() < required:
            return None
        a, b = a[mask], b[mask]
    p, q, valid = _horn(a, b)
    if not valid:
        return None
    squared = (rotate(q.expand(len(a), -1), a) + p - b).square().sum(1)
    if robust:
        accepted = (squared <= max_rms_m**2).sum() >= required
    else:
        accepted = squared.mean().sqrt() <= max_rms_m
    return torch.cat((p, q)).tolist() if accepted else None


class ObjectPoseTracker:
    """Bridge brief visual dropouts only while measured contact is continuous.

    Visual measurements correct slip and re-establish the hand-to-object transform.
    One instance per object and episode. Input poses are external, synchronized base-frame
    measurements. No contact, no hand pose, or an expired visual estimate breaks the chain.
    """

    def __init__(self, max_occlusion=0.5):
        max_occlusion = float(max_occlusion)
        if not math.isfinite(max_occlusion) or max_occlusion <= 0:
            raise ValueError("max_occlusion must be finite and positive")
        self.max_occlusion = max_occlusion
        self.reset()

    def reset(self):
        self._attachment = None
        self._last_seen = self._timestamp = -math.inf
        self.source = None

    def update(self, *, timestamp, holding: bool, visual_pose=None, hand_pose=None):
        timestamp = float(timestamp)
        if not math.isfinite(timestamp) or timestamp < self._timestamp:
            raise ValueError("Tracker requires finite, ordered timestamps")
        if isinstance(holding, (np.bool_, np.ndarray, torch.Tensor)) and holding.ndim == 0:
            holding = holding.item()
        if not isinstance(holding, bool):
            raise ValueError("holding must be measured boolean contact")
        visual = None if visual_pose is None else checked_pose(visual_pose, "visual_pose")
        hand = None if hand_pose is None else checked_pose(hand_pose, "hand_pose")
        self._timestamp = timestamp
        if not holding or hand is None or timestamp - self._last_seen > self.max_occlusion:
            self._attachment = None
        if visual is not None:
            self._last_seen = timestamp
            if holding and hand is not None:
                self._attachment = compose(inverse(hand), visual)
            self.source = "visual"
            return visual.tolist()
        if self._attachment is not None:
            self.source = "kinematic"
            return compose(hand, self._attachment).tolist()
        self.source = None
        return None
