"""Object tracking from external measurements and gripper kinematics."""

import math

import numpy as np
import torch

from .geometry import checked_pose, compose, inverse, rotate


@torch.no_grad()
def fit_visual_pose(object_points, base_points, *, max_rms_m=0.005):
    """Fit a rigid pose from matched, depth-lifted 3D points in metres.

    Points must be in correspondence and outliers removed by the caller.
    Return None for insufficient, degenerate or inconsistent tracks so the
    caller can fall back to kinematics. Uses Horn's unit-quaternion fit.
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
    ca, cb = a.mean(0), b.mean(0)
    covariance = (a - ca).T @ (b - cb)
    skew = covariance - covariance.T
    z = torch.stack((skew[1, 2], skew[2, 0], skew[0, 1]))
    # The dominant eigenvector is a proper rotation in xyzw order.
    trace = covariance.trace()
    k = a.new_empty(4, 4)
    k[:3, :3] = covariance + covariance.T - torch.eye(3, dtype=a.dtype) * trace
    k[:3, 3], k[3, :3], k[3, 3] = z, z, trace
    values, vectors = torch.linalg.eigh(k)
    if values[-1] - values[-2] <= 1e-6 * values[-1]:
        return None
    q = vectors[:, -1]
    q = torch.where(q[3] < 0, -q, q)
    p = cb - rotate(q, ca)
    rms = (rotate(q.expand(len(a), -1), a) + p - b).square().sum(1).mean().sqrt()
    return torch.cat((p, q)).tolist() if rms <= max_rms_m else None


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
