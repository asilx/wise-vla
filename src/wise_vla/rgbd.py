"""Sparse object pose measurements from registered pinhole depth images."""

import math

import numpy as np
import torch

from .geometry import checked_pose, rotate
from .tracking import fit_visual_pose


def _unique_rows(rows):
    _, index, count = torch.unique(rows, dim=0, return_inverse=True, return_counts=True)
    return count[index] == 1


@torch.no_grad()
def fit_rgbd_pose(
    object_points,
    pixels,
    depth,
    *,
    intrinsics,
    base_from_camera,
    depth_scale=1.0,
    max_rms_m=0.005,
    robust=True,
):
    """Estimate a base-frame xyz+xyzw pose, or None if the tracks are unreliable.

    Match [N,3] object landmarks in metres to [N,2] rectified (u,v) pixels.
    Depth is a registered [H,W] array of optical-axis distances. Supply
    (fx,fy,cx,cy) in pixels and depth_scale in metres per stored unit.
    Sample depth at the nearest pixel while keeping subpixel viewing rays.
    See fit_visual_pose for the consensus and all-point acceptance rules.
    """
    camera = checked_pose(base_from_camera, "base_from_camera").double()
    k = torch.as_tensor(intrinsics, dtype=torch.float64, device="cpu")
    if k.shape != (4,) or not k.isfinite().all() or (k[:2] <= 0).any():
        raise ValueError("Expected finite (fx, fy, cx, cy) with positive focal lengths")
    if not math.isfinite(depth_scale) or depth_scale <= 0:
        raise ValueError("depth_scale must be finite and positive")
    image = depth.detach().cpu().numpy() if isinstance(depth, torch.Tensor) else np.asarray(depth)
    if image.ndim != 2 or not image.size or image.dtype.kind not in "iuf":
        raise ValueError("Expected a nonempty numeric [H,W] depth image")
    points = torch.as_tensor(object_points, dtype=torch.float64, device="cpu")
    uv = torch.as_tensor(pixels, dtype=torch.float64, device="cpu")
    if points.shape == (0,):
        points = points.reshape(0, 3)
    if uv.shape == (0,):
        uv = uv.reshape(0, 2)
    if points.ndim != 2 or points.shape[1] != 3 or uv.shape != (len(points), 2):
        raise ValueError("Expected corresponding [N,3] object points and [N,2] pixels")
    if not points.isfinite().all():
        raise ValueError("Object points must be finite")

    height, width = image.shape
    nearest = (uv + 0.5).floor()
    inside = (uv >= 0).all(1) & (nearest[:, 0] < width) & (nearest[:, 1] < height)
    ij = nearest[inside].long()
    # Gather before casting so a uint16 frame needs only one float per match.
    u, v = ij.numpy().T
    z = torch.from_numpy(image[v, u].astype(np.float64, copy=False)) * depth_scale
    valid = z.isfinite() & (z > 0)
    points, uv, z = points[inside][valid], uv[inside][valid], z[valid]
    # Conflicting assignments to one landmark or one depth sample cannot vote twice.
    keep = _unique_rows(points) & _unique_rows(ij[valid])
    xyz = torch.cat(((uv - k[2:]) / k[:2] * z[:, None], z[:, None]), dim=1)
    base = rotate(camera[3:].expand(len(xyz), -1), xyz) + camera[:3]
    return fit_visual_pose(points[keep], base[keep], max_rms_m=max_rms_m, robust=robust)
