"""Rigid transforms [x, y, z, qx, qy, qz, qw]. Rotations act on column vectors."""

import torch
from torch import Tensor
from torch.nn import functional as F

IDENTITY = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)


def checked_pose(value, name: str) -> Tensor:
    """Validate one external pose (metres, xyzw) and normalize its quaternion."""
    try:
        t = torch.as_tensor(value, dtype=torch.float32, device="cpu")
    except (TypeError, ValueError, RuntimeError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite xyz+xyzw pose") from exc
    if t.shape != (7,) or not t.isfinite().all():
        raise ValueError(f"{name} must be a finite xyz+xyzw pose")
    norm = t[3:].norm()
    if not norm.isfinite() or norm < 1e-8:
        raise ValueError(f"{name} needs a nonzero quaternion")
    return torch.cat((t[:3], t[3:] / norm))


def conjugate(q: Tensor) -> Tensor:
    return torch.cat((-q[..., :3], q[..., 3:]), dim=-1)


def multiply(a: Tensor, b: Tensor) -> Tensor:
    """Hamilton product of unit quaternions, R(result) = R(a) R(b)."""
    x, s = a[..., :3], a[..., 3:]
    y, t = b[..., :3], b[..., 3:]
    v = s * y + t * x + torch.linalg.cross(x, y)
    w = s * t - (x * y).sum(-1, keepdim=True)
    return F.normalize(torch.cat((v, w), dim=-1), dim=-1)


def rotate(q: Tensor, v: Tensor) -> Tensor:
    x = q[..., :3]
    u = 2 * torch.linalg.cross(x, v)
    return v + q[..., 3:] * u + torch.linalg.cross(x, u)


def compose(a: Tensor, b: Tensor) -> Tensor:
    position = a[..., :3] + rotate(a[..., 3:], b[..., :3])
    return torch.cat((position, multiply(a[..., 3:], b[..., 3:])), dim=-1)


def inverse(pose: Tensor) -> Tensor:
    q = conjugate(pose[..., 3:])
    return torch.cat((rotate(q, -pose[..., :3]), q), dim=-1)


def centered_rotation(q: Tensor) -> Tensor:
    """Stack columns 1 and 2 of R(q) - I. Invariant to the sign of q."""
    x, y, z, w = q.unbind(-1)
    return 2 * torch.stack(
        (
            -y * y - z * z,
            x * y + w * z,
            x * z - w * y,
            x * y - w * z,
            -x * x - z * z,
            y * z + w * x,
        ),
        dim=-1,
    )


def displacement_goal(
    object_id, start_pose, translation, quaternion=None, *, observer_pose=IDENTITY
):
    """Freeze a displacement from the start, along/about observer axes, as a base-frame goal."""
    start = checked_pose(start_pose, "start_pose")
    obs = checked_pose(observer_pose, "observer_pose")
    delta = pose_from_parts(translation, quaternion)
    goal = {
        "object_id": object_id,
        "position": (start[:3] + rotate(obs[3:], delta[:3])).tolist(),
        "observer_pose": obs.tolist(),
    }
    if quaternion is not None:
        base_rotation = multiply(multiply(obs[3:], delta[3:]), conjugate(obs[3:]))
        goal["quaternion"] = multiply(base_rotation, start[3:]).tolist()
    return goal


def pose_from_parts(position, quaternion=None):
    quat = IDENTITY[3:] if quaternion is None else quaternion
    try:
        if len(position) != 3 or len(quat) != 4:
            raise ValueError("Expected position(3) and quaternion(4)")
        return checked_pose([*position, *quat], "metric_goal")
    except TypeError as exc:
        raise ValueError("Expected position(3) and quaternion(4)") from exc
