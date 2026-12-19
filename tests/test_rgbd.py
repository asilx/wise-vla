import random

import numpy as np
import pytest
import torch

from wise_vla import fit_rgbd_pose, fit_visual_pose
from wise_vla.geometry import IDENTITY

# Independent pinhole fixture. At z=0.5 m the two focal lengths give
# 2 and 4 pixels per centimetre along the camera x and y axes.
CALIBRATION = dict(
    intrinsics=(100, 200, 15, 12),
    base_from_camera=(0.3, -0.1, 0.2, 0, 0, 1, 1),
    depth_scale=0.001,
)
POINTS = np.array([[0, 0, 0], [0.04, 0, 0], [0, 0.03, 0], [-0.03, -0.02, 0], [0.01, 0.02, 0]])
PIXELS = np.array([[15.25, 12], [23.25, 12], [15.25, 24], [9.25, 4], [17.25, 20]])
EXPECTED = [0.3, -0.09875, 0.7, 0, 0, np.sqrt(0.5), np.sqrt(0.5)]


def test_rgbd_preserves_subpixel_rays_and_transforms_into_robot_base():
    depth = np.zeros((28, 30), dtype=np.uint16)
    u, v = PIXELS.astype(int).T
    depth[v, u] = 500
    pose = fit_rgbd_pose(POINTS, PIXELS, depth, **CALIBRATION)
    np.testing.assert_allclose(pose, EXPECTED, atol=1e-6)
    metres = torch.tensor(depth * 0.001)
    pose = fit_rgbd_pose(
        POINTS, PIXELS, metres, intrinsics=(100, 200, 15, 12), base_from_camera=IDENTITY
    )
    np.testing.assert_allclose(pose, [0.00125, 0, 0.5, 0, 0, 0, 1], atol=1e-6)


def test_missing_samples_preserve_the_remaining_correspondences():
    depth = np.full((28, 30), 500.0)
    depth[12, 23] = 0  # Remove an interior row of the match list.
    depth[0, :3] = [-1, np.inf, np.nan]
    invalid = [[0, 0], [1, 0], [2, 0], [-1, 5], [30, 7], [5, 27.8], [np.nan, 3], [0, np.inf]]
    extra = np.arange(3 * len(invalid)).reshape(-1, 3)
    points = np.vstack((POINTS, extra))
    pixels = np.vstack((PIXELS, invalid))
    pose = fit_rgbd_pose(points, pixels, depth, **CALIBRATION)
    np.testing.assert_allclose(pose, EXPECTED, atol=1e-6)
    depth[24, 15] = np.nan
    assert fit_rgbd_pose(points, pixels, depth, **CALIBRATION) is None
    assert fit_rgbd_pose([], [], depth, **CALIBRATION) is None
    assert fit_rgbd_pose(POINTS, PIXELS, np.zeros_like(depth), **CALIBRATION) is None


def test_depth_outlier_is_rejected_before_refitting():
    depth = np.full((28, 30), 500.0)
    depth[12, 15] = 650
    assert fit_rgbd_pose(POINTS, PIXELS, depth, **CALIBRATION, robust=False) is None
    pose = fit_rgbd_pose(POINTS, PIXELS, depth, **CALIBRATION)
    np.testing.assert_allclose(pose, EXPECTED, atol=1e-6)


def test_conflicting_matches_do_not_supply_independent_votes():
    depth = np.full((28, 30), 500.0)
    pixels = PIXELS.copy()
    pixels[0] = pixels[1] + 0.1
    assert fit_rgbd_pose(POINTS, pixels, depth, **CALIBRATION) is None
    points = POINTS.copy()
    points[0] = points[1]
    assert fit_rgbd_pose(points, PIXELS, depth, **CALIBRATION) is None


def test_consensus_rejects_collinear_and_evenly_split_tracks():
    line = np.arange(15).reshape(5, 3)
    assert fit_visual_pose(line, line, robust=True) is None
    local = np.vstack((POINTS[:4], POINTS[:4] + [0.01, 0.05, 0.01]))
    base = local.copy()
    base[4:] += [0.1, 0.2, 0.3]
    assert fit_visual_pose(local, base, robust=True) is None


def test_sampled_consensus_is_repeatable_and_leaves_rng_state_alone():
    points = np.random.default_rng(42).normal(size=(40, 3)) * 0.05
    measured = points + [0.2, -0.05, 0.7]
    measured[::3] += [0.1, 0.3, 0.2]
    py_state, torch_state = random.getstate(), torch.get_rng_state()
    pose = fit_visual_pose(points, measured, robust=True)
    np.testing.assert_allclose(pose, [0.2, -0.05, 0.7, 0, 0, 0, 1], atol=1e-6)
    assert pose == fit_visual_pose(points, measured, robust=True)
    assert random.getstate() == py_state
    assert torch.equal(torch.get_rng_state(), torch_state)


@pytest.mark.parametrize(
    "override",
    [
        {"intrinsics": (0, 100, 15, 12)},
        {"intrinsics": (100, 200, 15, np.nan)},
        {"intrinsics": np.eye(3)},
        {"base_from_camera": [0] * 7},
        {"depth_scale": -1},
        {"depth_scale": np.inf},
        {"max_rms_m": 0},
        {"depth": np.ones((3, 4, 1))},
        {"pixels": PIXELS[:-1]},
        {"object_points": POINTS * np.nan},
    ],
)
def test_rgbd_rejects_malformed_inputs(override):
    kwargs = dict(object_points=POINTS, pixels=PIXELS, depth=np.ones((28, 30)), **CALIBRATION)
    with pytest.raises(ValueError):
        fit_rgbd_pose(**(kwargs | override))
