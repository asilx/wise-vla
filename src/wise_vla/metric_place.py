"""Paired six-DoF placement of an already-held object with simulated pose feedback."""

import argparse
import json
import math
from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from PIL import Image, ImageDraw

from .checkpoint import checkpoint_sha256
from .geometry import compose, conjugate, inverse, multiply, rotate
from .graph import WorldGraph
from .graph_reach import SPLIT_IDS
from .policy import WISEPolicy
from .rgbd import fit_rgbd_pose
from .tracking import ObjectPoseTracker, fit_visual_pose

INSTRUCTION = "Align the part at the commanded offset in its assigned fixture."
OBSERVER = (0.4, 0.0, 0.25, 0.0, 0.0, 0.0, 1.0)
STEPS = 8
TOLERANCE_M = 0.01
TOLERANCE_DEG = 5.0
STANDARD_MODES = ("full", "graph", "pose", "none", "learned", "slip", "slip_no_correction")
RGBD_MODES = ("rgbd_clean", "rgbd_all_points", "rgbd_robust")


def axis_angle(v):
    """Spatial rotation vector (radians) to xyzw, including zero."""
    half = v.norm() / 2
    return torch.cat((v * torch.sinc(half / math.pi) / 2, half.cos().view(1)))


def error(current, goal):
    q = multiply(goal[3:], conjugate(current[3:]))
    q = torch.where(q[3] < 0, -q, q)
    length = q[:3].norm()
    angle = 2 * torch.atan2(length, q[3])
    return torch.cat((goal[:3] - current[:3], q[:3] * (angle / length.clamp_min(1e-8))))


def advance(hand, part, action):
    def limit(v, radius):
        return v * (radius / v.norm().clamp_min(radius))

    pos = hand[:3] + limit(action[:3], 0.12)
    rot = multiply(axis_angle(limit(action[3:], 0.8)), hand[3:])
    next_hand = torch.cat((pos, rot))
    return next_hand, compose(next_hand, compose(inverse(hand), part))


@dataclass
class Scene:
    start: torch.Tensor
    fixtures: list[torch.Tensor]
    assigned: int
    offset: torch.Tensor

    @classmethod
    def sample(cls, seed, split, index):
        rng = np.random.default_rng([seed, SPLIT_IDS[split], index, 7])

        def vector(low, high):
            u = rng.normal(size=3)
            return torch.tensor(rng.uniform(low, high) * u / np.linalg.norm(u), dtype=torch.float32)

        def random_pose():
            pos = torch.tensor(OBSERVER[:3]) + vector(0.02, 0.09)
            return torch.cat((pos, axis_angle(vector(0.1, 0.5))))

        offset = torch.cat((vector(0.04, 0.09), axis_angle(vector(0.25, 0.75))))
        return cls(random_pose(), [random_pose(), random_pose()], int(rng.integers(2)), offset)

    def command(self, sign):
        offset = self.offset.clone()
        if sign < 0:
            offset[:3] *= -1
            offset[3:] = conjugate(offset[3:])
        goal = compose(self.fixtures[self.assigned], offset)
        return goal, {
            "object_id": "part",
            "relation": "part_of",
            "position": offset[:3].tolist(),
            "quaternion": offset[3:].tolist(),
            "observer_pose": OBSERVER,
        }

    def observe(self, hand, part, command, *, occluded=False, visible_part=None):
        world = WorldGraph()
        image = Image.new("RGB", (64, 64), (236, 228, 218))
        draw = ImageDraw.Draw(image)
        objects = [
            ("fixture0", 3, self.fixtures[0], "#397194"),
            ("fixture1", 3, self.fixtures[1], "#397194"),
            ("hand", 2, hand, "#322833"),
            ("part", 1, part, "#c26929"),
        ]
        for uid, kind, pose, color in objects:
            world.upsert_node(
                uid,
                label="fixture" if kind == 3 else uid,
                node_type=kind,
                position=pose[:3],
                quaternion=pose[3:],
                timestamp=0,
            )
            if uid != "part" or not occluded:
                if uid == "part" and visible_part is not None:
                    pose = visible_part
                x, y = 31 + (float(pose[0]) - OBSERVER[0]) * 140, 31 + float(pose[1]) * 140
                radius = kind + 1
                draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=color)
        world.set_relation("hand", "holding", "part", timestamp=0)
        world.set_relation("part", "part_of", f"fixture{self.assigned}", timestamp=0)
        return dict(
            instruction=INSTRUCTION,
            images={"top": image},
            state=hand.numpy(),
            graph=world.snapshot(0, metric_goal=command),
        )


def generate(root, *, train_scenes=256, val_scenes=16, seed=42):
    root = Path(root)
    if root.exists():
        raise FileExistsError(root)
    if min(train_scenes, val_scenes) < 1:
        raise ValueError("Both splits need at least one scene")
    root.parent.mkdir(parents=True, exist_ok=True)
    episodes = []
    with TemporaryDirectory(dir=root.parent) as tmp:
        stage = Path(tmp) / "data"
        stage.mkdir()
        for split, count in [("train", train_scenes), ("val", val_scenes)]:
            for i in range(count):
                scene = Scene.sample(seed, split, i)
                for sign in (-1, 1):
                    uid = f"{split}_{i:04d}_{sign}"
                    directory = stage / uid
                    directory.mkdir()
                    goal, command = scene.command(sign)
                    hand = part = scene.start
                    states, actions, rows = [], [], []
                    for t in range(STEPS):
                        obs = scene.observe(hand, part, command)
                        obs["images"]["top"].save(directory / f"{t}.png")
                        obs["images"] = {"top": f"{t}.png"}
                        states.append(obs.pop("state"))
                        rows.append(json.dumps(obs))
                        action = 0.5 * error(part, goal)
                        actions.append(action.numpy())
                        hand, part = advance(hand, part, action)
                    np.save(directory / "states.npy", np.stack(states))
                    np.save(directory / "actions.npy", np.stack(actions))
                    (directory / "observations.jsonl").write_text("\n".join(rows) + "\n")
                    episodes.append({"id": uid, "path": uid, "split": split})
        manifest = {"schema_version": 1, "seed": seed, "episodes": episodes}
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        stage.rename(root)
    return root / "manifest.json"


def _visual_pose(part):
    # Four noiseless simulated tracks on the object. The tracker sees matched
    # points, never the applied slip or the requested goal.
    local = torch.tensor([[0.02, 0, 0], [0, 0.02, 0], [0, 0, 0.03], [-0.02, 0, 0]])
    observed = rotate(part[3:].expand(len(local), -1), local) + part[:3]
    return fit_visual_pose(local, observed)


def _rgbd_visual_pose(part, *, corrupt, robust):
    """Project nine face landmarks into a sparse, millimetre-quantized depth image."""
    camera = part.new_tensor([0.4, 0, 1.05, 1, 0, 0, 0])
    intrinsics = part.new_tensor([300, 300, 159.5, 119.5])
    local = part.new_tensor([[x, y, 0] for x in (-0.025, 0, 0.025) for y in (-0.02, 0, 0.02)])
    pose = compose(inverse(camera), part)
    xyz = rotate(pose[3:].expand(len(local), -1), local) + pose[:3]
    z = xyz[:, 2]
    pixels = xyz[:, :2] / z[:, None] * intrinsics[:2] + intrinsics[2:]
    depth = part.new_zeros(240, 320)
    u, v = (pixels + 0.5).floor().long().T
    valid = (z > 0) & (u >= 0) & (u < 320) & (v >= 0) & (v < 240)
    depth[v[valid], u[valid]] = (1000 * z[valid]).round()
    if corrupt:
        # Lose the centre depth and exchange two opposite corner matches.
        if valid[4]:
            depth[v[4], u[4]] = 0
        pixels[[0, 8]] = pixels[[8, 0]]
    return fit_rgbd_pose(
        local,
        pixels,
        depth,
        intrinsics=intrinsics,
        base_from_camera=camera,
        depth_scale=0.001,
        robust=robust,
    )


def rollout(policy, scene, sign, mode, seed, *, tracking_counts=None):
    goal, cmd = scene.command(sign)
    hand = part = scene.start
    disturbed = mode in ("slip", "slip_no_correction") or mode in RGBD_MODES
    tracker = ObjectPoseTracker(max_occlusion=1.0)
    roles_correct = None
    for t in range(STEPS):
        occluded = disturbed and t in (2, 5)
        if disturbed and t == 3:
            slip = torch.tensor([0.04, -0.02, 0.01, 0.1, -0.18, 0.22])
            part = compose(part, torch.cat((slip[:3], axis_angle(slip[3:]))))
        visual = None
        if not occluded and mode in RGBD_MODES:
            visual = _rgbd_visual_pose(
                part,
                corrupt=mode != "rgbd_clean" and t in (3, 4),
                robust=mode != "rgbd_all_points",
            )
        elif not occluded and not (mode == "slip_no_correction" and t >= 3):
            visual = _visual_pose(part) if disturbed else part
        measured = tracker.update(
            timestamp=t / 10,
            holding=True,
            hand_pose=hand,
            visual_pose=visual,
        )
        if tracking_counts is not None:
            tracking_counts[tracker.source or "unavailable"] += 1
        if measured is None:
            # Hold position until a new measurement is available.
            continue
        obs = scene.observe(hand, measured, cmd, occluded=occluded, visible_part=part)
        if mode == "learned" and t == 0:
            # Only the distance and angle are requested. Neither role is supplied.
            obs["graph"].pop("metric_goal")
            cmd = policy.ground_goal(
                images=obs["images"],
                instruction=INSTRUCTION,
                graph=obs["graph"],
                position=cmd["position"],
                quaternion=cmd["quaternion"],
            )
            roles_correct = (cmd["object_id"], cmd["anchor_id"]) == (
                "part",
                f"fixture{scene.assigned}",
            )
            cmd["observer_pose"] = OBSERVER
            obs["graph"]["metric_goal"] = cmd
        conditioning = "full" if disturbed or mode == "learned" else mode
        action = policy.predict(**obs, seed=seed + t, conditioning=conditioning)[0]
        hand, part = advance(hand, part, torch.as_tensor(action, dtype=part.dtype))
    delta = error(part, goal)
    return float(delta[:3].norm()), math.degrees(float(delta[3:].norm())), roles_correct


def benchmark(policy, *, scenes=64, split="test", seed=42, rgbd=False):
    cfg = policy.model.config.action
    if not cfg.condition_on_pose or (cfg.dim, cfg.state_dim, cfg.execute_steps) != (6, 7, 1):
        raise ValueError("Expected a metric policy with 6 actions, 7 state values and K=1")
    if scenes < 1 or split not in {"val", "test"}:
        raise ValueError("Use at least one val or test scene")
    results = {}
    switched_correct = 0
    for mode in RGBD_MODES if rgbd else STANDARD_MODES:
        errors = []
        counts = {"visual": 0, "kinematic": 0, "unavailable": 0} if rgbd else None
        for i in range(scenes):
            scene = Scene.sample(seed, split, i)
            # All conditions and both commands share action noise at every replan.
            for sign in (-1, 1):
                errors.append(
                    rollout(policy, scene, sign, mode, seed + STEPS * i, tracking_counts=counts)
                )
            if mode == "learned":
                # Change only the directed edge, keep the two identical fixture labels.
                other = replace(scene, assigned=1 - scene.assigned)
                obs = other.observe(scene.start, scene.start, None)
                chosen = policy.ground_goal(
                    images=obs["images"], instruction=INSTRUCTION, graph=obs["graph"]
                )
                switched_correct += (chosen["object_id"], chosen["anchor_id"]) == (
                    "part",
                    f"fixture{other.assigned}",
                )
        position, angle, roles = zip(*errors)
        success = (np.array(position) <= TOLERANCE_M) & (np.array(angle) <= TOLERANCE_DEG)
        results[mode] = {
            "mean_position_error_m": float(np.mean(position)),
            "mean_rotation_error_deg": float(np.mean(angle)),
            "successes": int(success.sum()),
            "pairs_both_successful": int(success.reshape(-1, 2).all(axis=1).sum()),
        }
        if rgbd:
            results[mode]["tracking_updates"] = counts
        if mode == "learned":
            results[mode]["grounded_commands_correct"] = sum(roles)
            results[mode]["switched_scenes_correct"] = switched_correct
    return {
        "synthetic_only": True,
        "scenes": scenes,
        "commands": 2 * scenes,
        "seed": seed,
        "split": split,
        "steps": STEPS,
        "tolerance_m": TOLERANCE_M,
        "tolerance_deg": TOLERANCE_DEG,
        "results": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    collect = commands.add_parser("generate")
    collect.add_argument("--output", required=True)
    collect.add_argument("--train-scenes", type=int, default=256)
    collect.add_argument("--val-scenes", type=int, default=16)
    collect.add_argument("--seed", type=int, default=42)
    run = commands.add_parser("evaluate")
    run.add_argument("--checkpoint", required=True)
    run.add_argument("--scenes", type=int, default=64)
    run.add_argument("--split", choices=["val", "test"], default="test")
    run.add_argument("--seed", type=int, default=42)
    run.add_argument("--device", default="cpu")
    run.add_argument(
        "--rgbd",
        action="store_true",
        help="Compare clean, all-point and robust RGB-D feedback under in-hand slip",
    )
    run.add_argument("--output")
    args = parser.parse_args()
    if args.command == "generate":
        print(
            generate(
                args.output,
                train_scenes=args.train_scenes,
                val_scenes=args.val_scenes,
                seed=args.seed,
            )
        )
    else:
        with Path(args.checkpoint).open("rb") as stream:
            digest = checkpoint_sha256(stream)
            policy = WISEPolicy.from_checkpoint(stream, args.device)
        results = benchmark(
            policy, scenes=args.scenes, split=args.split, seed=args.seed, rgbd=args.rgbd
        )
        results["checkpoint_sha256"] = digest
        rendered = json.dumps(results, indent=2, allow_nan=False)
        if args.output:
            Path(args.output).write_text(rendered + "\n")
        print(rendered)


if __name__ == "__main__":
    main()
