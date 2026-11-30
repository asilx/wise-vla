"""Planar kitting with a learned gripper, a work-order graph and an optional slip."""

import argparse
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import ImageDraw

from .checkpoint import checkpoint_sha256
from .graph import WorldGraph
from .graph_reach import SPLIT_IDS, Layout
from .policy import WISEPolicy
from .task_memory import TaskMemory

INSTRUCTION = "Pick up the part and place it in its assigned kit tray."
CONTACT_RADIUS = 0.055
TRAY_RADIUS = 0.07
MAX_STEPS = 32
REASSIGN_STEP = 5  # One-based control step, before the action is sampled.
TERMINAL = ("success", "wrong_tray", "early_release")


@dataclass(frozen=True)
class State:
    hand: np.ndarray
    part: np.ndarray
    closed: bool = False
    holding: bool = False
    carry_steps: int = 0
    slipped: bool = False

    def proprioception(self):
        return np.array([*self.hand, float(self.closed)], dtype=np.float32)


@dataclass(frozen=True)
class Scene:
    table: Layout
    part_start: np.ndarray
    slip_offset: np.ndarray

    @classmethod
    def sample(cls, seed, split, index):
        rng = np.random.default_rng([seed, SPLIT_IDS[split], index, 5])
        trays = rng.uniform([[0.16, 0.68], [0.74, 0.68]], [[0.26, 0.78], [0.84, 0.78]])
        hand = rng.uniform([0.44, 0.13], [0.56, 0.22])
        part = rng.uniform([0.34, 0.34], [0.66, 0.41])
        offset = rng.uniform([0.12, -0.08], [0.16, -0.04])
        offset[0] *= rng.choice([-1, 1])
        return cls(Layout(trays, hand), part, offset)

    def initial(self):
        return State(self.table.start, self.part_start)

    def observation(self, state, goal, *, assignment=True):
        world = WorldGraph()
        for uid, label, kind, xy in [
            ("hand", "gripper", 2, state.hand),
            ("part", "part", 1, state.part),
            ("kit0", "kit tray", 3, self.table.bins[0]),
            ("kit1", "kit tray", 3, self.table.bins[1]),
        ]:
            world.upsert_node(
                uid,
                label=label,
                node_type=kind,
                position=(float(xy[0]), float(xy[1]), 0),
                timestamp=0,
            )
        if assignment:
            world.set_relation("part", "part_of", f"kit{goal}", timestamp=0)
        if state.holding:
            world.set_relation("hand", "holding", "part", timestamp=0)
        image = self.table.render(state.hand)
        draw = ImageDraw.Draw(image)
        x, y = state.hand * 63
        width = 2 if state.closed else 4
        for dx in (-width, width):
            draw.line((x + dx, y - 2, x + dx, y + 2), fill=(150, 55, 28))
        x, y = state.part * 63
        draw.ellipse((x - 2, y - 2, x + 2, y + 2), fill=(46, 133, 74))
        return {
            "images": {"top": image},
            "instruction": INSTRUCTION,
            "state": state.proprioception(),
            "graph": world.snapshot(0),
        }

    def expert(self, state, goal):
        target = self.table.bins[goal] if state.holding else state.part
        delta = self.table.displacement(target - state.hand)
        remaining = np.linalg.norm(target - (state.hand + delta))
        if state.holding:
            close = remaining > TRAY_RADIUS / 2
        else:
            close = not state.closed and remaining <= CONTACT_RADIUS / 2
        return np.array([*delta, 1.0 if close else -1.0])

    def step(self, state, action, goal, *, disturb=False):
        """Move first, then apply the gripper command and score the observed contact."""
        action = np.asarray(action, dtype=np.float64)
        if action.shape != (3,) or not np.isfinite(action).all():
            raise ValueError("Expected a finite (dx, dy, gripper) action")
        hand = np.clip(state.hand + self.table.displacement(action[:2]), 0, 1)
        closed = bool(action[2] > 0)
        part = hand if state.holding else state.part
        holding, slipped = state.holding, state.slipped
        carry = state.carry_steps + 1 if holding else 0
        event = None
        if holding and not closed:
            holding = False
            distances = np.linalg.norm(self.table.bins - part, axis=1)
            tray = int(distances.argmin())
            if distances[tray] > TRAY_RADIUS:
                event = "early_release"
            else:
                event = "success" if tray == goal else "wrong_tray"
        elif holding and disturb and not slipped and carry == 2:
            part = np.clip(hand + self.slip_offset, 0, 1)
            holding, slipped, event = False, True, "slip"
        elif not holding and closed and not state.closed:
            if np.linalg.norm(hand - part) <= CONTACT_RADIUS:
                part, holding, event = hand, True, "grasp"
        return State(hand, part, closed, holding, carry if holding else 0, slipped), event


def _demonstrate(scene, goal, recovery):
    state = scene.initial()
    trajectory = []
    start_tick = 0
    for _ in range(MAX_STEPS):
        action = scene.expert(state, goal)
        trajectory.append((state, action))
        state, event = scene.step(state, action, goal, disturb=recovery)
        if event == "slip":
            start_tick = len(trajectory)
        elif event in TERMINAL:
            if event == "success" and (not recovery or start_tick > 0):
                return trajectory[start_tick:], start_tick
            break
    raise RuntimeError("Expert failed to produce a complete demonstration")


def _write_episode(directory, scene, goal, trajectory):
    directory.mkdir()
    states, actions = [], []
    with (directory / "observations.jsonl").open("w") as stream:
        for tick, (state, action) in enumerate(trajectory):
            obs = scene.observation(state, goal)
            filename = f"{tick:03d}.png"
            obs["images"]["top"].save(directory / filename)
            # Only the training row carries the label for the next manipulation target.
            obs["graph"]["target_id"] = f"kit{goal}" if state.holding else "part"
            row = {"instruction": INSTRUCTION, "images": {"top": filename}, "graph": obs["graph"]}
            stream.write(json.dumps(row) + "\n")
            states.append(obs["state"])
            actions.append(action)
    np.save(directory / "states.npy", np.asarray(states, dtype=np.float32))
    np.save(directory / "actions.npy", np.asarray(actions, dtype=np.float32))


def generate(output, *, train_pairs=48, val_pairs=8, seed=42, recoveries=False):
    output = Path(output)
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    if min(train_pairs, val_pairs) < 1 or seed < 0:
        raise ValueError("Use positive pair counts and a nonnegative seed")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        staged = Path(temp) / "dataset"
        staged.mkdir()
        episodes = []
        for split, pairs in (("train", train_pairs), ("val", val_pairs)):
            kinds = ("nominal", "recovery") if split == "train" and recoveries else ("nominal",)
            for pair in range(pairs):
                scene = Scene.sample(seed, split, pair)
                for goal in (0, 1):
                    for kind in kinds:
                        name = f"{split}_{pair:05d}_{goal}_{kind}"
                        trajectory, start_tick = _demonstrate(
                            scene, goal, recovery=kind == "recovery"
                        )
                        _write_episode(staged / name, scene, goal, trajectory)
                        entry = {
                            "id": name,
                            "path": name,
                            "split": split,
                            "layout": pair,
                            "goal": goal,
                            "kind": kind,
                        }
                        if kind == "recovery":
                            entry["takeover_step"] = start_tick
                            entry["nominal_episode"] = f"{split}_{pair:05d}_{goal}_nominal"
                        episodes.append(entry)
        manifest = {"schema_version": 1, "task": "pick_place", "seed": seed, "episodes": episodes}
        (staged / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        staged.rename(output)
    return output / "manifest.json"


def _rollout(policy, scene, orders, seeds, *, disturb, view, record_orders):
    policy.reset()
    state = scene.initial()
    memory = TaskMemory("trial") if view in ("task_memory", "first_order_only") else None
    goal = orders[1]
    events = {}
    outcome = "timeout"
    for tick, seed in enumerate(seeds, 1):
        issued = tick in orders
        if issued:
            goal = orders[tick]
            if memory is not None and (tick == 1 or view == "task_memory"):
                memory.update(
                    scope="trial",
                    source="part",
                    relation="part_of",
                    target=f"kit{goal}",
                    revision=tick,
                )
        visible = view == "full" or (issued and view != "no_assignment")
        obs = scene.observation(state, goal if visible else None, assignment=visible)
        if memory is not None:
            obs["task_memory"] = memory
        action = policy.act(**obs, seed=int(seed))
        state, event = scene.step(state, action, goal, disturb=disturb)
        if event == "grasp":
            events["regrasp" if state.slipped else "grasp"] = tick
        elif event == "slip":
            events["slip"] = tick
        elif event in TERMINAL:
            outcome = event
            break
    result = {"outcome": outcome, "steps": tick, "events": events}
    if record_orders:
        result["order_updates"] = [{"step": t, "goal": g} for t, g in orders.items() if t <= tick]
        result["scored_goal"] = goal
    return result


def _metrics(trials):
    counts = Counter(r["outcome"] for r in trials)
    slips = [r for r in trials if "slip" in r["events"]]
    recovered = sum(r["outcome"] == "success" for r in slips)
    goals = Counter(r["pair"] for r in trials if r["outcome"] == "success")
    return {
        "episodes": len(trials),
        "successes": counts["success"],
        "success_rate": counts["success"] / len(trials),
        "both_goals_solved": sum(n == 2 for n in goals.values()),
        "grasps": sum("grasp" in r["events"] for r in trials),
        "slips": len(slips),
        "regrasps": sum("regrasp" in r["events"] for r in slips),
        "recovered_placements": recovered,
        "recovery_rate": recovered / len(slips) if slips else None,
        "wrong_trays": counts["wrong_tray"],
        "early_releases": counts["early_release"],
        "timeouts": counts["timeout"],
    }


def benchmark(policy, *, pairs=32, seed=42, split="test", sparse_orders=False):
    if pairs < 1 or seed < 0 or split not in {"val", "test"}:
        raise ValueError("Use a positive pair count, nonnegative seed and val or test split")
    cfg = policy.model.config.action
    if (cfg.state_dim, cfg.dim) != (3, 3):
        raise ValueError("Pick and place requires three state and three action channels")
    views = ("full", "message_only", "task_memory") if sparse_orders else ("full", "no_assignment")
    protocols = {"nominal": views, "slip": views}
    if sparse_orders:
        protocols["reassigned"] = (*views, "first_order_only")
    runs, metrics = [], {}
    for pair in range(pairs):
        scene = Scene.sample(seed, split, pair)
        seeds = np.random.default_rng([seed, SPLIT_IDS[split], pair, 6]).integers(
            2**31, size=MAX_STEPS
        )
        for goal in (0, 1):
            for condition, graph_views in protocols.items():
                orders = {1: goal}
                if condition == "reassigned":
                    orders[REASSIGN_STEP] = 1 - goal
                for graph in graph_views:
                    result = _rollout(
                        policy,
                        scene,
                        orders,
                        seeds,
                        disturb=condition == "slip",
                        view=graph,
                        record_orders=sparse_orders,
                    )
                    runs.append(
                        {
                            "pair": pair,
                            "goal": goal,
                            "condition": condition,
                            "graph": graph,
                            **result,
                        }
                    )
    for condition, graph_views in protocols.items():
        metrics[condition] = {
            graph: _metrics(
                [r for r in runs if r["condition"] == condition and r["graph"] == graph]
            )
            for graph in graph_views
        }
    return {
        "task": "pick_place_memory" if sparse_orders else "pick_place",
        "split": split,
        "seed": seed,
        "pairs": pairs,
        "metrics": metrics,
        "runs": runs,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    data = commands.add_parser(
        "generate", help="Write nominal demonstrations and optional slip recoveries"
    )
    data.add_argument("--output", type=Path, required=True)
    data.add_argument("--train-pairs", type=int, default=48)
    data.add_argument("--val-pairs", type=int, default=8)
    data.add_argument("--with-recoveries", action="store_true")
    run = commands.add_parser(
        "evaluate", help="Measure grasp, placement and recovery on matched layouts"
    )
    memory_run = commands.add_parser(
        "evaluate-memory", help="Measure one-shot and revised work orders on matched layouts"
    )
    for sub in (run, memory_run):
        sub.add_argument("--checkpoint", type=Path, required=True)
        sub.add_argument("--pairs", type=int, default=32)
        sub.add_argument("--split", choices=("val", "test"), default="test")
        sub.add_argument("--device", default="cpu")
        sub.add_argument("--output", type=Path)
    for sub in (data, run, memory_run):
        sub.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.command == "generate":
        print(
            generate(
                args.output,
                train_pairs=args.train_pairs,
                val_pairs=args.val_pairs,
                seed=args.seed,
                recoveries=args.with_recoveries,
            )
        )
    else:
        with args.checkpoint.open("rb") as stream:
            digest = checkpoint_sha256(stream)
            policy = WISEPolicy.from_checkpoint(stream, device=args.device)
        report = benchmark(
            policy,
            pairs=args.pairs,
            seed=args.seed,
            split=args.split,
            sparse_orders=args.command == "evaluate-memory",
        )
        report["checkpoint_sha256"] = digest
        if args.output:
            args.output.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report["metrics"], indent=2))


if __name__ == "__main__":
    main()
