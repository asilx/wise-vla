"""Robot-facing interface. Returns actions; never commands hardware directly."""

import hashlib
import json
from collections import deque
from dataclasses import dataclass

import numpy as np
import torch

from .backbones import ObservationProcessor
from .checkpoint import load_policy_model
from .geometry import IDENTITY, displacement_goal, pose_from_parts
from .graph import GraphTensorizer, graph_json_default
from .metric import pose_mask
from .task_memory import TaskMemory


def _inference_graph(graph, task_memory):
    if task_memory is not None:
        graph = task_memory.overlay(graph)
    # Training labels must not trigger replanning when a recording is replayed.
    return {key: value for key, value in graph.items() if key != "target_id"}


def _action_context(instruction, graph, task_memory):
    """Compare the effective graph, including geometry, and the current work order."""
    encoded = json.dumps(graph, sort_keys=True, default=graph_json_default).encode()
    signature = hashlib.sha256(encoded).hexdigest()
    return instruction, signature, task_memory.scope if task_memory is not None else None


@dataclass
class ActionBounds:
    """Optional bounds in the robot's denormalized action units; reject, don't silently clip."""

    low: list[float]
    high: list[float]

    def validate(self, actions):
        low, high = np.asarray(self.low), np.asarray(self.high)
        if low.shape != (actions.shape[-1],) or high.shape != low.shape:
            raise ValueError("Action bound dimensions do not match the robot")
        if not np.isfinite(low).all() or not np.isfinite(high).all() or (low > high).any():
            raise ValueError("Invalid action bounds")
        if (actions < low).any() or (actions > high).any():
            raise ValueError("Predicted action chunk violates configured action bounds")


class WISEPolicy:
    def __init__(self, model, stats, *, bounds: ActionBounds | None = None, use_kv_cache=True):
        self.model, self.stats, self.bounds = model.eval(), stats, bounds
        self.use_kv_cache = use_kv_cache
        self.device = next(model.parameters()).device
        self.processor = ObservationProcessor(model.config)
        self.tensorizer = GraphTensorizer(model.config.graph)
        self.reset()

    @classmethod
    def from_checkpoint(cls, path, device="cpu", *, bounds=None, use_ema=True, use_kv_cache=True):
        model, stats = load_policy_model(path, device, use_ema=use_ema)
        return cls(model, stats, bounds=bounds, use_kv_cache=use_kv_cache)

    def reset(self):
        self.queue = deque()
        self.last_context = None

    def _observe(self, images, instruction, graph):
        batch = self.tensorizer([graph])
        inputs = self.processor([{"images": images, "instruction": instruction}], batch)
        return {key: value.to(self.device) for key, value in inputs.items()}, batch.to(self.device)

    def _roles(self, images, instruction, graph, task_memory):
        if self.model.goal_head is None:
            raise ValueError("This policy has no metric goal head")
        if task_memory is not None:
            graph = task_memory.overlay(graph)
        # Ground roles without seeing a supplied command or target supervision.
        scene = {"nodes": graph.get("nodes", []), "edges": graph.get("edges", [])}
        inputs, batch = self._observe(images, instruction, scene)
        context = self.model.encode(inputs, batch)
        scores = self.model.goal_head(context.graph, context.graph_mask)[0]
        if not scores.isfinite().all():
            raise FloatingPointError("Non-finite metric goal scores")
        return batch, pose_mask(batch)[0], scores

    @torch.inference_mode()
    def ground_displacement(
        self,
        *,
        images,
        instruction,
        graph,
        translation,
        quaternion=None,
        observer_pose=IDENTITY,
        task_memory: TaskMemory | None = None,
    ):
        """Choose the subject once and compose a fixed goal from an observer-frame move."""
        batch, valid, scores = self._roles(images, instruction, graph, task_memory)
        if not valid.any():
            raise ValueError("No eligible subject for this command")
        index = int(scores[0].masked_fill(~valid, -torch.inf).argmax())
        return displacement_goal(
            batch.node_ids[0][index],
            batch.features[0, index, :7].cpu(),
            translation,
            quaternion,
            observer_pose=observer_pose,
        )

    @torch.inference_mode()
    def ground_goal(
        self,
        *,
        images,
        instruction,
        graph,
        position=(0, 0, 0),
        quaternion=None,
        relation=None,
        task_memory: TaskMemory | None = None,
    ):
        """Propose a subject and anchor once per command. Literals are anchor-local.

        Pass the returned metric_goal into subsequent snapshots. With a relation,
        the subject remains fixed and the assignment remains revocable.
        """
        literal = pose_from_parts(position, quaternion)
        batch, valid, (subject, anchor) = self._roles(images, instruction, graph, task_memory)
        allowed = valid[:, None] & valid[None, :]
        allowed.fill_diagonal_(False)
        if relation is not None:
            if relation not in self.tensorizer.relation_ids:
                raise ValueError("Unknown metric_goal relation")
            edges = batch.edges[0, :, :, self.tensorizer.relation_ids[relation]] > 0
            allowed &= edges & (edges.sum(-1, keepdim=True) == 1)
        if not allowed.any():
            raise ValueError("No eligible subject/anchor pair for this command")
        scores = (subject[:, None] + anchor[None, :]).masked_fill(~allowed, -torch.inf)
        i, j = divmod(int(scores.argmax()), len(valid))
        goal = {"object_id": batch.node_ids[0][i], "position": literal[:3].tolist()}
        if relation is None:
            goal["anchor_id"] = batch.node_ids[0][j]
        else:
            goal["relation"] = relation
        if quaternion is not None:
            goal["quaternion"] = literal[3:].tolist()
        return goal

    @torch.inference_mode()
    def predict(
        self,
        *,
        images,
        instruction,
        state,
        graph,
        seed=None,
        task_memory: TaskMemory | None = None,
        conditioning="full",
    ):
        graph = _inference_graph(graph, task_memory)
        if graph.get("metric_goal") is not None and self.model.pose_encoder is None:
            raise ValueError("A metric command requires a pose-conditioned policy")
        inputs, batch_graph = self._observe(images, instruction, graph)
        state = torch.as_tensor(state, dtype=torch.float32, device=self.device)[None]
        normalized = self.stats.normalize_state(state)
        generator = (
            torch.Generator(device=self.device).manual_seed(seed) if seed is not None else None
        )
        actions = self.model.sample_actions(
            inputs,
            batch_graph,
            normalized,
            generator=generator,
            conditioning=conditioning,
            use_kv_cache=self.use_kv_cache,
        )
        actions = self.stats.denormalize_action(actions)[0].cpu().numpy()
        if not np.isfinite(actions).all():
            raise FloatingPointError("Policy generated non-finite actions")
        if self.bounds:
            self.bounds.validate(actions)
        return actions

    def act(
        self,
        *,
        images,
        instruction,
        state,
        graph,
        force_replan=False,
        seed=None,
        task_memory: TaskMemory | None = None,
    ):
        graph = _inference_graph(graph, task_memory)
        context = _action_context(instruction, graph, task_memory)
        if force_replan or context != self.last_context:
            self.queue.clear()
        if not self.queue:
            chunk = self.predict(
                images=images, instruction=instruction, state=state, graph=graph, seed=seed
            )
            self.queue.extend(chunk[: self.model.config.action.execute_steps])
            self.last_context = context
        return self.queue.popleft().copy()
