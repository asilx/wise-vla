"""Overlap WISE inference with a caller-owned, discrete control clock."""

import math
from concurrent.futures import Executor, Future, ThreadPoolExecutor
from copy import deepcopy
from dataclasses import dataclass

import numpy as np
import torch

from .metric import pose_mask
from .policy import WISEPolicy, _action_context, _inference_graph
from .task_memory import TaskMemory


@dataclass(frozen=True)
class TrackingTolerance:
    """Allow limited motion from each chunk's observation in the 16-field graph schema."""

    translation_m: float
    rotation_rad: float

    def __post_init__(self):
        if not math.isfinite(self.translation_m) or self.translation_m < 0:
            raise ValueError("translation_m must be finite and nonnegative")
        if not 0 <= self.rotation_rad <= math.pi:
            raise ValueError("rotation_rad must lie in [0, pi]")

    def _exceeded(self, reference, current):
        shift = (current[:, :3] - reference[:, :3]).norm(dim=-1)
        # q and -q denote the same rotation. Use the shorter chord in the
        # numerator for a physical angle in [0, pi], including both endpoints.
        a, b = reference[:, 3:], current[:, 3:]
        diff, total = (a - b).norm(dim=-1), (a + b).norm(dim=-1)
        angle = 4 * torch.atan2(torch.minimum(diff, total), torch.maximum(diff, total))
        return bool(((shift > self.translation_m) | (angle > self.rotation_rad)).any())


@dataclass(frozen=True)
class TimedAction:
    """One denormalized row with the observation and control ticks that selected it."""

    action: np.ndarray
    observation_tick: int
    tick: int

    @property
    def age_steps(self) -> int:
        return self.tick - self.observation_tick


@dataclass
class _Request:
    tick: int
    future: Future
    poses: torch.Tensor | None
    obsolete: bool = False


@dataclass
class _Plan:
    tick: int
    stop: int
    actions: np.ndarray
    poses: torch.Tensor | None


class AsyncWISEPolicy:
    """Sample one time-indexed chunk at a time, without waiting on the control thread.

    Call step from one thread with strictly increasing observation ticks. A result
    predicted at tick s supplies row t - s at tick t. Only use this with actions
    whose earlier rows may be skipped. The caller handles ticks without an action.

    The checkpoint's execute_steps sets the request interval and default execution
    limit per result. An explicit larger limit can bridge a slow refresh within
    the original prediction horizon. An injected executor remains caller-owned.
    """

    def __init__(
        self,
        policy: WISEPolicy,
        *,
        max_execute_steps: int | None = None,
        tracking_tolerance: TrackingTolerance | None = None,
        executor: Executor | None = None,
    ):
        cfg = policy.model.config.action
        if cfg.horizon < 2:
            raise ValueError("Async inference needs a horizon of at least two ticks")
        limit = cfg.execute_steps if max_execute_steps is None else max_execute_steps
        if type(limit) is not int or not cfg.execute_steps <= limit <= cfg.horizon:
            raise ValueError("max_execute_steps must lie in [execute_steps, horizon]")
        if tracking_tolerance is not None and policy.model.config.graph.node_feature_dim != 16:
            raise ValueError("Tracking tolerance requires 16 node features")
        self._policy = policy
        self._tolerance = tracking_tolerance
        self._interval = cfg.execute_steps
        self._limit = limit
        self._horizon = cfg.horizon
        self._owns_executor = executor is None
        self._executor = (
            ThreadPoolExecutor(max_workers=1, thread_name_prefix="wise-vla")
            if executor is None
            else executor
        )
        self._closed = False
        self._pending: _Request | None = None
        self._plan: _Plan | None = None
        self._context = None
        self._last_tick = -1

    def _retire_request(self):
        if self._pending is not None:
            # A running model call cannot be interrupted. Retain its slot until
            # completion, even if the command changes back before it finishes.
            self._pending.obsolete = True
            self._pending.future.cancel()

    def _invalidate(self):
        self._context = None
        self._plan = None
        self._retire_request()

    def _check_context(self, instruction, graph, task_memory, force_replan):
        poses = None
        if self._tolerance is not None and graph.get("nodes"):
            batch = self._policy.tensorizer([graph])
            if not pose_mask(batch).all():
                raise ValueError("Tracking tolerance requires fresh poses for every visible node")
            poses = batch.features[0, :, :7].double()
            poses[:, 3:] /= poses[:, 3:].norm(dim=-1, keepdim=True)
            # Keep size and confidence exact. Compare poses separately and let
            # valid age and image boxes evolve. Always sample the full graph.
            nodes = [{**n, "features": n["features"][7:11]} for n in graph["nodes"]]
            graph = {**graph, "nodes": nodes}
        context = _action_context(instruction, graph, task_memory)
        if force_replan or context != self._context:
            self._invalidate()
            self._context = context
        elif poses is not None:
            # Anchor each check to its own input. Consecutive small moves can
            # invalidate the active plan while its replacement is still valid.
            if self._plan is not None and self._tolerance._exceeded(self._plan.poses, poses):
                self._plan = None
            pending = self._pending
            if (
                pending is not None
                and not pending.obsolete
                and self._tolerance._exceeded(pending.poses, poses)
            ):
                self._retire_request()
        return poses

    def reset(self):
        """Forget this episode and allow the next control clock to start at zero."""
        self._invalidate()
        self._last_tick = -1

    def _poll(self, tick):
        request = self._pending
        if request is None or not request.future.done():
            return
        self._pending = None
        if request.obsolete:
            return
        actions = request.future.result()
        stop = min(request.tick + self._horizon, tick + self._limit)
        if tick < stop:
            self._plan = _Plan(request.tick, stop, actions, request.poses)

    def step(
        self,
        *,
        tick: int,
        images,
        instruction,
        state,
        graph,
        force_replan=False,
        seed=None,
        task_memory: TaskMemory | None = None,
    ) -> TimedAction | None:
        """Return the current row, or None at startup, on invalidation or on a gap."""
        if self._closed:
            raise RuntimeError("Async policy is closed")
        if type(tick) is not int or tick <= self._last_tick:
            raise ValueError("Expected strictly increasing nonnegative integer ticks")
        self._last_tick = tick
        try:
            state = torch.as_tensor(state, dtype=torch.float32, device="cpu").detach()
            if (
                state.shape != (self._policy.model.config.action.state_dim,)
                or not state.isfinite().all()
            ):
                raise ValueError("Invalid proprioceptive state")
            graph = _inference_graph(graph, task_memory)
            poses = self._check_context(instruction, graph, task_memory, force_replan)
            self._poll(tick)
            if self._plan is not None and tick >= self._plan.stop:
                self._plan = None

            plan = self._plan
            if self._pending is None and (plan is None or tick - plan.tick >= self._interval):
                # The adapter may reuse buffers and update the work order as soon as step returns.
                future = self._executor.submit(
                    self._policy.predict,
                    images={name: image.copy() for name, image in images.items()},
                    instruction=instruction,
                    state=state.clone(),
                    graph=deepcopy(graph),
                    seed=seed,
                )
                self._pending = _Request(tick, future, poses)

            if plan is None:
                return None
            return TimedAction(plan.actions[tick - plan.tick].copy(), plan.tick, tick)
        except Exception:
            # In particular, never fall back to an older plan after a failed bounds check.
            self._invalidate()
            raise

    def close(self):
        """Discard queued output and join the owned worker outside the control loop."""
        if not self._closed:
            self._closed = True
            self._invalidate()
            if self._owns_executor:
                self._executor.shutdown(wait=True, cancel_futures=True)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
