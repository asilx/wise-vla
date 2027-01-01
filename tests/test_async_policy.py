"""Control the completion tick independently of wall time and model speed."""

from concurrent.futures import Executor, Future
from threading import Event

import numpy as np
import pytest

from wise_vla.async_policy import AsyncWISEPolicy, TrackingTolerance
from wise_vla.data.normalization import NormalizationStats
from wise_vla.policy import ActionBounds, WISEPolicy
from wise_vla.task_memory import TaskMemory


class ManualExecutor(Executor):
    def __init__(self):
        self.requests = []
        self.future = None

    def submit(self, fn, **kwargs):
        assert self.future is None or self.future.done(), "More than one prediction in flight"
        self.requests.append(kwargs)
        self.fn = fn
        self.future = Future()
        assert self.future.set_running_or_notify_cancel()
        return self.future

    def finish(self):
        try:
            self.future.set_result(self.fn(**self.requests[-1]))
        except Exception as exc:
            self.future.set_exception(exc)


@pytest.fixture
def worker():
    return ManualExecutor()


@pytest.fixture
def policy(model):
    stats = NormalizationStats([0.0] * 7, [1.0] * 7, [0.5] * 7, [2.0] * 7)
    return WISEPolicy(model, stats)


@pytest.fixture
def obs(samples):
    return {k: samples[0][k] for k in ("images", "instruction", "state", "graph")}


def test_delayed_prediction_uses_observation_tick_and_latest_inputs(policy, worker, obs):
    expected = policy.predict(**obs, seed=7)
    with AsyncWISEPolicy(policy, executor=worker, max_execute_steps=4) as loop:
        assert loop.step(tick=10, **obs, seed=7) is None
        obs["state"][0] = -1.0
        obs["images"]["front"].putpixel((0, 0), (0, 0, 0))
        obs["graph"]["target_id"] = "irrelevant"
        assert loop.step(tick=11, **obs, seed=8) is None
        obs["state"][0] = -2.0
        worker.finish()
        result = loop.step(tick=13, **obs, seed=9)
        assert (result.observation_tick, result.tick, result.age_steps) == (10, 13, 3)
        np.testing.assert_allclose(result.action, expected[3])
        assert [req["seed"] for req in worker.requests] == [7, 9]
        assert worker.requests[1]["state"][0] == -2.0
        assert "target_id" not in worker.requests[0]["graph"]
        # Continue the first chunk while the second is running. A skipped tick
        # consumes time in the plan and must never be replayed.
        np.testing.assert_allclose(loop.step(tick=15, **obs).action, expected[5])
        worker.finish()
        refreshed = loop.step(tick=16, **obs)
        assert refreshed.observation_tick == 13
        np.testing.assert_allclose(refreshed.action, policy.predict(**obs, seed=9)[3])


def test_default_execution_limit_and_missed_deadlines(policy, worker, obs):
    # Tiny policy has H=8, K=2. Accept at tick 3 and serve only ticks 3 and 4.
    with AsyncWISEPolicy(policy, executor=worker) as loop:
        assert loop.step(tick=0, **obs) is None
        worker.finish()
        assert loop.step(tick=3, **obs).age_steps == 3
        assert loop.step(tick=4, **obs).age_steps == 4
        assert loop.step(tick=5, **obs) is None
        assert len(worker.requests) == 2
        worker.finish()
        assert loop.step(tick=11, **obs) is None  # second chunk reached age H
        assert len(worker.requests) == 3
        worker.finish()
        assert loop.step(tick=18, **obs).age_steps == 7
        assert loop.step(tick=19, **obs) is None


@pytest.mark.parametrize("change", ["force", "instruction", "geometry", "goal", "scope", "edges"])
def test_invalidation_precedes_consumption_of_ready_result(policy, worker, obs, change):
    with AsyncWISEPolicy(policy, executor=worker, max_execute_steps=6) as loop:
        assert loop.step(tick=0, **obs) is None
        worker.finish()
        assert loop.step(tick=1, **obs).age_steps == 1
        assert len(worker.requests) == 1
        assert loop.step(tick=2, **obs).age_steps == 2
        worker.finish()
        if change == "instruction":
            obs["instruction"] = "Stop placing the cube"
        elif change == "geometry":
            obs["graph"]["nodes"][0]["features"][0] += 0.1
        elif change == "goal":
            obs["graph"]["metric_goal"] = {"object_id": "cube", "anchor_id": "tray"}
        elif change == "scope":
            obs["task_memory"] = TaskMemory("new job")
        elif change == "edges":
            obs["graph"]["edges"] = []
        assert loop.step(tick=3, **obs, force_replan=change == "force") is None
        assert len(worker.requests) == 3
        worker.finish()
        assert loop.step(tick=4, **obs).observation_tick == 3


def test_aba_withdrawal_during_prediction_does_not_revive_obsolete_result(policy, worker, obs):
    memory = TaskMemory("assembly")
    key = dict(scope="assembly", source="cube", relation="part_of")
    memory.update(**key, target="tray", revision=1)
    obs["task_memory"] = memory
    with AsyncWISEPolicy(policy, executor=worker) as loop:
        assert loop.step(tick=0, **obs) is None
        memory.update(**key, target=None, revision=2)
        assert loop.step(tick=1, **obs) is None
        memory.update(**key, target="tray", revision=3)
        assert loop.step(tick=2, **obs) is None
        assert len(worker.requests) == 1
        assert worker.requests[0]["graph"]["edges"][0]["target"] == "tray"
        assert "task_memory" not in worker.requests[0]
        worker.finish()
        assert loop.step(tick=3, **obs) is None
        worker.finish()
        memory.update(**key, target="tray", revision=4)
        assert loop.step(tick=4, **obs).observation_tick == 3


def test_failed_bounds_check_discards_previous_plan(policy, worker, obs):
    with AsyncWISEPolicy(policy, executor=worker, max_execute_steps=6) as loop:
        loop.step(tick=0, **obs)
        worker.finish()
        assert loop.step(tick=2, **obs) is not None
        policy.bounds = ActionBounds([100.0] * 7, [101.0] * 7)
        worker.finish()
        with pytest.raises(ValueError, match="violates"):
            loop.step(tick=3, **obs)
        assert loop.step(tick=4, **obs) is None


def test_pose_drift_is_measured_from_each_request_including_while_pending(policy, worker, obs):
    tolerance = TrackingTolerance(translation_m=0.01, rotation_rad=0.05)
    obs["graph"]["metric_goal"] = {"object_id": "cube", "anchor_id": "tray"}
    features = obs["graph"]["nodes"][0]["features"]
    with AsyncWISEPolicy(
        policy, executor=worker, max_execute_steps=6, tracking_tolerance=tolerance
    ) as loop:
        loop.step(tick=0, **obs)
        worker.finish()
        features[0] += 0.004
        features[6] = -1.0  # q and -q are equivalent
        features[11:13] = [0.2, 0.3]  # fresh age and a changed image box
        assert loop.step(tick=1, **obs).observation_tick == 0
        features[0] += 0.004
        assert loop.step(tick=2, **obs).observation_tick == 0
        assert worker.requests[1]["graph"]["nodes"][0]["features"] == features
        features[0] += 0.004
        assert loop.step(tick=3, **obs) is None  # moved 12 mm since tick 0
        worker.finish()
        assert loop.step(tick=4, **obs).observation_tick == 2  # only 4 mm since tick 2
        worker.finish()
        features[3:7] = [0, 0, np.sin(0.03), np.cos(0.03)]  # rotation of 0.06 rad
        assert loop.step(tick=5, **obs) is None


@pytest.mark.parametrize("change", ["command", "confidence", "lost", "assignment"])
def test_tracking_never_relaxes_semantic_changes(policy, worker, obs, change):
    with AsyncWISEPolicy(
        policy, executor=worker, tracking_tolerance=TrackingTolerance(1.0, 1.0)
    ) as loop:
        loop.step(tick=0, **obs)
        worker.finish()
        graph = obs["graph"]
        if change == "command":
            graph["metric_goal"] = {"object_id": "cube", "anchor_id": "tray"}
        elif change == "confidence":
            graph["nodes"][0]["features"][10] = 0.5
        elif change == "lost":
            graph["nodes"].pop()
            graph["edges"] = []
        else:
            graph["edges"][0]["relation"] = "part_of"
        assert loop.step(tick=1, **obs) is None
        assert len(worker.requests) == 2


@pytest.mark.parametrize("invalid", ["age", "quaternion", "state"])
def test_invalid_measurement_retires_prediction_even_if_next_frame_recovers(
    policy, worker, obs, invalid
):
    with AsyncWISEPolicy(
        policy, executor=worker, tracking_tolerance=TrackingTolerance(0.0, 0.0)
    ) as loop:
        loop.step(tick=0, **obs)
        features = obs["graph"]["nodes"][0]["features"]
        if invalid == "age":
            features[11] = 1.1
        elif invalid == "quaternion":
            features[6] = 0
        else:
            obs["state"][0] = np.nan
        with pytest.raises(ValueError, match="fresh poses|proprioceptive state"):
            loop.step(tick=1, **obs)
        worker.finish()
        features[11], features[6], obs["state"][0] = 0, 1, 0.1
        assert loop.step(tick=2, **obs) is None


def test_half_turn_at_inclusive_rotation_limit(policy, worker, obs):
    with AsyncWISEPolicy(
        policy, executor=worker, tracking_tolerance=TrackingTolerance(0, np.pi)
    ) as loop:
        loop.step(tick=0, **obs)
        worker.finish()
        obs["graph"]["nodes"][0]["features"][3:7] = [1, 0, 0, 0]
        assert loop.step(tick=1, **obs).observation_tick == 0


def test_tolerance_requires_valid_units_and_standard_features(policy):
    for translation, rotation in ((-1, 0), (np.inf, 0), (0, np.nan), (0, 4)):
        with pytest.raises(ValueError):
            TrackingTolerance(translation, rotation)
    policy.model.config.graph.node_feature_dim = 12
    with pytest.raises(ValueError, match="16 node features"):
        AsyncWISEPolicy(policy, tracking_tolerance=TrackingTolerance(0.01, 0.01))


def test_reset_clock_and_lifecycle(policy, worker, obs):
    with AsyncWISEPolicy(policy, executor=worker) as loop:
        for tick in (-1, True, 0.5):
            with pytest.raises(ValueError, match="ticks"):
                loop.step(tick=tick, **obs)
        loop.step(tick=3, **obs)
        for tick in (3, 1):
            with pytest.raises(ValueError, match="ticks"):
                loop.step(tick=tick, **obs)
        loop.reset()
        assert loop.step(tick=0, **obs) is None
        worker.finish()
        assert loop.step(tick=1, **obs) is None
        worker.finish()
        assert loop.step(tick=2, **obs).observation_tick == 1
    loop.close()
    with pytest.raises(RuntimeError, match="closed"):
        loop.step(tick=3, **obs)


def test_invalid_execution_settings(policy):
    for limit in (True, 1, 3.5, 9):
        with pytest.raises(ValueError, match="max_execute_steps"):
            AsyncWISEPolicy(policy, max_execute_steps=limit)
    policy.model.config.action.horizon = 1
    with pytest.raises(ValueError, match="horizon"):
        AsyncWISEPolicy(policy)


def test_cancel_queued_request_before_new_command_without_shutting_down_executor(policy, obs):
    class QueuedExecutor(Executor):
        def submit(self, fn, **kwargs):
            self.job = Future()
            return self.job

        def shutdown(self, *args, **kwargs):
            pytest.fail("The wrapper must leave a caller-owned executor open")

    worker = QueuedExecutor()
    with AsyncWISEPolicy(policy, executor=worker) as loop:
        loop.step(tick=0, **obs)
        first = worker.job
        assert loop.step(tick=1, **obs, force_replan=True) is None
        assert first.cancelled() and not worker.job.done()
    assert worker.job.cancelled()


def test_real_worker_never_waits_on_a_running_prediction(policy, obs, monkeypatch):
    predict = policy.predict
    expected = predict(**obs, seed=17)
    started, release = Event(), Event()

    def delayed(**kwargs):
        started.set()
        assert release.wait(timeout=5)
        return predict(**kwargs)

    monkeypatch.setattr(policy, "predict", delayed)
    with AsyncWISEPolicy(policy) as loop:
        try:
            assert loop.step(tick=0, **obs, seed=17) is None
            assert started.wait(timeout=5)
            assert loop.step(tick=1, **obs) is None
            obs["graph"]["nodes"][0]["features"][0] += 10
        finally:
            release.set()
        # Synchronize only in this test, outside the control loop.
        loop._pending.future.result(timeout=5)
        obs["graph"]["nodes"][0]["features"][0] = 0.1
        result = loop.step(tick=2, **obs)
        np.testing.assert_allclose(result.action, expected[2])
        assert not policy.queue
