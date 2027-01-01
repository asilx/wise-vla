"""Count available control ticks under a simulated, fixed inference delay."""

import argparse
import json
from concurrent.futures import Executor, Future
from math import ceil

import numpy as np
import torch

from wise_vla import WISEVLA
from wise_vla.async_policy import AsyncWISEPolicy
from wise_vla.data.normalization import NormalizationStats
from wise_vla.demo import tiny_config
from wise_vla.metric_place import Scene
from wise_vla.policy import WISEPolicy


class DelayedExecutor(Executor):
    """Run a real tiny prediction, then expose its result only at the simulated deadline."""

    def __init__(self, delay):
        self.delay = delay
        self.pending = None
        self.chunks = {}

    def advance(self, tick):
        self.tick = tick
        if self.pending is not None and tick == self.started + self.delay:
            self.pending.set_result(self.chunks[self.started])
            self.pending = None

    def submit(self, fn, **kwargs):
        assert self.pending is None
        self.started = self.tick
        self.chunks[self.tick] = fn(**kwargs)
        self.pending = Future()
        self.pending.set_running_or_notify_cancel()
        return self.pending


def serial_ticks(ticks, delay, switch_at, horizon, interval):
    """Idealized serial schedule with the same deadlines and no overlap."""
    available = {}
    start = 0
    while start < ticks:
        ready = start + delay
        stop = min(ready + interval, start + horizon, ticks)
        if start < switch_at:
            stop = min(stop, switch_at)
        for tick in range(ready, stop):
            available[tick] = start
        # A request already running at a command change still occupies the worker.
        start = max(ready, stop)
    return available


def simulate(policy, observations, ticks, delay, switch_at, limit):
    clock = DelayedExecutor(delay)
    available = {}
    with AsyncWISEPolicy(policy, max_execute_steps=limit, executor=clock) as loop:
        for tick in range(ticks):
            clock.advance(tick)
            obs = observations[int(tick >= switch_at)]
            result = loop.step(tick=tick, **obs, seed=tick)
            if result is None:
                continue
            start = result.observation_tick
            if start < switch_at <= tick:
                raise AssertionError("Action from a superseded command")
            np.testing.assert_array_equal(result.action, clock.chunks[start][tick - start])
            available[tick] = start
    return available


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hz", type=int, default=20)
    parser.add_argument("--delay-ms", type=int, default=250)
    parser.add_argument("--ticks", type=int, default=80)
    parser.add_argument("--switch-at", type=int, default=37)
    parser.add_argument("--max-execute-steps", type=int, default=5)
    args = parser.parse_args()
    if min(args.hz, args.delay_ms) <= 0 or not 0 < args.switch_at < args.ticks:
        parser.error("Use a positive rate and delay, and a switch inside the run")
    delay = ceil(args.hz * args.delay_ms / 1000)

    torch.set_num_threads(1)
    torch.manual_seed(42)
    config = tiny_config()
    config.action.horizon = 16
    config.action.execute_steps = 4
    stats = NormalizationStats([0.0] * 7, [1.0] * 7, [0.0] * 7, [1.0] * 7)
    policy = WISEPolicy(WISEVLA(config), stats)
    scene = Scene.sample(42, "test", 0)
    observations = [
        scene.observe(scene.start, scene.start, scene.command(sign)[1]) for sign in (1, -1)
    ]
    horizon, interval = config.action.horizon, config.action.execute_steps
    if not interval < args.max_execute_steps <= horizon:
        parser.error("Use an extended execution limit between 5 and 16")
    schedule = (args.ticks, delay, args.switch_at)
    rows = {"serial": serial_ticks(*schedule, horizon, interval)}
    for limit in (interval, args.max_execute_steps):
        rows[f"async_limit_{limit}"] = simulate(policy, observations, *schedule, limit)

    report = {
        "simulated": True,
        "horizon": horizon,
        "execute_steps": interval,
        "delay_ticks": delay,
        **vars(args),
        "schedules": {},
    }
    for label, available in rows.items():
        report["schedules"][label] = {
            "available_ticks": len(available),
            "missing_ticks": args.ticks - len(available),
            "first_tick_after_switch": next((t for t in available if t >= args.switch_at), None),
            "oldest_row": max((t - start for t, start in available.items()), default=None),
        }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
