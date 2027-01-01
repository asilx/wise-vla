# Asynchronous action chunks

A 20 Hz control loop advances every 50 ms. If a prediction takes 250 ms, five ticks pass while it runs. [`AsyncWISEPolicy`](../src/wise_vla/async_policy.py) lets the caller keep using valid rows of a previous prediction during that time. The model, weights, normalization, action bounds and synchronous `WISEPolicy.act` API stay unchanged.

**Check the [action convention](data.md#stateaction-semantics) first.** Each row must make sense at its scheduled time even if earlier rows were skipped. A stream of absolute setpoints can meet this requirement if the controller can also handle jumps between plans. A sequence of relative displacements, a one-shot grasp event or a trajectory that relies on every previous move generally cannot. Keep sequential execution for those tasks, including the repository's incremental placement controller. The wrapper does not infer which steps the robot actually executed.

## Use the control clock

Pass a dedicated, loaded [`WISEPolicy`](../src/wise_vla/policy.py) and observations from one adapter. The adapter supplies an integer tick and a dictionary with `images`, `instruction`, `state` and `graph`. The two callbacks below belong to the adapter.

```python
from wise_vla.async_policy import AsyncWISEPolicy


def run_episode(policy, observations, handle_gap, handle_candidate, **options):
    with AsyncWISEPolicy(policy, **options) as loop:
        for tick, obs in observations:
            result = loop.step(tick=tick, **obs)
            if result is None:
                handle_gap(tick)
            else:
                handle_candidate(result.action, result.tick, result.observation_tick)
```

- Use the same time step as the demonstrations. Supply a current observation at its control tick. If two periods were missed, jump the counter accordingly. Repeated or decreasing ticks raise an error. Call `reset()` between episodes to restart the clock.
- A prediction requested at tick `s` supplies row `t - s` at tick `t`. The returned `TimedAction` contains a copy in dataset units and exposes that row number as `age_steps`. A chunk of length `H` expires at `s + H`, even if inference has just finished. At least two rows are required because results are first polled on the next call.
- The first call returns `None`. A gap also occurs if the previous plan expired or was invalidated and no valid replacement is ready. Define the robot-specific response to a gap or exception before connecting a controller. This package issues no hardware commands and never automatically repeats the last action.
- One worker runs `WISEPolicy.predict`. The control thread checks context, polls completed work and snapshots the inputs for a new request. Use decoded PIL images and CPU state and graph data. Input copying, graph validation and thread scheduling all take time. This API gives no hard real-time guarantee.
- Call `step` from a single thread and give the worker exclusive use of the policy. The seed applies only when a new prediction starts. Exceptions from a current prediction, including action-bound violations, clear the active plan and propagate on the next poll. Leaving the context waits for the owned worker to finish. An injected executor, such as the simulated clock in the example, remains caller-owned.

## Set the execution limit

The checkpoint's `execute_steps` value `K` sets the interval between requests in a stable scene. At most one request can run. If the worker is still busy after `K` ticks, the next submission uses the latest observation when the worker becomes available. Intermediate frames never accumulate in a queue.

By default each accepted plan can supply at most `K` consecutive control ticks. To allow an extra tick during a slow refresh, set `max_execute_steps=5` for a policy with `K=4` and `H=16`. The limit must lie between `K` and `H`. A fresh result replaces its predecessor immediately. A larger limit permits older predictions and needs separate validation for the task.

For a fixed five-tick delay, the first request starts at tick 0. The next request starts at tick 5.

| Control tick | Limit 4 | Limit 5 |
|---|---|---|
| 0–4 | No result yet | No result yet |
| 5–8 | Rows 5–8 from tick 0 | Rows 5–8 from tick 0 |
| 9 | Gap | Row 9 from tick 0 |
| 10 | Row 5 from tick 5 | Row 5 from tick 5 |

Even with a longer limit, a delay of 16 ticks or more leaves no usable row in this example. The wrapper cannot make a slow encoder meet a deadline by itself.

## Handle graph changes

The default comparison uses the same effective graph as `WISEPolicy.act`. A new instruction, graph change, [work-order scope or assignment change](architecture.md#work-order-memory), or `force_replan=True` retires both active and pending output **before** checking for a ready result. A running prediction may still occupy the worker. Its result stays obsolete even if the previous command returns. The caller can pass `task_memory=order` to each step. Each submission captures the resolved edges and ignores the training label `target_id`. A new image or state alone does not invalidate a plan.

A live tracker can update poses, image boxes and normalized ages every tick. Strict matching may then retire every prediction. For the standard 16-field graph, the following example allows up to 5 mm of translation and 2 degrees of rotation per node.

```python
from math import radians
from wise_vla.async_policy import TrackingTolerance

tolerance = TrackingTolerance(translation_m=0.005, rotation_rad=radians(2))
run_episode(policy, observations, handle_gap, handle_candidate, tracking_tolerance=tolerance)
```

Choose tolerances from the task's error budget. Each pose is checked against the observation that produced **each** plan. If the part moves 4 mm per tick with a 10 mm tolerance, a plan from tick 0 becomes invalid at tick 3. A pending plan from tick 2 is still within tolerance. Quaternion signs are equivalent.

This option validates the graph on the control thread and requires fresh poses for all visible nodes. Image boxes and valid ages can change. Node identity, ordering, labels, types, sizes, confidence, relations and metric commands still have to match. Every new prediction receives the complete current graph. Use `force_replan=True` for any other event that invalidates the action stream.

## Replay a delayed goal change

```bash
python examples/benchmark_async_policy.py --hz 20 --delay-ms 250
python examples/benchmark_async_policy.py --hz 20 --delay-ms 800
```

The [example](../examples/benchmark_async_policy.py) releases tiny-model predictions on a simulated clock. See the [results and assumptions](validation.md#asynchronous-action-availability-2027-01-01) and the [regression tests](../tests/test_async_policy.py).
