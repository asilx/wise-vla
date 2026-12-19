# How WISE uses a metric goal

Consider “align the part 3 cm above its assigned fixture, turned 90° about the fixture's z axis.” The work order determines **which fixture**. A rigid transform specifies **where and how to align the part**. The action expert receives both graph context and the motion still required. A new object measurement after execution changes that motion even if the hand followed its plan exactly.

This is Grounded Forge's independent PyTorch adaptation of [Metric-VLA, Li et al., 2026](https://arxiv.org/abs/2611.37830), especially the pose features and conditioning in §3.3. WISE keeps Qwen3-VL, its graph transformer and its flow policy. The goal head identifies graph nodes. Applications supply numeric literals, calibrated observations and contact. The upstream RGB-D networks, language-to-number parser, tracker filter and policy weights are outside this implementation. [Original project](https://colin-de.github.io/Metric-VLA/)

## What to pass in each observation

Add a `metric_goal` inside the ordinary `graph` dictionary. For the example above, include the part and fixture nodes and a positive `part_of` edge from the part to the assigned fixture. The new field has this value.

```json
{
  "object_id": "part",
  "relation": "part_of",
  "position": [0.0, 0.0, 0.03],
  "quaternion": [0.0, 0.0, 0.70710678, 0.70710678]
}
```

| Command | Interpretation |
|---|---|
| `object_id` and `position`, without a reference | Fixed object goal in the robot base frame. |
| `object_id` and `anchor_id` | Compose the offset with this named node's current pose. |
| `object_id` and `relation` | Resolve exactly one positive outgoing edge of this type, then compose the offset with the destination's current pose. |

- Use metres, right-handed frames and quaternions in **xyzw** order. An anchored position defaults to zero. Omitting `quaternion` leaves orientation unconstrained. Giving `[0, 0, 0, 1]` explicitly requests alignment with the reference axes, or the base axes for a fixed goal.
- Optional `observer_pose` is the observer's pose in the base frame as `[x,y,z,qx,qy,qz,qw]`. It defaults to identity. It defines the frame of the current-pose token. Anchor offsets always use the anchor's axes.
- Each referenced node starts with its base-frame xyz and xyzw features. Use unit quaternions with a consistent sign for the raw graph features. The metric path normalizes quaternions and is invariant to their sign. With the standard 16 features, confidence must be positive and normalized age within `[0,1]`. A custom feature schema must enforce its own freshness policy.
- Omitting `metric_goal` preserves ordinary graph-conditioned inference, including on empty graphs. A supplied but unresolved command raises an error at tensorization. Expired nodes, ambiguous assignments, unknown fields and degenerate quaternions are rejected. Replanning after withdrawal discards the queued actions.
- `target_id` is a separate training label for the **immediate** manipulation target. It might change from the part to a tray at grasp time. The commanded object stays the part. No future measured pose is needed.

The same dictionary works in native episodes, LeRobot graph annotations, the stateless HTTP endpoint and `WorldGraph.snapshot(t, metric_goal=cmd)`. For revocable work orders use `relation` and pass the same `TaskMemory` into `policy.act` on every tick. A named anchor follows that node even if an order changes.

## Establish the command once

When an operator names an object and specifies a displacement, freeze the goal at command time. Reapplying the displacement to each fresh observation would move the goal continuously.

```python
from wise_vla import displacement_goal

cmd = displacement_goal(
    "part", start_pose=[0.4, 0.1, 0.2, 0, 0, 0, 1],
    translation=[0.10, 0, 0], quaternion=[0, 0, 0, 1],
)
# cmd["position"] is approximately [0.5, 0.1, 0.2].
# The identity rotation increment preserves the initial orientation.
```

Both increments use the observer axes. Supply `observer_pose` for a calibrated observer. The helper rotates the translation into the base frame and conjugates the angular increment before applying it to the initial orientation.

If the IDs are unknown, a **trained** `GoalPoseHead` can propose them from an instruction, images and graph. With a trained `WISEPolicy`, a `WorldGraph` named `world` and an active work order named `memory`, use the following pattern.

```python
cmd = policy.ground_goal(
    images=images, instruction=instruction, graph=world.snapshot(t),
    task_memory=memory, relation="part_of",
    position=[0, 0, 0.03], quaternion=[0, 0, 0.70710678, 0.70710678],
)
# Inspect the proposed subject. On each tick, refresh world, images and state.
action = policy.act(
    images=images, instruction=instruction, state=state,
    graph=world.snapshot(t, metric_goal=cmd), task_memory=memory,
)
```

Without `relation`, `ground_goal` returns the highest-scoring distinct subject/anchor pair by ID. With `relation`, only subjects with a unique matching edge are eligible and the returned goal keeps the predicate live. For a start-relative move, `policy.ground_displacement(..., translation=..., quaternion=...)` predicts only the subject and freezes the base goal. These methods ignore input `target_id` and any existing `metric_goal`. They propose roles, without certifying that the instruction was understood. `predict` and `act` never invent metric commands from image/text alone.

## Follow the tensors

1. [GraphTensorizer](../src/wise_vla/graph.py) converts stable IDs into indices. [MetricGoalBatch](../src/wise_vla/metric.py) resolves predicates against the edges visible **after** training-time relation masking. If the defining edge was hidden, both tokens, their modulation and role supervision are masked on that row.
2. [Rigid transforms](../src/wise_vla/geometry.py) compose an anchored goal as `T_goal = T_anchor T_offset`. Let `T_cur` be the object's base-frame pose and `T_obs` the observer pose. Write `T_obs⁻¹ T_cur = (R_o, p_o)`. Let `r(R)` stack the first two columns of `R − I`. The default length scale `s = model.action.pose_scale` is 0.1 m.
3. The current vector is `[p_o / s, r(R_o)]`. The residual is `[(p_goal − p_cur) / s, r(R_goal R_curᵀ)]`. Both have 9 entries. The residual is in base axes. Its last six entries are zero when orientation is unconstrained.
4. [GoalPoseEncoder](../src/wise_vla/nn/pose_encoder.py) maps each vector to a separate width-`D` token. A third MLP maps the residual to a width-`D` modulation vector. [PolicyContext.for_actions](../src/wise_vla/model.py) appends the two tokens to the graph keys and values after graph encoding. Every [action block](../src/wise_vla/nn/action_expert.py) also receives the modulation through the time/state condition. The action shape stays `[B,H,A]`.
5. The graph-conditioned role head scores the observed nodes before the pose tokens are appended. Its cross entropy uses available subject and reference indices from the command. The flow loss trains the pose encoder and action expert. At inference, discrete role selection happens at command time. Every replan recomputes geometry from current observations.

## Track through a brief occlusion

Use measured simulator/robot poses directly, or fit a rigid transform to calibrated point correspondences. The CPU helper uses Horn's unit-quaternion fit. By default, `fit_visual_pose` fits all matched 3D points and returns `None` for fewer than three points, degenerate geometry or RMS error above the configured threshold. Set `robust=True` to reject outliers with the consensus rule below.

```python
from wise_vla import ObjectPoseTracker, fit_visual_pose

tracker = ObjectPoseTracker(max_occlusion=0.5)  # one instance per object
# Repeat with each synchronized measurement, in seconds.
visual = fit_visual_pose(object_points, base_points) if tracks_available else None
pose = tracker.update(
    timestamp=t, visual_pose=visual, hand_pose=measured_hand_pose, holding=in_contact,
)
if pose is None:
    world.remove_node("part")
else:
    world.upsert_node("part", label="part", node_type=1,
                      position=pose[:3], quaternion=pose[3:], timestamp=t)
```

On visual contact the tracker stores `T_hand⁻¹ T_part`. During bounded visual loss it propagates this transform with the measured hand. New visual evidence corrects slip. Release, missing hand data or timeout breaks the attachment. Reset the tracker and policy between episodes. Keep relations and observation confidence up to date in the adapter. If the object is unavailable, retain the pending command and wait for a fresh estimate before requesting another action.

## Use calibrated RGB-D matches

When a matcher supplies pixel coordinates, use [fit_rgbd_pose](../src/wise_vla/rgbd.py) in place of the visual measurement above. Provide a row of object-frame coordinates in metres for each matched pixel. The matcher, camera calibration and registration of depth to the rectified colour image are external inputs.

```python
from wise_vla import fit_rgbd_pose

visual = fit_rgbd_pose(
    object_points,  # [N, 3] landmark positions in the same frame as the commanded object
    pixels,         # [N, 2] corresponding (u, v) pixel coordinates
    depth_mm,       # [H, W] optical-axis depth aligned to the colour image
    intrinsics=(600, 600, 319.5, 239.5),  # example fx, fy, cx, cy in pixels
    base_from_camera=[0.4, 0, 1.05, 1, 0, 0, 0],  # example camera pose in base, xyz + xyzw
    depth_scale=0.001,  # metres per raw unit, use 1.0 for metre depth
    max_rms_m=0.005,
)
pose = tracker.update(
    timestamp=t, visual_pose=visual, hand_pose=measured_hand_pose, holding=in_contact,
)
```

For each pixel, the helper reads the nearest depth sample and keeps the subpixel ray. With optical axes right, down and forward, the camera point is `[(u-cx) z/fx, (v-cy) z/fy, z]`. The camera pose transforms this point into the robot base frame. Out-of-image pixels, nonfinite or nonpositive depth and ambiguous matches sharing a landmark or depth sample drop out together with their paired coordinates.

The default RGB-D fit scores non-collinear triples, then refits the largest consensus by least squares. It tests every triple for up to nine valid matches and draws 96 triples with a fixed local seed for larger sets. The fit needs **at least four inliers and a strict majority** of the remaining matches within `max_rms_m` (5 mm by default) after refitting. Use `robust=False` for the original all-point RMS check. A failed fit returns `None` so the tracker can bridge a short gap. Bad calibration or a consistent but incorrect set of matches can still produce a plausible pose.

Run the [paired RGB-D experiment](validation.md#rgb-d-pose-feedback-2026-12-19) to see how visual updates change the graph after a slip. The adapter runs before graph construction and uses the existing checkpoint format.

## Train and compare

Use the [CPU recipe](../README.md#train-six-degree-of-freedom-placement) for an end-to-end example and the [validation record](validation.md#metric-object-placement-2026-12-06) for measured errors. `model.action.condition_on_pose` defaults to true. `model.graph.goal_loss_weight` controls role supervision (default 0.1). Set it to zero to train on explicit goals without fitting the role head. A dataset without metric commands supplies no training signal for either new head.

| `conditioning` in `sample_actions` or `policy.predict` | Neural graph attention and optional target readout | Pose tokens and modulation |
|---|---|---|
| `full` | On | On when supplied |
| `graph` | On | Off |
| `pose` | Off | On when supplied |
| `none` | Off | Off |

All four retain the VLM and state. `pose` still uses graph-derived geometry. `ablate_graph=True` in `sample_actions` selects `none`. Offline evaluation reuses the same observation encoding and noise, reporting normalized action MSE by mode on the metric-labelled subset. Closed-loop evaluation measures the physical terminal error separately.

## Migrate a v1 checkpoint

- Inference automatically recognizes payloads without the pose flag and instantiates the original network. To resume a v1 run, set `model.action.condition_on_pose: false` and retain the original training plan.
- To add metric conditioning, use a new output directory, the original embodiment and model settings, and `model.action.condition_on_pose: true`. Train with `wise-vla-train --config new-stage.yaml --init-from old/latest.pt`.
- The stage inherits normalization and deployed weights, using EMA when present. Only the new role and pose layers start fresh. Resume continues to require a matching architecture. The [v1 branch](https://github.com/asilx/wise-vla/tree/v1) contains the original implementation.
