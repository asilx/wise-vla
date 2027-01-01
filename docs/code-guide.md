# WISE-VLA code guide

Start with [`demo.main`](../src/wise_vla/demo.py). It follows one task, “Move the red cube to the blue tray,” from synthetic observations to a saved policy. In this guide you will inspect a PyTorch batch, trace a gradient and check which action comes out of the execution queue.

[Run the example](#run-the-example) · [Trace a gradient](#3-follow-one-gradient) · [Track an object with RGB-D](#from-rgb-d-to-the-next-graph-snapshot) · [Find the relevant tests](#checkpoints-and-changes-to-the-code)

## Where to start reading

| Question | Open first | Continue with |
|---|---|---|
| What does one training example contain? | [`EpisodeDataset.__getitem__`](../src/wise_vla/data/dataset.py) | [`PolicyCollator.__call__`](../src/wise_vla/data/dataset.py) and [`GraphTensorizer.__call__`](../src/wise_vla/graph.py) |
| Where do images and relations meet? | [`WISEVLA.encode`](../src/wise_vla/model.py) | [`RelationBlock.forward`](../src/wise_vla/nn/graph_encoder.py) |
| How does a command change the action? | [`MetricGoalBatch.features`](../src/wise_vla/metric.py) | [`GoalPoseEncoder.forward`](../src/wise_vla/nn/pose_encoder.py) and [`PolicyContext.for_actions`](../src/wise_vla/model.py) |
| What does the network learn? | [`WISEVLA.forward`](../src/wise_vla/model.py) | [`ActionExpert.forward`](../src/wise_vla/nn/action_expert.py) |
| Where does a predicted chunk become one action? | [`WISEPolicy.act`](../src/wise_vla/policy.py) | `predict`, then [`sample_actions` and `sample_encoded`](../src/wise_vla/model.py) |
| How does a camera update the next prediction? | [`metric_place.rollout`](../src/wise_vla/metric_place.py) | [`fit_rgbd_pose`](../src/wise_vla/rgbd.py) and [`ObjectPoseTracker.update`](../src/wise_vla/tracking.py) |

For the first pass, keep [`model.py`](../src/wise_vla/model.py) open. Both training and sampling call `encode`. Training asks the action expert for a velocity at one sampled time per example. Sampling calls the same expert repeatedly to integrate a whole chunk.

## Run the example

Use the [README setup](../README.md#quick-start-no-gpu-or-model-download) to install PyTorch and the package. From the repository root, run the command below once. It uses a small, randomly initialized backbone and needs no Qwen download. If you already have a demo manifest here, choose a fresh path for both `--output` and `root` in section 1.

```bash
wise-vla-demo --output runs/code-guide --train-steps 6
```

Run the Python blocks in sections 1–5 **in order in one Python session** from the same directory. The six training steps and checkpoint reload serve as a software check on synthetic data.

## 1. Compare the first and last ticks

[`make_demo_dataset`](../src/wise_vla/demo.py) writes four episodes of twelve ticks each. Three episodes go to training and one to validation. At a tick, the dataset reads the current observation and up to eight future actions, starting with the action recorded at that tick.

```python
from pathlib import Path

import numpy as np
import torch

from wise_vla.data.dataset import EpisodeDataset, PolicyCollator
from wise_vla.policy import WISEPolicy

root = Path("runs/code-guide")
policy = WISEPolicy.from_checkpoint(root / "checkpoints/latest.pt", device="cpu")
model = policy.model
cfg = model.config
data = EpisodeDataset(root / "manifest.json", cfg.action.horizon, split="train")
first, last = data[0], data[11]
batch = PolicyCollator(cfg, policy.stats)([first, last])
graph = batch["graph"]
valid = batch["action_mask"]

assert len(data) == 36
assert first["episode_id"] == last["episode_id"]
assert valid.any(dim=-1).sum(dim=1).tolist() == [8, 1]
assert torch.count_nonzero(batch["actions"][~valid]) == 0
print(graph.node_ids[0], first["graph"]["metric_goal"])
```

The last tick has one real action. `valid.any(dim=-1)` collapses the action channels into a per-tick mask. The loss keeps the full mask so individual channels can also be missing. [`fit_stats`](../src/wise_vla/data/normalization.py) counts each recorded tick once, even when it occurs in several overlapping chunks. The collator applies the checkpoint statistics and zeroes padded values after normalization.

| Value | Shape in this batch | Axis meanings |
|---|---|---|
| `batch["state"]` | `[2, 7]` | Batch, state channel |
| `batch["actions"]` and `valid` | `[2, 8, 7]` | Batch, horizon, action channel |
| `batch["vlm_inputs"]["pixel_values"]` | `[2, 1, 3, 64, 64]` | Batch, camera, RGB channel, height, width for the tiny backend |
| `graph.features` | `[2, 2, 16]` | Batch, node, numeric feature |
| `graph.edges` | `[2, 2, 2, 8]` | Batch, source, destination, predicate |
| `graph.node_mask` | `[2, 2]` | True at real nodes |

State and action widths can differ. [`configs/metric_place.yaml`](../configs/metric_place.yaml) uses seven state values and six action channels. Read [`config.py`](../src/wise_vla/config.py) before changing widths or the order of predicates.

## 2. Trace the cube through the graph

`graph.node_ids[0]` contains `["cube", "tray"]`. The demo records a directed `near` edge and separately names the tray as the goal anchor. Inspect the two directions and the action memory.

```python
near = cfg.graph.relations.index("near")
assert graph.edges[0, 0, 1, near].item() == 1
assert graph.edges[0, 1, 0, near].item() == 0

model.eval()
with torch.no_grad():
    context = model.encode(batch["vlm_inputs"], graph)
    memory = context.for_actions("full")

assert context.graph.shape == (2, 3, 64)
assert context.pose_tokens.shape == (2, 2, 64)
assert memory.action_memory.shape == (2, 5, 64)
assert context.pose.roles[0].tolist() == [0, 1]
torch.testing.assert_close(context.pose.residual[0, :3], torch.tensor([1.0, 1.0, 0.5]))
```

**Why five tokens?** [`GraphEncoder.forward`](../src/wise_vla/nn/graph_encoder.py) puts a learned global token before the cube and tray. `PolicyContext.for_actions` appends the current-pose and residual tokens. The cube is node 0 in the edge tensor and token 1 in the graph encoder output. The prediction heads skip the global token, so role indices still address the original nodes.

**Why a residual of `[1, 1, 0.5]`?** The tray is 10 cm ahead along each of the first two base axes and 5 cm higher. [`MetricGoalBatch.features`](../src/wise_vla/metric.py) divides these offsets by `pose_scale = 0.1` metres. The residual's other six entries encode relative rotation and are zero here because the command leaves orientation unconstrained. [`GoalPoseEncoder`](../src/wise_vla/nn/pose_encoder.py) also projects the residual into a vector added to the time and state condition.

### Read the attention calls

[`ObservationProcessor` and the backbones](../src/wise_vla/backbones.py) prepare image and instruction tokens. Node labels use a masked mean of the backbone's token embeddings. Both the tiny backend and Qwen return `VLMFeatures`. Their image preprocessing and sequence lengths differ.

In [`Attention.forward`](../src/wise_vla/nn/attention.py), the query determines which positions receive an update. Keys and values come from `context`, which defaults to the query for self-attention. Each 64-wide token in this example splits into four heads of width 16.

| Call | Queries | Keys and values | What to inspect |
|---|---|---|---|
| `RelationBlock.self_attn` | Graph tokens | Graph tokens | Forward and reverse relation biases change attention scores. Incoming and outgoing messages also change the token values. |
| `RelationBlock.visual_attn` | Graph tokens | Image and instruction tokens | Each node can retrieve visual and language context. |
| `ActionBlock.self_attn` | Noisy action steps | Noisy action steps | Rotary positions encode order. Valid steps can attend to one another in both directions. |
| `ActionBlock.vlm_attn` and `graph_attn` | Action steps | VLM tokens and action memory in separate calls | Each path has its own learned gate. |

## 3. Follow one gradient

Calling `model(**batch)` invokes [`WISEVLA.forward`](../src/wise_vla/model.py) through PyTorch's `nn.Module`. For a normalized demonstration `a`, Gaussian noise `eps` and time `t`, the expert sees `(1 - t) * eps + t * a` and learns to predict `a - eps`. In the source, `time[:, None, None]` changes the shape from `[2]` to `[2, 1, 1]` so PyTorch broadcasts one time per example across all eight steps and seven channels.

Fix the noise and the two times. Disable random relation masking for this experiment so the cube-to-tray edge always reaches the encoder.

```python
torch.manual_seed(7)
noise = torch.randn_like(batch["actions"])
time = torch.tensor([0.25, 0.75])

model.train()
model.zero_grad(set_to_none=True)
result = model(**batch, noise=noise, time=time, mask_relations=False)
result["flow_loss"].backward()

for name, weight in {
    "relation bias": model.graph_encoder.blocks[0].forward_bias,
    "pose projection": model.pose_encoder.residual[0].weight,
    "graph attention": model.action_expert.blocks[0].graph_attn.k.weight,
}.items():
    assert weight.grad is not None and weight.grad.norm().item() > 0
    print(name, weight.grad.norm().item())

assert all(p.grad is None for p in model.backbone.parameters())
assert model.goal_head.readout[-1].weight.grad is None
model.zero_grad(set_to_none=True)
model.eval()
```

The flow loss reaches the graph encoder through the action expert's cross-attention. It also reaches the pose projections. The backbone is frozen. The separate role classifier receives its training signal from `goal_loss`. Calling `backward()` populates gradients and leaves the weights unchanged until an optimizer step.

[`run_training`](../src/wise_vla/train.py) uses `result["loss"]`, the weighted total. It accumulates gradients, clips their norm, steps AdamW and the learning-rate scheduler, and updates an exponential moving average (EMA).

| Returned scalar | Supervision | When it contributes |
|---|---|---|
| `flow_loss` | Flow velocity `a - eps` in normalized action space | Every valid action value |
| `relation_loss` | Original predicate confidences for hidden node pairs | Training with relation masking enabled and a positive weight, when a pair is hidden |
| `target_loss` | `target_id` for the immediate manipulation target | Labelled rows with a positive weight |
| `goal_loss` | Object and optional anchor indices | Valid metric roles with a positive weight |

A goal specified by `relation` follows a unique positive outgoing edge. If training hides that edge, `MetricGoalBatch.resolve` runs on the masked graph. WISE masks the two pose tokens, the residual update and the role labels for that row. This prevents the command from revealing the hidden relation. The demo uses a named `anchor_id`, which resolves independently of `near`.

## 4. Sample twice with the same noise

[`sample_actions`](../src/wise_vla/model.py) encodes the observation once, then delegates to `sample_encoded`. Here the weights have stayed fixed, so you can reuse the evaluation context from section 2. Change only which conditioning paths the action expert receives.

```python
inputs = dict(observation=context, state=batch["state"], noise=noise, action_mask=valid)
full = model.sample_encoded(**inputs, conditioning="full")
uncached = model.sample_encoded(**inputs, conditioning="full", use_kv_cache=False)
graph_only = model.sample_encoded(**inputs, conditioning="graph")

torch.testing.assert_close(full, uncached)
assert full.shape == (2, 8, 7)
assert torch.count_nonzero(full[~valid]) == 0
delta = (full - graph_only)[valid].abs().mean()
print("Mean absolute change in normalized actions", delta.item())
```

In `full` mode the expert receives five tokens in its graph attention memory. In `graph` mode it receives three and loses the residual modulation. `pose` retains the graph-derived geometry while dropping neural graph features. `none` removes both structured paths. All four modes keep the image, instruction and state inputs.

The demo uses three Heun steps. Each step evaluates the velocity at the current point and at a proposed next point, then averages the two velocities. That gives six expert calls per chunk. Changing the solver to Euler gives three. The eight action positions are generated together.

**Which projections can be reused?** Look at [`ActionExpert.project_kv`](../src/wise_vla/nn/action_expert.py). During those six calls, each block reads the same image, text, graph and pose tokens. It projects their keys and values once. The queries depend on the evolving action tokens, so it projects them six times. The [cache tests](../tests/test_kv_cache.py) count those calls with PyTorch forward hooks and compare the two sampling paths.

A nonzero `delta` shows sensitivity to the metric path. [`evaluate`](../src/wise_vla/evaluate.py) also compares predictions against held-out demonstrations. For a measure of task success after repeated observations and actions, see the [closed-loop experiments](validation.md).

## 5. Check what the caller receives

The low-level samples above are normalized tensors. [`WISEPolicy.predict`](../src/wise_vla/policy.py) takes a raw observation, normalizes the state and returns a NumPy chunk in the training dataset's action units. `act` queues the first `execute_steps` rows and returns one row per call.

```python
obs = {key: first[key] for key in ("images", "instruction", "state", "graph")}
policy.reset()
chunk = policy.predict(**obs, seed=42)
action_0 = policy.act(**obs, seed=42)
action_1 = policy.act(**obs, seed=99)

assert chunk.shape == (8, 7)
assert cfg.action.execute_steps == 2
np.testing.assert_allclose(action_0, chunk[0])
np.testing.assert_allclose(action_1, chunk[1])
policy.reset()
```

**Why does the second action match even with seed 99?** The queue already holds it. A seed affects the next sample. Changes to the instruction, effective graph (including the metric command) or work-order scope clear the queue. A new image or state alone leaves it intact. Use `force_replan=True` for an immediate refresh and `reset()` at episode boundaries. [`examples/infer_episode.py`](../examples/infer_episode.py) demonstrates replay.

[`TaskMemory.overlay`](../src/wise_vla/task_memory.py) applies revisioned work orders before the queue check. A `part_of` assignment only appears when both endpoints are visible. The policy removes the training label `target_id` before comparing observations. To propose the command's subject and anchor, call `ground_goal` with a trained role head and supply the numeric offset separately.

**What if prediction takes five control ticks?** Follow [`AsyncWISEPolicy.step`](../src/wise_vla/async_policy.py) for time-indexed actions. Read `_check_context` first, then `_poll`. If the observation came from tick 10 and the result arrives at tick 15, the first usable action is row 5. The [timing guide](async-inference.md) explains when this is appropriate and how to reproduce a command change during inference.

## From RGB-D to the next graph snapshot

This standalone example starts with five known landmark matches. Four corners lie on a plane one metre from a camera aligned with the robot base. The centre has a bad depth reading. After the first visual estimate, the hand moves one centimetre along x while the object is occluded.

```python
import numpy as np

from wise_vla import ObjectPoseTracker, fit_rgbd_pose
from wise_vla.graph import WorldGraph

landmarks = [
    [-0.02, -0.02, 0], [0.02, -0.02, 0], [0.02, 0.02, 0],
    [-0.02, 0.02, 0], [0, 0, 0],
]
pixels = [[8, 8], [12, 8], [12, 12], [8, 12], [10, 10]]
depth = np.full((21, 21), 1000, dtype=np.uint16)
depth[10, 10] = 1200
visual = fit_rgbd_pose(
    landmarks, pixels, depth, intrinsics=(100, 100, 10, 10),
    base_from_camera=[0, 0, 0, 0, 0, 0, 1], depth_scale=0.001,
)
assert visual is not None
np.testing.assert_allclose(visual[:3], [0, 0, 1], atol=1e-6)

tracker = ObjectPoseTracker(max_occlusion=0.5)
hand = [0, 0, 1.04, 0, 0, 0, 1]
tracker.update(timestamp=0.0, holding=True, hand_pose=hand, visual_pose=visual)
hand[0] = 0.01
pose = tracker.update(timestamp=0.1, holding=True, hand_pose=hand)
assert tracker.source == "kinematic"
np.testing.assert_allclose(pose[:3], [0.01, 0, 1], atol=1e-6)

world = WorldGraph()
world.upsert_node(
    "cube", label="red cube", node_type=1, position=pose[:3],
    quaternion=pose[3:], timestamp=0.1,
)
print(world.snapshot(0.1)["nodes"][0]["features"][:3])
assert tracker.update(timestamp=0.6, holding=True, hand_pose=hand) is None
```

[`fit_rgbd_pose`](../src/wise_vla/rgbd.py) lifts matched pixels through the camera calibration and calls [`fit_visual_pose`](../src/wise_vla/tracking.py). RGB-D fitting defaults to robust consensus, while direct 3D fitting defaults to an all-point RMS check. The robust fit requires at least four inliers and a strict majority of usable matches. See the [camera contract](metric-pose.md#use-calibrated-rgb-d-matches) for units and frame conventions.

The tracker measures the timeout from the last visual update. Kinematic updates cannot extend it. Loss of contact or a missing hand pose also breaks the attachment. When the estimate expires, remove the stale node with `world.remove_node("cube")` and wait for a new estimate before requesting an action that depends on it. The application supplies the landmark correspondences, calibration and contact signal. [`metric_place.rollout`](../src/wise_vla/metric_place.py) shows the complete simulated feedback loop.

## Checkpoints and changes to the code

[`checkpoint.py`](../src/wise_vla/checkpoint.py) saves the model configuration, normalization and weights. The tiny backbone is included. A frozen Qwen backbone is reconstructed from the configured model and revision. By default, `WISEPolicy.from_checkpoint` uses EMA weights when available.

- To continue an interrupted run, use `--resume` with a training checkpoint. This restores optimizer, scheduler, EMA, random state and sampling position.
- To start a new training stage, use `--init-from` and a fresh output directory. This reuses the deployed weights and normalization and starts a new optimization schedule. See [training](training.md) and [v1 migration](metric-pose.md#migrate-a-v1-checkpoint).

Use the tests as small, executable examples when changing one part of the system.

| Change | Read alongside the implementation | Check |
|---|---|---|
| Recording or robot schema | [Dataset format](data.md) and [LeRobot import](../src/wise_vla/data/lerobot.py) | [Episode boundaries, masks and statistics](../tests/test_data_and_training.py) |
| Attention or the flow solver | [Attention](../src/wise_vla/nn/attention.py) and [action expert](../src/wise_vla/nn/action_expert.py) | [Gradients, padding and solver direction](../tests/test_model.py) |
| Goal frames or assignment changes | [Rigid transforms](../src/wise_vla/geometry.py) and [goal resolution](../src/wise_vla/metric.py) | [Pose and role tests](../tests/test_metric_pose.py) and [work-order tests](../tests/test_task_memory.py) |
| Camera or tracker adapter | [RGB-D lifting](../src/wise_vla/rgbd.py) and [tracking](../src/wise_vla/tracking.py) | [Calibration and outliers](../tests/test_rgbd.py) and [closed-loop feedback](../tests/test_metric_place.py) |
| Background prediction and action deadlines | [Timing guide](async-inference.md) and [async policy](../src/wise_vla/async_policy.py) | [Delay, invalidation and worker tests](../tests/test_async_policy.py) |

Run a focused check from the repository root with the development dependencies installed.

```bash
python -m pytest -q tests/test_model.py tests/test_metric_pose.py tests/test_rgbd.py tests/test_metric_place.py
```
