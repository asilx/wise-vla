# WISE-VLA

**World-Informed Structured Embodied Vision-Language-Action** — a PyTorch policy for Grounded Forge.

WISE-VLA combines **pretrained Qwen3-VL**, a **directed knowledge graph** and a **flow-matching action expert**. For a command such as “align this part 3 cm above its assigned fixture,” the graph resolves the assignment. Before each action chunk, the policy recomputes how far the part must still move and turn.

**`main` (0.2.0)** includes an independent PyTorch adaptation of [Metric-VLA](https://arxiv.org/abs/2611.37830). The [`v1` branch](https://github.com/asilx/wise-vla/tree/v1) preserves the original architecture. [Read the metric guide](docs/metric-pose.md) for the input format, equations, code walkthrough and checkpoint migration.

This repository contains a trainable research implementation, a complete dataset-to-inference workflow, tests, and a runnable CPU demo. **It does not contain trained robot-policy weights or measured robot success rates.** The offline `tiny` backbone is randomly initialized and exists for software validation only.

**[Read the code guide](docs/code-guide.md)** to trace a PyTorch batch from the cube-and-tray demo through graph attention, pose conditioning, backpropagation and action sampling. The guide also includes a standalone RGB-D tracking example.

## Architecture

```mermaid
flowchart TD
    O["Camera images + instruction"] --> V["Pretrained Qwen3-VL"]
    W["Object poses and directed relations"] --> G["Graph transformer"]
    W --> R["Resolve command and remaining motion"]
    G -->|"Optional role prediction"| R
    L["Requested distance and orientation"] --> R
    V -->|"Visual context + label embeddings"| G
    V --> A["Flow-matching action transformer"]
    G -->|"Graph tokens"| A
    R -->|"Two pose tokens and modulation"| A
    S["Robot state + noisy action chunk + time"] --> A
    A --> C["Continuous action chunk"]
    C -->|"Execute prefix and re-observe"| W
```

- Multi-camera RGB and language are encoded by Qwen3-VL. Its weights are frozen by default.
- Nodes carry geometry, object type, confidence, age, a bounding box, and semantic label embeddings from the VLM's token embedding table.
- Each graph block uses forward/reverse relation attention biases, typed relation messages, and visual cross-attention. Multiple predicates can connect the same ordered pair.
- Every action block directly cross-attends to graph tokens and VLM tokens. Action attention uses RoPE, QK normalization, RMSNorm, SwiGLU, and time/state conditioning with adaptive modulation. The optional `model.action.condition_on_target` path also conditions each action on the numeric attributes of the predicted target.
- A metric command supplies an absolute pose or an offset from a graph reference. The current object pose and residual become attention tokens. The residual also modulates every action block. Metric inputs are optional per observation.
- Training combines conditional flow matching with optional relation, immediate-target and goal-role supervision.
- Inference encodes the observation once per chunk and reuses each action block's visual and graph keys and values across Euler or Heun evaluations. A policy wrapper supports receding-horizon execution and replans when the graph or instruction changes.

See [architecture and equations](docs/architecture.md), [data format](docs/data.md), and [training](docs/training.md).

Planning data collection for a new robot? Start with [what to collect for pre-training and post-training](docs/pretraining-and-posttraining-data.md). It covers aligned robot commands, causal knowledge-graph annotations, expert takeovers and how to split recordings across stages.

## Quick start: no GPU or model download

Python 3.10–3.12 is covered by the project configuration; Python 3.10 and 3.12 are the CI targets. Install a suitable PyTorch build first.

```bash
git clone https://github.com/asilx/wise-vla.git
cd wise-vla
python -m venv .venv
source .venv/bin/activate
pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
pip install -e '.[dev]'
pytest -q
wise-vla-demo --output runs/demo --train-steps 20
```

The demo writes synthetic RGB observations and graph annotations, trains the small policy, saves/reloads a checkpoint, evaluates a held-out synthetic episode, and produces an `[8, 7]` action chunk. It refuses to overwrite an existing demo dataset; use a new output path for another run.

```bash
python examples/infer_episode.py \
  --checkpoint runs/demo/checkpoints/latest.pt \
  --manifest runs/demo/manifest.json --frames 5
```

## Train six-degree-of-freedom placement

This CPU experiment starts with the part already held. Two commands share each starting scene, image, work order and instruction. They request opposite translations and rotations in the assigned fixture's frame. Rollouts measure terminal pose error and include an in-hand slip with brief occlusions.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
wise-vla-metric-place generate --output runs/metric-place/data
wise-vla-train --config configs/metric_place.yaml
wise-vla-metric-place evaluate --checkpoint runs/metric-place/policy/latest.pt \
  --scenes 64 --split test --output runs/metric-place/rollouts.json
```

Two tiny policies trained on nominal demonstrations averaged **2.98 mm and 1.34°** terminal error over 256 nominal trials. The benchmark uses simulated geometry and structured numeric commands. [Results, ablations and limits](docs/validation.md#metric-object-placement-2026-12-06)

To test pose feedback after an in-hand slip, reuse the checkpoint with `--rgbd`. The experiment projects known landmarks into a synthetic depth image. It compares clean matches with two ways of handling missing depth and swapped correspondences. [Camera inputs](docs/metric-pose.md#use-calibrated-rgb-d-matches) · [Measured results](docs/validation.md#rgb-d-pose-feedback-2026-12-19)

```bash
wise-vla-metric-place evaluate --checkpoint runs/metric-place/policy/latest.pt \
  --rgbd --scenes 64 --split test --output runs/metric-place/rgbd.json
```

## Measure graph use in closed loop

Two closed bins and a cursor appear in a simulated overhead view. The instruction is always “Reach the closed bin containing the part.” Each test layout is run twice, once per possible bin. Only the destination of the graph's `inside` edge tells the policy where to go. A second pair of rollouts removes that edge and preserves the nodes and initial observations.

If you already have `runs/graph-reach/data/manifest.json` from the original experiment, start with the training command to reuse those demonstrations.

```bash
export OMP_NUM_THREADS=1
wise-vla-graph-reach generate --output runs/graph-reach/data
wise-vla-train --config configs/graph_reach.yaml
wise-vla-graph-reach evaluate --checkpoint runs/graph-reach/target-conditioned/latest.pt \
  --pairs 64 --seed 2026 --output runs/graph-reach/target-conditioned/rollouts.json
```

The CPU recipe enables predicted-target conditioning and uses the tiny backbone with 32 training layouts (64 demonstrations). The generator also writes eight validation layouts. Evaluation samples a separate test set. The report gives success per episode and the fraction of layouts on which the policy reaches **both** correct goals when the relation switches. [Matched baseline and target-conditioned rollouts](docs/validation.md#predicted-target-conditioning-2026-11-25)

## Post-train on expert recoveries

From the checkpoint above, roll out the policy on the training layouts and collect expert trajectories starting at positions the policy actually visited. Each trajectory contains the expert's commands from takeover onward. The new manifest includes nominal replay and a separate validation split.

```bash
BASE=runs/graph-reach/target-conditioned/latest.pt
wise-vla-graph-reach collect-corrections --checkpoint "$BASE" --output runs/graph-reach/corrections
wise-vla-train --config configs/graph_reach_posttrain.yaml --init-from "$BASE"
wise-vla-graph-reach evaluate --checkpoint runs/graph-reach/posttrained/latest.pt \
  --pairs 64 --seed 20261127 --output runs/graph-reach/posttrained/rollouts.json
```

The fine-tuning stage inherits the deployed weights and normalization and starts its own optimizer schedule. The same trainer accepts a WISE manifest of human expert takeovers on a robot. [Matched closed-loop results](docs/validation.md#corrective-post-training-2026-11-27)

## Train a graph-conditioned pick-and-place policy

A part belongs to one of two visually identical kit trays. WISE predicts planar motion and the gripper command from the top camera, proprioception and a live graph. A placement counts when the gripper releases a held part in the assigned tray. In the disturbed trials the part slips from the closed gripper during transport. The policy can observe the loss of contact and pick the part up again.

```bash
export OMP_NUM_THREADS=1
wise-vla-pick-place generate --output runs/pick-place/nominal
wise-vla-train --config configs/pick_place.yaml
wise-vla-pick-place generate --with-recoveries --output runs/pick-place/mixed
wise-vla-train --config configs/pick_place_posttrain.yaml --init-from runs/pick-place/base/latest.pt
wise-vla-pick-place evaluate --checkpoint runs/pick-place/posttrained/latest.pt \
  --pairs 64 --seed 20261128 --output runs/pick-place/posttrained/rollouts.json
```

The evaluator repeats each scene with both work orders and with the assignment edge removed. The report includes grasp, slip, regrasp and placement counts. The CPU recipe predicts one action per observation and uses the tracked gripper as the reference for target position. [Task and dataset contract](docs/training.md#pick-and-place-protocol) · [Measured results](docs/validation.md#pick-and-place-with-slip-recovery-2026-11-29)

## Give the robot a work order once

An operator can assign a part to a tray before the robot picks it up. Pass the same `TaskMemory` to the policy on later control ticks. A newer revision can redirect the part to another tray. The camera, tracked geometry and contact relation still come from each observation.

```python
from wise_vla import TaskMemory
from wise_vla.policy import WISEPolicy

policy = WISEPolicy.from_checkpoint("runs/pick-place/posttrained/latest.pt")
order = TaskMemory("job-17")
key = dict(scope="job-17", source="part", relation="part_of")
order.update(**key, target="kit0", revision=1)

# observation comes from the robot adapter on each control tick.
action = policy.act(**observation, task_memory=order)

# A later operator message arrives before the next control tick.
order.update(**key, target="kit1", revision=2)
action = policy.act(**next_observation, task_memory=order)
```

Run a paired comparison with one-time assignments, slips and mid-episode reassignments using the checkpoint from the preceding recipe.

```bash
wise-vla-pick-place evaluate-memory --checkpoint runs/pick-place/posttrained/latest.pt \
  --pairs 64 --seed 20261130 --output runs/pick-place/posttrained/memory.json
```

The JSON records each issued order, its control step and the tray used to score the placement. [Work-order semantics and persistence](docs/architecture.md#work-order-memory) · [Measured comparison](docs/validation.md#sparse-and-revised-work-orders-2026-11-30)

## Train on a LeRobot recording

Import complete episodes from a local LeRobot v3.0 dataset. This SO-100 example uses two cameras, six state and action channels, and the small CPU policy.

```bash
pip install -e '.[lerobot]'
wise-vla-import-lerobot data/so100-source data/so100-wise --train-episodes 0 --val-episodes 1
wise-vla-train --config configs/so100_smoke.yaml
wise-vla-eval --checkpoint runs/so100-smoke/latest.pt --manifest data/so100-wise/manifest.json --split val --device cpu --batch-size 8
```

The importer aligns each camera using its episode offset and recorded frame timestamps. Pass `--graphs` to attach knowledge-graph snapshots to individual frames. See [the pinned SO-100 download and annotation format](docs/data.md#lerobot-v30-import).

## Train with the pretrained VLM

Install a matching GPU PyTorch/torchvision pair from the [official PyTorch installer](https://pytorch.org/get-started/locally/), then:

```bash
pip install -e '.[vlm,dev]'
# Prepare data/robot/manifest.json using docs/data.md.
# Adjust state/action dimensions and training settings in the YAML.
wise-vla-train --config configs/qwen3_vl_2b.yaml
wise-vla-eval --checkpoint runs/qwen3-2b/latest.pt \
  --manifest data/robot/manifest.json --split val --device cuda \
  --output runs/qwen3-2b/evaluation.json
```

The VLM is downloaded on first use. The resolved Hugging Face revision is saved into the configuration. Qwen is loaded through its conditional-generation class so checkpoint prefixes are matched correctly; the language-model output head is then discarded. Only final hidden states are used, with no generated text or vocabulary logits in the policy forward pass.

```bash
# Multi-GPU training:
torchrun --standalone --nproc-per-node=2 -m wise_vla.train \
  --config configs/qwen3_vl_2b.yaml

# Resume the same training plan:
wise-vla-train --config configs/qwen3_vl_2b.yaml \
  --resume runs/qwen3-2b/latest.pt
```

## Inference API

```python
from PIL import Image
from wise_vla.policy import WISEPolicy

policy = WISEPolicy.from_checkpoint("runs/qwen3-2b/latest.pt", device="cuda")
# observation contains a graph snapshot and state vector from your robot adapter.
def predict(observation):
    return policy.predict(
        images={"front": Image.open(observation["front_path"]).convert("RGB")},
        instruction=observation["instruction"],
        state=observation["state"],
        graph=observation["graph"],
    )  # [horizon, action_dim], denormalized to the training dataset's units
```

Use `policy.act(...)` to consume the first `execute_steps` actions and then replan. Call `policy.reset()` at episode boundaries and `force_replan=True` after an external event that requires immediate replanning. Graph changes already invalidate the action queue. Images/state changing alone do not invalidate it before `execute_steps` is reached.

For **time-indexed commands** that permit skipping elapsed rows, [asynchronous inference](docs/async-inference.md) runs one prediction in the background while the caller consumes a previous chunk. `AsyncWISEPolicy.step` returns a timestamped action or `None` when no current row is available. The adapter must handle gaps. Run `python examples/benchmark_async_policy.py` to replay a goal change with a simulated 250 ms delay at 20 Hz.

Cross-attention K/V caching is enabled by default for repeated flow evaluations. Each new chunk gets a fresh cache. For a smaller memory footprint, load the policy with `WISEPolicy.from_checkpoint(path, use_kv_cache=False)`. [How the cache works](docs/architecture.md#cross-attention-cache) · [Benchmark and CPU timings](docs/validation.md#cross-attention-cache-2026-12-26)

An optional local HTTP service is included:

```bash
pip install -e '.[serve]'
python examples/serve_policy.py --checkpoint runs/qwen3-2b/latest.pt --device cuda
```

It binds to `127.0.0.1:8000`; `/docs` describes the stateless `/predict` request. This is a local inference interface, without authentication, hardware control, or a hard real-time guarantee.

## What “knowledge-graph-native” means here

Graph topology, typed predicates, node attributes, and label embeddings participate in the differentiable policy computation. Graph tensors have their own encoder and a dedicated path into every action block. Graph reconstruction provides a learning objective, and evaluation reports a paired graph ablation using identical sampling noise.

**Graph construction is an explicit input contract.** A detector/tracker, simulator, annotated dataset, or an external KnowRob/RDF adapter must supply grounded entities and relations. `WorldGraph` provides stable IDs, timestamped updates, relation edits, and expiry. There is no embedded object detector, automatic trustworthy graph discovery, OWL reasoner, or physical safety proof.

## Scope and validation

| Included | Requires further work/data |
|---|---|
| VLM integration and trainable graph/action network | Training graph/action weights on robot demonstrations |
| Metric pose tokens, learned graph roles and tracking from correspondences or measured poses | Free-form numeric instruction parsing, visual detection, matching and calibration |
| LeRobot v3.0 import, frame-aligned graph annotations, masks, training-only statistics | Collecting grounded annotations for a target task |
| AdamW, accumulation, bf16 AMP, DDP, EMA, resumable checkpoints | GPU throughput/memory profiling and large-scale training |
| Offline imitation metrics, planar reaching, kitting and slip-recovery rollouts | Manipulation success and recovery with physical contact dynamics or a robot |
| Python and local HTTP inference | Robot-specific observation adapter, controller, and safety validation |

See [validation record](docs/validation.md) for exactly what has been executed. Test assertions about dependence on the graph do not establish improved task performance. Action bounds are optional numerical checks, not collision avoidance or certified safety.

## Code map

| File | Responsibility |
|---|---|
| `src/wise_vla/backbones.py` | Pretrained Qwen adapter, observation processor, offline test backbone |
| `src/wise_vla/graph.py` | Graph schema/tensorization and timestamped world-state store |
| `src/wise_vla/task_memory.py` | Work-order revisions, retractions and merging remembered facts with tracker observations |
| `src/wise_vla/nn/graph_encoder.py` | Directed relational attention and graph auxiliary heads |
| `src/wise_vla/geometry.py` and `metric.py` | Rigid transforms, command validation, reference resolution and pose features |
| `src/wise_vla/nn/pose_encoder.py` | Subject and anchor prediction, pose tokens and residual modulation |
| `src/wise_vla/tracking.py` | Rigid alignment of matched 3D points and gripper-based propagation |
| `src/wise_vla/rgbd.py` | Lift matched image pixels into the robot base frame and estimate the object pose |
| `src/wise_vla/nn/action_expert.py` | Continuous action transformer |
| `src/wise_vla/model.py` | Policy composition, losses, flow integration |
| `src/wise_vla/data/lerobot.py` | Importing LeRobot v3.0 recordings and frame-indexed graph snapshots |
| `src/wise_vla/data/dataset.py` | Episode loading, action-chunk masking and policy batching |
| `src/wise_vla/data/normalization.py` | Training-split state and action statistics |
| `src/wise_vla/train.py` | Training and exact sampling-position resume |
| `src/wise_vla/checkpoint.py` | Atomic checkpoints, EMA, policy loading |
| `src/wise_vla/policy.py` | Denormalization and action queue |
| `src/wise_vla/async_policy.py` | Background prediction, action deadlines and optional pose tolerances |
| `src/wise_vla/evaluate.py` | Held-out imitation metrics and graph ablation |
| `src/wise_vla/pick_place.py` | Grasp and release dynamics, expert recovery datasets and paired closed-loop evaluation |
| `src/wise_vla/metric_place.py` | Six-DoF demonstrations, slip, occlusion and paired terminal-pose evaluation |

## References and provenance

This is an independent implementation. Architectural ingredients are established techniques; this repository makes no state-of-the-art or novelty claim.

- [Qwen3-VL model card](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct)
- [Li et al., Metric-VLA: Closing the Loop Between 3D Object Pose and Action](https://arxiv.org/abs/2611.37830)
- [Transformers Qwen3-VL API](https://huggingface.co/docs/transformers/v4.57.0/en/model_doc/qwen3_vl)
- [π0: A Vision-Language-Action Flow Model for General Robot Control](https://www.physicalintelligence.company/download/pi0.pdf)

## License

WISE-VLA is released under the [MIT License](LICENSE). Third-party dependencies and pretrained weights are covered by their own licenses.
