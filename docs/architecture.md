# Architecture and learning objectives

## Inputs and representations

An observation consists of RGB views, an instruction, a proprioceptive state vector, and a world-graph snapshot. One training sample additionally contains the next `H` actions and a boolean validity mask. A checkpoint is tied to one explicit state/action schema; padding alone does not make different robot embodiments interchangeable.

The production backbone is `Qwen/Qwen3-VL-2B-Instruct`. Image/text preprocessing uses its own chat template and processor. Cameras are sorted by name and labeled in the prompt. Multimodal tokens are never silently truncated. Overlong instructions are rejected. The image-resolution limit is configurable.

We keep the final multimodal hidden states `V ∈ R^(B×L×Dv)` and project them to policy width `D`. Node labels are tokenized independently and represented by the masked mean of the backbone's pretrained input embeddings. They are lexical features, not separately generated descriptions or independent VLM reasoning results. A trainable projection maps them to `D`.

## Graph encoder

Graph data use `N` padded nodes, `R` relation types and a confidence tensor `E ∈ [0,1]^(B×N×N×R)`. `E[b,i,j,r]` is a directed source-to-target relation. Different relations may coexist on one pair. No edge is encoded as all zeros. Self edges are rejected.

Node initialization sums three paths:

1. An MLP over numeric attributes (geometry, confidence, observation age, bounding box).
2. A trainable node-type embedding.
3. The projected semantic label embedding.

A learned global token guarantees nonempty attention context even for an empty graph. Graph nodes have no learned index embeddings, so relabeling node indices and permuting all associated tensors preserves graph equivariance. Stable object identity is maintained by `WorldGraph`; IDs themselves are not integer embeddings.

Each relation block adds normalized outgoing/incoming predicate messages, applies node self-attention, cross-attends to VLM tokens, then applies a SwiGLU feed-forward layer. For head `h`, the structural attention bias between nodes is:

`bias[h,i,j] = Σr E[i,j,r] wf[r,h] + Σr E[j,i,r] wr[r,h]`.

Separate forward/reverse parameters preserve edge direction. Predicate messages also enter node values, ensuring relation content is represented beyond an attention preference. Padded nodes are masked as keys and zeroed after each block. All real nodes may attend to one another; this is dense relation-biased attention, not a sparse neighborhood-only GNN. Memory scales quadratically in the number of graph nodes, and the default node limit is 64.

Bounding boxes are numeric grounding cues, and graph queries cross-attend to the complete multimodal context. This version does not apply a hard ROI mask to Qwen's image patches. Tracking, camera calibration, object localization and semantic relation extraction remain outside the network.

## Action expert

The trainable action expert receives normalized robot state `s`, noisy action chunk `xt`, time `t`, VLM tokens `V`, and graph tokens `G`. For a metric command, WISE appends current-pose and goal-residual tokens to the graph attention memory. A third projection of the residual shifts the time/state conditioning of every block. This happens after graph encoding, so graph prediction heads cannot read the command labels. [Metric features, frames and feedback](metric-pose.md)

Each block has:

- Bidirectional action self-attention with rotary positions and QK RMS normalization.
- A separate gated cross-attention path to `V`.
- A separate gated cross-attention path to `G`.
- RMSNorm and SwiGLU.
- Time/state-conditioned scale, shift and residual gates.

Time/state embeddings also enter the initial action representation directly, preserving conditioning from the first optimization step. Graph/VLM gates start nonzero, so graph gradients are available immediately. The action sequence is bidirectional because an entire future chunk is generated jointly.

With `model.action.condition_on_target: true`, the target head supplies an additional conditioning vector. Let `pᵢ` be the softmax of its predicted scores over the real nodes and `fᵢ` the numeric attributes of node `i` from the graph snapshot. A learned linear projection maps their weighted average to the action model's width.

```text
target_condition = W · Σᵢ pᵢ fᵢ
condition = time_embedding(t) + state_embedding(s) + target_condition + pose_condition
```

The encoder computes the target vector once per observation. Every timestep in the action chunk receives it, both at the input and through the blocks' adaptive modulation. An empty graph contributes exactly zero. If several nodes have appreciable probability, their attributes contribute in proportion to their scores. Flow-loss gradients reach the target selector through these probabilities even on examples without a target label. The optional `target_id` supervises the classification loss only.

The target flag defaults to `false`. Full graph ablation removes neural graph attention, the target vector, pose tokens and residual modulation. The offline evaluator also measures each path separately when metric commands are present. The closed-loop reach benchmark's `no_edges` condition recomputes the prediction with all nodes present and their relations removed.

For tasks with a tracked gripper, `model.action.target_reference_node_type` can name the type of the reference node. With target conditioning enabled and exactly one observed reference of that type, the policy subtracts its xyz position from the predicted target's probability-weighted xyz position. A bias-free linear layer projects `[dx, dy, dz, distance]` into the action context. Both positions use the graph's common coordinate frame. This gives the action expert a direct measure of how far it must travel before contact. Missing or ambiguous references contribute a zero vector. The option defaults to `null` and older checkpoints use their original weights.

## Flow matching

Let `a` be a demonstrated normalized action chunk, and `ε ~ N(0,I)`. The implementation consistently uses:

`xt = (1-t) ε + t a`, with `t=0` meaning noise and `t=1` meaning actions.

The target velocity is `a-ε`. Time samples are logit-normal by default; uniform sampling is configurable. The objective is the mean squared error over valid action dimensions and timesteps:

`Lflow = Σ M ⊙ (vθ(xt,t,s,V,G) - (a-ε))² / Σ M`.

Invalid padded actions and noise are zeroed before interpolation and attention. Invalid timesteps cannot serve as self-attention keys. Each sample must contain at least one valid action. This prevents padded episode tails from leaking arbitrary values into valid predictions.

Inference starts from Gaussian noise and numerically integrates toward `t=1`. Euler uses one field evaluation per step and Heun uses two. Both use the same orientation and are tested against a known constant field. The VLM and graph run once per sampled chunk.

### Cross-attention cache

During a solve, the noisy actions and flow time change at every evaluation. The encoded observation stays fixed. After `PolicyContext.for_actions` selects the conditioning paths, [`sample_encoded`](../src/wise_vla/model.py) asks [`ActionExpert.project_kv`](../src/wise_vla/nn/action_expert.py) to project the visual tokens and graph memory, including any pose tokens, once per block. Each block owns different weights. Its two sets of keys and values stay separate.

[`Attention.project_kv`](../src/wise_vla/nn/attention.py) splits keys and values into heads and applies RMS normalization to the keys. Each evaluation still computes fresh queries, applies the original masks and runs scaled dot-product attention. Action self-attention recomputes all three projections because its inputs change. With ten Heun steps, each cross-attention layer runs its K and V projections once and its Q projection twenty times.

Only the current solve's `ActionContext` holds the projected tensors. A fresh call builds a new context even when comparing conditioning modes on the same encoded observation. Training and single-step Euler sampling skip the cache. Model parameters, checkpoint keys and the policy's queue of executable actions are unchanged.

For batch size `B`, policy width `D`, `L` action blocks, `V` visual tokens and `G` graph memory tokens, the cache holds `2 × B × L × (V + G) × D` elements. Multiply by the projection dtype's byte width for tensor storage. Set `use_kv_cache=False` on `WISEPolicy.from_checkpoint`, `WISEVLA.sample_actions` or `WISEVLA.sample_encoded` to recompute the projections. See the [timing and memory measurements](validation.md#cross-attention-cache-2026-12-26).

## Graph objectives and annotation semantics

The total objective is:

`L = Lflow + λrel Lrel + λtarget Ltarget + λgoal Lgoal`.

`Lgoal` is mean cross entropy for the commanded object's index and, when present, the anchor's index. The VLM-conditioned graph nodes supply the two sets of logits. Without a metric command, or when its defining relation is masked, this sample contributes no goal loss. Role selection at command time is discrete. Flow gradients train the pose projections and graph/action network, while `Lgoal` trains the role readout.

During training, random unordered node pairs are selected. Both directed edge vectors for those pairs are zeroed before graph encoding. A directed pair head reconstructs all predicates for hidden pairs using binary cross entropy, with supplied confidence values as soft targets. **Unannotated relations are treated as negative for this auxiliary loss.** For incomplete/open-world annotations, set `relation_loss_weight: 0` until an appropriate known-label mask is supplied by a future dataset extension. Setting the weight to zero also disables relation corruption.

`target_id` is optional supervision. It is converted to an index for cross entropy over real nodes; it is not fed to the encoder. No target loss is taken for unlabeled or empty graphs. A relation literally named `target`, if supplied as an input edge, is still input information; do not create such an edge from held-out supervision.

Pair reconstruction and target selection support learning structured representations. They do not establish symbolic consistency, causal reasoning, explanation faithfulness, or improved robot success on their own.

## Runtime graph and execution

`WorldGraph` stores timestamped nodes and relations. A snapshot removes expired observations, includes normalized node age, and omits relations with missing endpoints. Node removal also removes incident edges. Changes to the observed graph, metric command or instruction invalidate queued actions. The policy ignores the training label `target_id` during prediction and queue lookup. Callers can also force a replan.

A graph update must share the camera/state time and robot coordinate frame. A graph can be sourced from Isaac ground truth, perception/tracking, annotated demonstrations, or a separately implemented KnowRob/RDF export. These adapters should emit the same documented JSON schema.

Predicted actions are denormalized before being returned. The package does not send hardware commands. A deployment must define control frequency, reference frames, action conventions, collision checking, motion limits, stop behavior and sensor-failure handling independently.

### Work-order memory

`TaskMemory` stores structured facts supplied by an operator interface or a work-order adapter. Create one instance per job. Each update carries the job scope, a source object ID, a relation, a target ID and a nonnegative integer revision. Object IDs must match the tracker. By default, `part_of` identifies the one assigned tray for each part in the kitting task. For a different task, configure the single-valued predicates that its model accepts. For example, `relations=("inside",)` can represent one assigned storage bin per item in an inventory task.

- **Update or withdraw an assignment.** Revisions are ordered independently for each source and relation within the job. A greater revision replaces the old target. A null target withdraws it. Older deliveries and identical replays return `False`. Conflicting values at the current revision and updates addressed to another scope raise `ValueError`.
- **Read the current order.** `memory.overlay(tracker.snapshot(t))` supplies an assignment edge with confidence 1 when both endpoints are present. If an endpoint expires, the edge disappears until the tracker sees that identity again. For keys with a work-order update, the remembered value takes precedence over a conflicting frame edge, including after withdrawal. Other frame edges pass through. Positions, confidence in detections and live contacts come from the tracker on every tick.
- **Execute an action.** Both `WISEPolicy.predict` and `act` accept `task_memory=memory`. The latter resolves the graph before checking its action queue. Changing the visible destination, withdrawing its edge, or switching job scope triggers a new sample on the next call. Receiving a newer revision with the same effective graph can reuse the queued chunk.
- **Resume a job.** Store `memory.state_dict()` as JSON alongside the work order and restore it with `TaskMemory.from_state_dict(payload)`. It includes the last revision of withdrawn facts, so a delayed message cannot reinstate an old assignment. The caller owns the memory independently of the model checkpoint and of `policy.reset()`.
