# Validation record

## Asynchronous action availability (2027-01-01)

The [timing replay](../examples/benchmark_async_policy.py) runs for 80 ticks at 20 Hz with a 16-row horizon and a four-tick request interval. At tick 37 the placement offset reverses while the scene and instruction remain unchanged. Each cell counts ticks with a current action, including startup and the interruption for the changed command. Higher availability says nothing about the quality of those actions.

| Simulated prediction delay | Serial, limit 4 | Async, limit 4 | Async, limit 5 |
|---|---:|---:|---:|
| 100 ms | 52/80 | 75/80 | 75/80 |
| 200 ms | 37/80 | 69/80 | 69/80 |
| 250 ms | 32/80 | 54/80 | 67/80 |
| 400 ms | 24/80 | 32/80 | 40/80 |
| 800 ms | 0/80 | 0/80 | 0/80 |

The serial column models a controller that starts a new request only after consuming the previous plan or retiring it on a goal change. It uses the same observation-based deadlines as the two asynchronous runs. The asynchronous columns run the [actual scheduler](async-inference.md) with a randomly initialized tiny policy and a simulated executor. It delays the release of each prediction by the specified number of ticks, rounding up. The replay checks each returned row against its source chunk and rejects any output from the earlier goal after tick 36. No robot actions are sent.

At 250 ms the extended limit leaves 13 ticks without an action. Five occur at startup. The command changes at tick 37 while the prediction from tick 35 is running. That result is discarded at tick 40 and the replacement arrives at tick 45, leaving another eight ticks uncovered. Overlap can also delay a response to a new command. At 200 ms the serial schedule first serves the new command at tick 41 and the asynchronous schedules at tick 44.

```bash
for delay in 100 200 250 400 800; do
    python examples/benchmark_async_policy.py --delay-ms "$delay"
done
```

Separately, we ran a single background prediction with the full `configs/qwen3_vl_2b.yaml` model on one Intel Xeon Platinum 8573C CPU thread with PyTorch 2.7.1. The frozen bf16 Qwen3-VL-2B backbone used revision `89644892e4d85e24eaac8bacfd4f463576704203`. The heads used random weights. A synthetic placement observation with a 448 × 448 RGB view, identity normalization and seed 24 produced the same 16 × 7 array as a direct prediction (maximum absolute difference 0). The background call took about 14 seconds, well beyond the 800 ms horizon. The scheduler discarded the expired result. This check establishes output agreement and expiry handling on CPU. GPU timing and physical control remain untested.

## Cross-attention cache (2026-12-26)

We timed the [same action sampler](../examples/benchmark_kv_cache.py) with `use_kv_cache` off and on. Each pair used identical weights, a single synthetic placement observation, a zero state and the same initial noise. Timings are medians in milliseconds per action chunk, collected on one AMD EPYC 9V45 CPU thread with PyTorch 2.7.1. Each path ran once for warm-up. Subsequent pairs alternated execution order. The cached measurements include building a new cache for every chunk.

| Configuration and timed work | Pairs | Cache off (ms) | Cache on (ms) | Speedup | K/V tensor bytes |
|---|---:|---:|---:|---:|---:|
| Tiny, sample 8 actions | 20 | 5.95 | 5.05 | 1.18× | 137,216 |
| Qwen3-VL-2B, sample 16 actions | 10 | 424.69 | 262.99 | 1.61× | 4,220,928 |
| Qwen3-VL-2B, encode and sample 16 actions | 10 | 4,376.16 | 4,350.32 | 1.006× | 4,220,928 |

The first two rows start with an encoded observation. The third includes Qwen and the graph encoder on every call. Sampling alone took 38% less time for Qwen. With encoding included, the observed difference was only 0.6%, too small to conclude that total model latency reliably improved. All rows exclude model loading, image preprocessing, tensor transfer and robot I/O. K/V bytes count the stored key and value tensors across action blocks. Peak process memory also depends on other allocations.

The tiny and Qwen configurations used three and ten Heun steps respectively. The Qwen run used the frozen bf16 backbone at revision `89644892e4d85e24eaac8bacfd4f463576704203`, 222 visual and language tokens, seven graph memory tokens including pose, and six fp32 action blocks. The policy heads in this timing experiment were randomly initialized. These CPU timings do not predict GPU latency or robot task performance.

The maximum absolute output difference in the paired checks was zero. As a separate regression check, we trained the tiny metric placement policy with seed 42 for 3,000 updates using the code at `02dcbaf`. The same checkpoint on the original and optimized sampler produced byte-identical `--rgbd` reports across 64 scenes, two commands and three feedback conditions (384 rollouts). The [cache tests](../tests/test_kv_cache.py) also check projection counts, mixed masks, goal changes and gradient flow.

Run the first command with the base package. The Qwen runs require the `vlm` extra and the pretrained weights.

```bash
python examples/benchmark_kv_cache.py --repeats 20
python examples/benchmark_kv_cache.py --config configs/qwen3_vl_2b.yaml --repeats 10
python examples/benchmark_kv_cache.py --config configs/qwen3_vl_2b.yaml --repeats 10 --include-encoding
```

## RGB-D pose feedback (2026-12-19)

Can the policy correct a slip when the first two visible frames after it contain bad matches? We ran the [placement recipe](../README.md#train-six-degree-of-freedom-placement) with `--rgbd`. We trained the tiny policy twice on the same 512 nominal demonstrations, changing only the training seed (42 and 43) and output directory. Each row covers **64 held-out scenes × two opposite commands × two policies**. All rows use the same test scenes (seed 42), EMA weights, graph assignments, action noise seeds and slip. Success requires terminal errors of at most 10 mm and 5° after eight ticks. Means include failed trials.

| Feedback after slip | Successful trials | Mean position error (mm) | Mean angle error (°) | Visual updates | Kinematic updates |
|---|---:|---:|---:|---:|---:|
| Clean matches, robust fit | 256/256 | 3.79 | 1.32 | 1,536 | 512 |
| Corrupted matches, fit all valid points | 9/256 | 12.80 | 4.75 | 1,024 | 1,024 |
| Corrupted matches, robust fit | 256/256 | 3.79 | 1.33 | 1,536 | 512 |

The simulator projects nine known landmarks into a 320 × 240 depth image with a downward-looking pinhole camera. Depth is rounded to millimetres. The part is hidden at ticks 2 and 5 and slips at tick 3 (zero-based). In both corrupted conditions, ticks 3 and 4 lose the centre depth and exchange two opposite corner matches. Ticks 6 and 7 provide clean matches to every method.

The all-point fit exceeded its 5 mm RMS limit on both corrupted frames, leaving the tracker to propagate the pre-slip hand-to-part transform until tick 6. The [robust fit](metric-pose.md#use-calibrated-rgb-d-matches) retained six consistent points and updated the graph at tick 3. The simulation assumes exact calibration, continuous contact and known landmark identities apart from the injected swaps. The results describe this specific disturbance. Real camera noise, detection, matching and physical robot placement remain untested.

Checkpoint SHA-256 digests were `5df03c82d7ae2414171adc3ac2c448acb35c1fe3a3ac399a4e53b6edbb813ceb` (42) and `e5d04ebcac005ee57c430b7664bfda7b761f2758091636399ac68377f28753ed` (43). Running the seven standard conditions on these checkpoints reproduced the success counts and rounded mean errors below.

## Metric object placement (2026-12-06)

We trained two tiny policies (training seeds 42 and 43) for 3,000 AdamW updates each on the same 512 nominal demonstrations. Data seed 42 produced 256 training scenes and 16 validation scenes. Each scene had two opposite placement offsets for the same held part, matched fixture, top-down RGB rendering and instruction. The action is a base-frame translation and a spatial rotation vector in radians. Each replan predicts two actions and executes the first.

The table pools **the same 64 held-out scenes × two commands × two policies**. Each row uses the same EMA weights and per-step seeds. Success requires final position error ≤10 mm **and** rotation error ≤5° after eight actions. Errors are mean Euclidean distance and mean shortest rotation angle, including failed trials.

| Action conditioning and feedback | Successful trials | Position error (mm) | Rotation error (°) |
|---|---:|---:|---:|
| Full, explicit assignment | 256/256 | 2.98 | 1.34 |
| Full, subject and fixture chosen by the role head | 256/256 | 2.98 | 1.34 |
| Pose path only, geometry from the assignment | 256/256 | 3.52 | 1.38 |
| Graph path only, numeric command removed | 0/256 | 118.15 | 47.41 |
| Both structured paths removed | 0/256 | 107.21 | 37.67 |
| Full, slip with visual correction | 256/256 | 3.79 | 1.31 |
| Full, same slip without visual pose correction | 0/256 | 45.70 | 17.09 |

The learned role head selected the correct subject and fixture in 256/256 commands without being given their IDs. When only the assignment edge changed in the initial graph, it selected the other fixture in 128/128 scene-policy checks. That second check measures grounding only. The numeric translation and rotation were supplied in both cases.

The two commands are indistinguishable without the pose path. Each single-path ablation removes inputs from the same trained policy. The pose-only row still uses the assignment to compute geometry. These experiments establish use of numeric goals and a response to the directed edge. They do **not** establish a success-rate gain from neural graph attention over the pose-only path or from v2 over a separately trained v1.

In disturbed trials the simulator changes the part-to-hand transform at tick 3 (zero-based). Four noiseless 3D point correspondences recover the object's pose on visible ticks. During occlusion at ticks 2 and 5 the tracker propagates the last observed attachment. The control withholds visual pose measurements from tick 3 onward while keeping the RGB visibility schedule and hand measurements unchanged. The contact model keeps the part grasped throughout. These results cover a kinematic task with known correspondence, structured commands and a randomly initialized frozen backbone. They provide no measurement of real perception, grasp acquisition, contact dynamics, language parsing or robot success.

Run the [metric placement recipe](../README.md#train-six-degree-of-freedom-placement) with scene seed 42. For the second policy change only `training.seed` and `training.output_dir`. The evaluated checkpoint SHA-256 digests were `e77673d2fa6230158e780a5062ec7444001f1cc979b2bc8879f09256e2a99c8a` (42) and `8575af500c068943a1e9052bde69dc7f09693efd31aaa2c6ee4d72b0901bc4de` (43).

### Qwen and checkpoint compatibility

Separately, the full policy from `configs/qwen3_vl_2b.yaml` ran two CPU optimizer steps on synthetic data with the official frozen Qwen3-VL-2B-Instruct weights (revision `89644892e4d85e24eaac8bacfd4f463576704203`, bf16). It had 33,512,768 trainable parameters. Reloading the EMA checkpoint produced a finite `[16,7]` chunk. Changing only the metric command at fixed noise changed the actions. This is a software check. The rollout table above uses the tiny policy.

A tiny checkpoint trained on the original `v1` commit `0e78e95` reproduced its saved actions bit for bit on the metric implementation. Starting a new training stage from that checkpoint also trained and reloaded the new heads.

## Sparse and revised work orders (2026-11-30)

We tested whether a trained policy can use a tray assignment that an operator supplies once, then follow a correction while carrying the part. We reproduced the two tiny CPU policies from the pick-and-place recipe below with training seeds 42 and 43 and data seed 42. We held each policy's EMA weights fixed across all conditions. The comparison used 64 new test layouts (seed 20261130), both initial tray assignments and the same per-step action noise across conditions. Each table cell pools 128 trials per policy on those same layouts.

| Work order | Edge supplied every frame | Edge on message frames only | Same messages with task memory |
|---|---:|---:|---:|
| Assign at step 1 | 256/256 | 0/256 | 256/256 |
| Assign at step 1, then slip during transport | 256/256 | 0/256 | 256/256 |
| Assign at step 1, change tray before action 5 | 256/256 | 0/256 | 256/256 |

Entries count releases of a held part in the **currently assigned** tray. The continuous-edge reference and task memory matched on outcome, episode length and grasp, slip and regrasp steps in all 768 paired trials. With task memory, every scheduled slip led to a regrasp and a correct placement. In the message-only condition, only two scheduled slips occurred and neither led to a regrasp.

In all 256 task-memory reassignment trials, the part was already held when the second order arrived. A further control retained the first order and ignored the revision. It released the part in the old tray in all 256 trials. This comparison uses explicit structured messages, stable tracker IDs, exact planar geometry and a simulated contact signal.

To reproduce, use `evaluate-memory --split test --pairs 64 --seed 20261130` on the mixed-data post-training checkpoints. Give each training seed its own output directories and pass its base checkpoint to its post-training stage. The JSON report written by `--output` includes the checkpoint SHA-256, the updates issued in each episode and the goal used for scoring. The evaluated checkpoint digests were `eb11b9f0a8af76308f08d3c1b5b3e9fb001f3b0b56090dd0aaa48b826630d05f` (42) and `35da21fb63d1b5c425d6296e337931be469c9622cd9b376385275dc1de924aaa` (43). [Command and policy API](../README.md#give-the-robot-a-work-order-once)

## Pick and place with slip recovery (2026-11-29)

The policy had to grasp one part, carry it and release it in the tray named by the work-order relation. We used the tiny CPU backbone, a single-action horizon and one reference node of type 2 for the gripper. The synthetic contact model supplies synchronized positions and grasp state. Nominal and disturbed trials use the same success criterion.

The base policy trained for 2,400 updates on 96 nominal demonstrations from 48 training layouts (846 action-labelled ticks). From the same base EMA checkpoint, two fine-tunes each ran for 1,000 updates with batch size 24, peak learning rate 0.0005 and inherited normalization. One retained only the nominal data. The other added 96 expert recoveries (647 ticks), each starting immediately after a simulated slip. We repeated both stages with training seeds 42 and 43 and data seed 42. Eight separate validation layouts supplied 16 nominal demonstrations.

We chose the action horizon on validation layouts. With training seed 42 and absolute target features, four-action predictions executing one command per tick reached the correct tray in 1/16 nominal and 0/16 disturbed trials after mixed-data training. Single-action predictions with the same data and update budgets reached it in 13/16 and 15/16, respectively. The held-out architecture comparison below fixes the horizon at one and varies the target-relative projection. This layer adds 256 learned weights in the tiny model.

The test used 64 new layouts (seed 20261128), two tray assignments per layout and the same action-noise sequence for all paired conditions. Each policy therefore contributed 128 trials per training seed to each condition. The 256 trial results per condition pool two policies evaluated on the same scenes.

| Policy | Correct placement, nominal | Regrasp after slip | Correct placement after slip |
|---|---:|---:|---:|
| Base, with gripper-relative target | 255/256 | 0/256 | 0/256 |
| 1,000 more updates on nominal demonstrations | 256/256 | 0/256 | 0/256 |
| 1,000 more updates on nominal and recovery demonstrations | 256/256 | 256/256 | 256/256 |
| Same mixed-data recipe, absolute target features only | 232/256 | 256/256 | 219/256 |

All four policies triggered a slip in every scheduled full-graph trial. Both training seeds of the mixed-data policy with gripper-relative input solved both tray assignments on all 64 layouts, including after a slip. With absolute target features alone, seeds 42 and 43 completed 109/128 and 110/128 disturbed trials. All 37 remaining trials ended with a release outside the trays after a successful regrasp.

Removing only the `part_of` assignment edge yielded zero placements for the final policy. In this condition it never grasped the part, so no slip occurred and conditional recovery is undefined. The benchmark uses exact simulated object coordinates, a contact indicator and a single scripted disturbance. Physical contact dynamics, noisy sensing and real-robot performance remain unmeasured.

For the nominal fine-tune control, change `training.manifest` in the post-training recipe to the nominal dataset and give it a separate output directory. For the architecture comparison, omit `target_reference_node_type` in both recipes and train both stages again. Use data seed 42 throughout. Set `training.seed` to 42 or 43 for each pair of stages and evaluate with `--split test --pairs 64 --seed 20261128`. The installed wheel reproduced the seed-42 base and post-training checkpoints byte for byte. [Run the pick-and-place experiment](../README.md#train-a-graph-conditioned-pick-and-place-policy)

## Corrective post-training (2026-11-27)

We tested whether expert takeovers help the policy finish a reach after drifting away from the demonstrated path. Two tiny CPU policies trained for 1,200 steps supplied the starting checkpoints (training seeds 42 and 43). From each checkpoint we ran two matched 600-step fine-tunes. Both started from the same EMA weights and normalization, with fresh AdamW, peak LR 0.0004, 20 warmup steps, batch size 16 and EMA decay 0.97. One used only the 64 original demonstrations. The other also used expert recoveries from that source policy's training-layout rollouts.

Each collector added 64 recovery episodes on the same 32 training layouts. The nominal trajectories contained 313 training timesteps. The recoveries added 240 timesteps for seed 42 and 225 for seed 43. The collector queried the expert only to produce action labels after takeover. It received the directed relation through the normal policy interface during learner rollouts. The separate eight validation layouts supplied no recoveries.

We evaluated the source checkpoint and both fine-tunes on the same 64 held-out layouts per rollout seed, each with two possible goals. Seed 2026 repeats an earlier test set and 20261127 generates a fresh set. All conditions used the original radius, 16-step limit and paired action noise. Each success count below is out of 128 episodes.

| Training seed | Rollout seed | Source, full graph | Nominal fine-tune, full graph | Corrective fine-tune, full graph | Corrective fine-tune, edges removed |
|---:|---:|---:|---:|---:|---:|
| 42 | 2026 | 89 | 92 | 115 | 38 |
| 42 | 20261127 | 90 | 94 | 115 | 43 |
| 43 | 2026 | 91 | 91 | 107 | 35 |
| 43 | 20261127 | 92 | 88 | 108 | 46 |

| Across both training and rollout seeds | Source | Nominal fine-tune | Corrective fine-tune |
|---|---:|---:|---:|
| Correct bin reached with the full graph | 362/512 (70.7%) | 365/512 (71.3%) | 445/512 (86.9%) |
| Timeouts with the full graph | 150 | 147 | 67 |
| Both goal assignments solved with the full graph | 129/256 | 132/256 | 195/256 |
| Correct bin reached with the edges removed | 4/512 | 9/512 | 162/512 |

Compared with the nominal fine-tune, the corrective policy solved 86 previously missed trials and lost six previously solved trials, a net gain of 80/512 (15.6 percentage points). All full-graph failures were timeouts. With the relation removed, every policy solved zero pairs on both goal assignments. Counts pool repeated evaluations of the same layouts across training seeds. These measurements cover synthetic 2D reaching with the tiny backbone. Real-robot manipulation and post-training with the full Qwen backbone require separate trials.

To reproduce, use layout generation seed 42 throughout. Set `training.seed` to 42 or 43 in both training recipes, keeping each run in its own directory. Collect recoveries with its matching source checkpoint. For the nominal control, use the same post-training recipe and `--init-from` checkpoint, changing the manifest back to `runs/graph-reach/data/manifest.json` and choosing a separate output directory. Evaluate each checkpoint with `--pairs 64` and both rollout seeds above. [Runnable commands](../README.md#post-train-on-expert-recoveries)

## Predicted-target conditioning (2026-11-25)

The question was whether feeding the predicted target's numeric attributes to the action expert would help it act on the `inside` relation. The control already had the same target head, target labels during training and graph-token attention. We switched on `model.action.condition_on_target` for the intervention. This adds 1,024 weights in the tiny model. Both versions used the same 64 demonstrations, training budget (1,200 optimizer steps), EMA settings and action sampler.

Each rollout seed generates 64 test layouts. Each layout has two possible goals. Within a layout all conditions share the initial state, camera view and per-step sampling seeds. We compared two training seeds on the original test layouts and a fresh set. The training-seed-42 control used the checkpoint from the previous experiment. Its original per-episode report reproduced exactly with the updated loader.

| Training seed | Rollout seed | Success, control (full / no edges), out of 128 | Success, target-conditioned (full / no edges), out of 128 | Both goals solved with full graph (control / target-conditioned), out of 64 |
|---:|---:|---:|---:|---:|
| 42 | 2026 | 33 / 33 | 89 / 0 | 0 / 32 |
| 43 | 2026 | 32 / 32 | 91 / 0 | 0 / 34 |
| 42 | 20261125 | 40 / 40 | 91 / 0 | 0 / 33 |
| 43 | 20261125 | 40 / 40 | 92 / 3 | 0 / 34 |

With the full graph the target-conditioned policies reached the correct bin in 363 of 512 episodes (70.9%). All 149 remaining episodes reached the 16-step timeout. The controls succeeded in 145 of 512 (28.3%). Removing the relation reduced target-conditioned success to 3 of 512. On the 79 offline validation observations, all four checkpoints selected the correct target node. These measurements cover synthetic 2D reaching with the tiny backbone.

To reproduce a row, use the graph-reach recipe with its indicated `training.seed`, a separate output directory per checkpoint, and the indicated evaluation seed with `--pairs 64`. Set `model.action.condition_on_target` to `false` for the control. Layout generation uses seed 42 throughout. [Run the experiment](../README.md#measure-graph-use-in-closed-loop)

## Closed-loop graph reach (2026-11-22)

One tiny CPU policy trained for 1,200 optimizer steps on expert trajectories from 32 paired layouts. The graph provided the part's container through an `inside` relation. The target-node loss used the expert's bin ID with weight 0.25. The evaluation policy received no target ID. Generation and training used seed 42. The EMA checkpoint ran on 64 new layouts with seed 2026, with both possible goals in every layout. [Reproduction commands](../README.md#measure-graph-use-in-closed-loop)

| Check | Full graph | Same nodes with the edge removed |
|---|---:|---:|
| Correct bin reached before the wrong bin or timeout | 33 / 128 (25.8%) | 33 / 128 (25.8%) |
| Both goal assignments solved on the same layout | 0 / 64 | 0 / 64 |

The target head identified the correct bin in all 79 observations of the separate offline validation split. In the closed-loop task the action policy showed no success-rate gain from the relation in this run. An oracle regression test using the same interface reaches both goals in every tested pair when supplied the relation. These results cover synthetic 2D reaching and one trained checkpoint.

## SO-100 LeRobot import and training (2026-11-18)

The public SO-100 pick-and-place recording was imported at revision `728583b5eaf9e739a7f119e2def466fa1d552402` using PyArrow 23.0.1 and PyAV 16.1.0. Both cameras share their respective video files across episodes. [Recording and reproduction commands](data.md#reproduce-the-so-100-example)

| Check | Observed result |
|---|---|
| Episode split | Episode 0 supplied 454 training observations. Episode 1 supplied 468 validation observations. |
| Source alignment | All 922 rows matched the source states, actions, timestamps, frame indices and task instructions. |
| Camera alignment | All 1,844 exported RGB images matched a separate sequential decode from the start of the two source videos, pixel for pixel. |
| Train and evaluate | Eight CPU optimizer steps using `configs/so100_smoke.yaml`. The EMA checkpoint evaluated on all 468 validation observations, with 22,296 valid action scalars and normalized action MSE 2.527864. |
| Sparse graphs | Automated fixtures exercise exact-frame joins, absent annotations, custom relations and delivery of target labels through the policy collator. |
| Qwen preprocessing | The official Qwen3-VL processor batched the last training frame and first validation frame into four image grids and a token tensor of shape `[2, 504]`. |
| Local suite and packaging | 46 tests passed. The opt-in full 2B weight test was skipped. Ruff, wheel and source distribution builds passed. |

The SO-100 run used the randomly initialized tiny backbone and empty graphs. It measures offline imitation error. Establishing a graph benefit requires annotated demonstrations, and measuring task success requires rollouts.

## CPU model validation (2026-11-15)

Environment: Python 3.12.14, PyTorch 2.7.1+cpu, Transformers 4.57.6. CUDA was not available.

| Check | Result |
|---|---|
| Ruff on `src`, `tests`, `examples` | Passed |
| Full pytest run with official processor snapshot enabled | **36 passed, 1 skipped** |
| Full dataset → train → checkpoint → reload → evaluate → action demo | Passed, 20 optimizer steps |
| Wheel and source distribution build | Passed |
| Exact single-process CPU resume across epoch/accumulation boundaries | Passed; parameters and EMA match uninterrupted training bit for bit |
| CPU bf16 autocast forward/backward | Passed |
| Real Qwen3-VL vision/text classes at reduced random size | Forward/backward and sampling passed; both frozen and unfrozen backbones |
| Conditional-generation checkpoint → policy backbone loading | Passed; loaded token weights match the saved weights |
| Official Qwen tokenizer, chat template and image processor | Passed with multiple views, different instruction lengths and an empty graph in the batch |
| Local HTTP inference via FastAPI TestClient | Passed, including invalid-image rejection |

The HTTP test emitted a dependency deprecation warning about Starlette's httpx test-client backend. It did not affect the test result.

The remaining skipped test is `test_cached_pretrained_qwen_with_processor`: **the complete pretrained 2B weight checkpoint was not loaded or trained in this session**. Only its processor/configuration/tokenizer files were downloaded. Reduced random Qwen networks test the actual vision/text software path, not pretrained visual-language capabilities.

## Behavior covered by tests

- Finite forward/backward and flow-loss gradients into graph and action parameters.
- Frozen VLM parameters remain gradient-free; unfrozen reduced Qwen receives gradients.
- Images, language, robot state and directed relations each affect generated actions.
- Graph permutation equivariance and sensitivity to edge direction.
- Empty graphs, mixed node counts, multiple cameras and padded views.
- Masked action padding cannot influence the training loss, even if padding contains NaNs.
- Relation reconstruction removes supervised edges from encoder input.
- Target annotations are not fed into the policy encoder.
- Constant-field Euler/Heun integration with the correct noise-to-action direction.
- Deterministic seeded sampling, checkpoint round-trip and EMA restoration.
- Train/validation episode separation, chunk boundaries and per-future-timestep dimension masks.
- Statistics count each raw training timestep once.
- A fixed flow-matching batch can be overfit to below 20% of its initial loss.
- Cached actions are discarded after graph changes.

## Synthetic end-to-end run

The tiny policy has **420,437 total parameters**, including **406,037 trainable parameters**. It was trained for 20 optimizer steps on three synthetic episodes, then evaluated on one held-out synthetic episode.

| Quantity | Observed value |
|---|---:|
| Evaluation observations | 12 |
| Valid action scalar values across chunks | 476 |
| Predicted chunk shape | 8 × 7 |
| Normalized action MSE | 2.169576 |
| Graph-ablated normalized MSE | 2.164184 |
| Paired graph-effect MSE | 0.019465 |
| Target-node accuracy on synthetic labels | 1.0 |
| Robot task success | **Not measured** |

These numbers validate an executable pipeline, not a learned manipulation capability. Graph ablation was slightly better on this short synthetic run; **no graph performance improvement is established**. The synthetic target labels are trivial and do not establish real object grounding performance. The source repository excludes demo data, generated checkpoints and model weights.

## Distributed and GPU limits

An attempted two-process CPU/Gloo run could not initialize its communication transport in the local environment (`Operation not permitted` for the Gloo TCP device). The default hostname rendezvous was also unreachable. No claim of a successful local DDP training run is made.

**Hosted CI passed on Python 3.10 and 3.12**, including lint, the offline test suite, end-to-end demo, two-process CPU/Gloo training, and package builds. The verified code commit is `a133e5b6e1eafecc8bf4c6a9ae634713f4099824`; see [GitHub Actions run 43757118487](https://github.com/asilx/wise-vla/actions/runs/43757118487).

This validates the CPU distributed path on GitHub-hosted runners despite the local socket restriction. Multi-GPU/NCCL execution, full-size bf16 GPU training, throughput, memory consumption, and real-time robot execution remain unmeasured.

## Reproduce

```bash
ruff check src tests examples
pytest -q -m 'not integration'
wise-vla-demo --output runs/reproduce --train-steps 20
python -m build

# Optional official processor files, no full model weights required:
WISE_VLA_PROCESSOR_DIR=/path/to/qwen-processor pytest -q tests

# A machine permitting local process-group sockets:
OMP_NUM_THREADS=1 torchrun --standalone --nproc-per-node=2 \
  examples/ddp_smoke.py --manifest runs/reproduce/manifest.json --output runs/ddp
```
