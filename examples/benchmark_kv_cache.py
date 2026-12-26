"""Compare cached and uncached flow sampling at fixed weights, inputs and noise."""

import argparse
import json
from statistics import median
from time import perf_counter

import torch

from wise_vla import WISEVLA, WISEConfig
from wise_vla.backbones import ObservationProcessor
from wise_vla.graph import GraphTensorizer
from wise_vla.metric_place import Scene


@torch.inference_mode()
def benchmark(config, *, device, repeats, include_encoding):
    """Use one synthetic placement observation and randomly initialized policy heads."""
    torch.manual_seed(42)
    model = WISEVLA(config).to(device).eval()
    scene = Scene.sample(42, "test", 0)
    sample = scene.observe(scene.start, scene.start, scene.command(1)[1])
    sample["images"]["top"] = sample["images"]["top"].resize((448, 448))
    graph = GraphTensorizer(config.graph)([sample["graph"]])
    inputs = ObservationProcessor(config)([sample], graph)
    inputs = {key: value.to(device) for key, value in inputs.items()}
    graph = graph.to(device)
    state = torch.zeros(1, config.action.state_dim, device=device)
    noise = torch.randn(1, config.action.horizon, config.action.dim, device=device)
    encoded = model.encode(inputs, graph)

    def sample_chunk(enabled):
        context = model.encode(inputs, graph) if include_encoding else encoded
        return model.sample_encoded(context, state, noise=noise, use_kv_cache=enabled)

    def synchronize():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    # Inspect the actual tensors during warm-up, without retaining them during timing.
    payload_bytes = 0

    def inspect_cache(module, args):
        nonlocal payload_bytes
        cache = args[3].kv_cache
        if cache is not None:
            payload_bytes = sum(t.nbytes for block in cache for kv in block for t in kv)

    reference = sample_chunk(False)
    with model.action_expert.register_forward_pre_hook(inspect_cache):
        cached = sample_chunk(True)
    torch.testing.assert_close(cached, reference)
    durations = {False: [], True: []}
    # Reverse the order on alternate pairs. Every call includes building its own cache.
    for i in range(repeats):
        for enabled in (True, False) if i % 2 else (False, True):
            synchronize()
            start = perf_counter()
            result = sample_chunk(enabled)
            synchronize()
            durations[enabled].append(1000 * (perf_counter() - start))
            torch.testing.assert_close(result, reference)

    uncached_ms, cached_ms = median(durations[False]), median(durations[True])
    return {
        "scope": "encode_and_sample" if include_encoding else "sample_encoded",
        "synthetic_only": True,
        "backend": config.vlm.backend,
        "device": str(device),
        "torch": str(torch.__version__),
        "threads": torch.get_num_threads(),
        "solver": config.action.solver,
        "steps": config.action.inference_steps,
        "visual_tokens": encoded.visual.shape[1],
        "action_memory_tokens": encoded.for_actions().action_memory.shape[1],
        "pairs": repeats,
        "uncached_median_ms": uncached_ms,
        "cached_median_ms": cached_ms,
        "speedup": uncached_ms / cached_ms,
        "kv_tensor_bytes": payload_bytes,
        "max_abs_difference": (reference - cached).abs().max().item(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/tiny.yaml")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument(
        "--include-encoding", action="store_true", help="Time the VLM and graph encoder too"
    )
    args = parser.parse_args()
    device = torch.device(args.device)
    if args.repeats < 1 or args.threads < 1 or device.type not in {"cpu", "cuda"}:
        parser.error("Use CPU or CUDA with positive --threads and --repeats")
    torch.set_num_threads(args.threads)
    report = benchmark(
        WISEConfig.load(args.config),
        device=device,
        repeats=args.repeats,
        include_encoding=args.include_encoding,
    )
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
