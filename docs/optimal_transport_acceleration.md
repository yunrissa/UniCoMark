# Optional CUDA Acceleration Notes

This note summarizes the optional CUDA-oriented acceleration path. The default demo uses the standard single-sample channel path; batched generation is available separately, and CUDA acceleration is an optional engineering variant of that batched path.

## Channel Variants

- Default single-sample channel: `watermarking.channels.OptimalTransportChannel`
- Batched generation channel: `watermarking.channels.OptimalTransportBatchChannel`
- Optional Triton Sinkhorn kernel: `watermarking.channels.sinkhorn_triton`

## Current Defaults

The optional optimized configuration is `configs/optimal_transport_fast.json`.

Important fields:

- `sinkhorn_stop_threshold = 1e-3`
- `sinkhorn_warm_start = true`
- `sinkhorn_backend = "triton"` when Triton is available
- `runtime_fast_path = true`
- `runtime_debug_full_candidates = false`
- `runtime_debug_metrics = false`

The standard configuration is `configs/optimal_transport.json` and uses the POT backend by default. It can also be used with `OptimalTransportBatchChannel` for concurrent generation without enabling the CUDA fast path.

## Implementation Notes

1. Relaxing the Sinkhorn stopping threshold from `1e-6` to `1e-3` is the most reliable speed improvement observed in full generation runs.
2. Warm start support is connected in the batched torch/Triton path and helps avoid re-solving each step from a cold state.
3. The accelerated implementation moves most transport computation to CUDA, but full generation performance can still be dominated by host/device transfers and debug metadata assembly.
4. Avoid returning full candidate debug payloads on the hot path unless diagnosing a specific issue.
5. The Triton kernel is optional. If it is unavailable or a shape is unsupported, the channel falls back through the configured backend path.

## Profiling Targets

When profiling, split time into:

- `transport_seconds`: Sinkhorn or exact OT solving.
- `host_transfer_seconds`: GPU to CPU metadata transfer.
- `assembly_and_bookkeeping_seconds`: candidate assembly, record construction, routing, and per-step state updates.

For throughput measurements, use the batched channel with repeated prompts and the same generation settings used in the target experiment.

## Suggested Smoke Runs

Synthetic hot-path check:

```bash
PYTHONPATH=. python -m watermarking.channels.sinkhorn_triton
```

The minimal demo does not expose the optional CUDA acceleration mode. For plain batched generation, instantiate `OptimalTransportBatchChannel` directly with `configs/optimal_transport.json`; for the CUDA-oriented variant, use `configs/optimal_transport_fast.json`.

## Follow-Up Work

- Sweep `sinkhorn_num_iters` for the default `carrier_bits=4` setting.
- Keep debug candidate transfer disabled during benchmark runs.
- Profile the prefix-target assembly path separately from the transport solver.
- Validate Triton fallback behavior on non-CUDA environments.
