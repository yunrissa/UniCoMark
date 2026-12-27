# Extensions

This file lists optional UniComark components that are not part of the main README workflow.

## GPU Batch Acceleration

The main README uses the standard optimal-transport channel for clarity. For throughput-oriented experiments, use:

- `watermarking/channels/optimal_transport_batch.py`
- `configs/optimal_transport_fast.json`
- `watermarking/channels/sinkhorn_triton.py` when Triton is available

`OptimalTransportBatchChannel` generates multiple prompts concurrently and keeps per-row messages independent. The CUDA-oriented configuration moves most repeated target assembly and Sinkhorn transport work onto the model device. This is intended for throughput experiments, not for the minimal demo path.

Basic API shape:

```python
from watermarking.channels import OptimalTransportBatchChannel

channel = OptimalTransportBatchChannel("configs/optimal_transport_fast.json", transformers_config)
texts = channel.generate_watermarked_texts(prompts, messages)
```

Use equal-length messages when possible; that lets the batched implementation keep more work on the GPU.

## Other Optional Components

- `watermarking/channels/kgw.py`: KGW-style heuristic sampling channel.
- `watermarking/channels/unbiased_multi_layer.py`: unbiased multi-layer heuristic sampling channel.
- `watermarking/codecs/majority.py`: majority-vote decoding for simple payload experiments.
- `watermarking/outer_codes/shortened_bch.py`: shortened BCH outer-code construction.
- `watermarking/token_mappings/embedding_mapping.py`: embedding-guided token-to-bit mapping builder.
- `scripts/debug_demo.py`: debug workflow that can inspect generation-time sampling records directly, so fast experiments can skip replay decoding from generated text.

These options are useful for ablations, robustness checks, and engineering tests. They are kept separate from the README path so the default UniComark workflow stays small and reproducible.
