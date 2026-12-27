# Batched Generation

The package provides two optimal-transport channel entry points:

- `OptimalTransportChannel`: single-sample generation.
- `OptimalTransportBatchChannel`: concurrent generation for a batch of prompts and messages.

The batched channel can use the standard configuration:

```python
from watermarking import TransformersConfig
from watermarking.channels import OptimalTransportBatchChannel
from watermarking.codecs import MajorityCodec

transformers_config = TransformersConfig(
    model=model,
    tokenizer=tokenizer,
    device="cuda",
    max_new_tokens=128,
    min_new_tokens=128,
    do_sample=True,
    temperature=1.0,
    top_k=64,
    top_p=0.95,
    pad_token_id=tokenizer.pad_token_id,
)

channel = OptimalTransportBatchChannel(
    "configs/optimal_transport.json",
    transformers_config,
)

prompts = ["First prompt", "Second prompt"]
messages = [
    [0, 1, 1, 0],
    [1, 0, 1, 1],
]

texts = channel.generate_watermarked_texts(prompts, messages)
generation_infos = channel.last_generation_infos

codec = MajorityCodec(carrier_bits=channel.config.carrier_bits)
decoded = [
    codec.decode_from_generation_info(info, total_message_bits=len(message))
    for info, message in zip(generation_infos, messages)
]
```

`prompts` and `messages` must have the same length. Each message is routed independently for its row. Equal-length messages allow the batched channel to keep more target-resolution work on the model device; variable-length messages are accepted but may use a slower path.

Repeated-prefix handling is controlled by `repeated_prefix_policy`. The default `skip` policy context-masks repeated prefixes so they do not participate in watermark sampling or decoding. The optional `rehash` policy keeps watermarking repeated prefixes by mixing in the per-row occurrence count.

The default demo uses the single-sample path to keep the command-line interface small. Throughput experiments should instantiate `OptimalTransportBatchChannel` directly and call `generate_watermarked_texts`.

## Optional Fast Path

Plain batched generation can use `configs/optimal_transport.json`. The optional CUDA-oriented configuration is `configs/optimal_transport_fast.json`, which enables additional runtime fast-path settings and may use the Triton Sinkhorn backend when available.

The fast path is an implementation option for batched generation, not a separate public demo mode.
