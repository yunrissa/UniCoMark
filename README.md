# UniCoMark

[**UniCoMark: Unbiased and Robust Multi-bit LLM Watermarking via Co-design of Error-resilient Recovery and Sampling**](https://openreview.net/forum?id=bVmK5Grycd)  
Yunkai Zhao, Yanxue Jia, and Binghui Wang · **ICLR 2027**

UniCoMark embeds a multi-bit source identifier in LLM-generated text. The detector recovers the message without access to the original prompt or the LLM’s output distribution.

## How it works

**The recovery objective directly induces the sampling objective.**

- **Message recovery.** UniCoMark encodes the payload as a fixed-length linear codeword. The detector combines repeated observations of each codeword bit and uses [ordered statistics decoding (OSD)](watermarking/codecs/linear_osd.py) to recover the message even when some observations are corrupted or removed.
- **Unbiased sampling.** The detector sums the Hamming mismatch over the observed tokens. At each generation step, the [optimal transport sampler](watermarking/channels/optimal_transport.py) minimizes the expected Hamming mismatch between the token label and its target while preserving the host LLM’s sampling distribution.

On C4 RealNewsLike with Llama-3.1-8B, UniCoMark recovers **94.9%** of 32-bit messages from 256 generated tokens, compared with 60.2% for the strongest baseline.

## Quick start

Run the following commands from the repository root to embed a 32-bit message in 256 generated tokens and recover it with OSD-2.

```bash
python -m pip install -r requirements.txt

python scripts/debug_demo.py \
  --model_path Qwen/Qwen2.5-1.5B-Instruct \
  --channel optimal_transport --codec general_linear \
  --payload_bits_width 32 --osd_order 2 \
  --min_new_tokens 256 --max_new_tokens 256 --top_p 1.0
```

The demo decodes the observations recorded during generation. Compare `decoded_bits` with `target_bits` in the JSON output. A message is recovered correctly when all 32 bits match.

[Decoding from saved text with majority voting](docs/generation_decode.md) · [Batch generation](docs/batched_generation.md)
