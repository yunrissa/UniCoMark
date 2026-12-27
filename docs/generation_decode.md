# Generation And Replay Decode

The main workflow separates generation from replay decoding while keeping the saved generation record small.

## Generate

```bash
PYTHONPATH=. python scripts/demo.py \
  --channel optimal_transport \
  --model_path <local-or-hf-model> \
  --temperature 1.0 \
  --top_k 64 \
  --top_p 0.95 \
  --max_new_tokens 128 \
  --min_new_tokens 128 \
  --total_message_bits 24 \
  --output outputs/unicomark_generation.json
```

The output contains:

- model and tokenizer information
- sampling parameters
- generation seed and watermark hash keys
- watermark configuration needed for replay
- generated text
- target watermark bits

The output intentionally does not contain prompts, generated token ids, runtime debug traces, decode results, or derived error-rate metrics.

For a prompt file, pass `--prompts_jsonl <path>` and `--prompt_field prompt`. Prompts are read for generation but are not written to the output.

For optimal-transport throughput tests, `--batch_size N` uses `OptimalTransportBatchChannel`.

By default, repeated generated prefixes are context-masked: if the same prefix has already appeared in the same generation stream, that step keeps the model sampling distribution unchanged and is not counted as a watermark observation. Pass `--repeated_prefix_policy rehash` only for compatibility experiments that intentionally rehash repeated prefixes with an occurrence count.

## Decode

```bash
PYTHONPATH=. python scripts/decode.py \
  --input outputs/unicomark_generation.json \
  --output outputs/unicomark_decode.json
```

The decoder reloads the tokenizer, rebuilds the channel from the saved watermark configuration, retokenizes each generated text, and recovers the watermark bits using majority decoding.

The decode output contains recovered bits, target bits, vote counts, and exact-match status. It does not require generation-time runtime metadata.

If the saved tokenizer path is not available on the current machine, pass `--model_path <local-or-hf-model>` to override it.

## Debug Path

Use `scripts/debug_demo.py` for development cases that need outer-code metadata, OSD details, or direct generation-time decode output. It is intentionally separate from the main generation/replay workflow.
