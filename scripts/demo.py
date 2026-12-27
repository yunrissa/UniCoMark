from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

RELEASE_ROOT = Path(__file__).resolve().parents[1]
if str(RELEASE_ROOT) not in sys.path:
    sys.path.insert(0, str(RELEASE_ROOT))

from watermarking import TransformersConfig
from watermarking.channels import KGWChannel, OptimalTransportBatchChannel, OptimalTransportChannel, UnbiasedMultiLayerChannel


DEFAULT_PROMPT = "Write a concise paragraph about reliable communication over noisy channels."
DEFAULT_MODEL_PATH = "Qwen/Qwen2.5-1.5B-Instruct"


def set_seed(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def parse_dtype(name: str) -> Any:
    return {
        "auto": "auto",
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }[str(name).lower()]


def load_model_and_tokenizer(args: argparse.Namespace) -> tuple[Any, Any]:
    tokenizer = AutoTokenizer.from_pretrained(
        str(args.model_path),
        local_files_only=bool(args.local_files_only),
        trust_remote_code=bool(args.trust_remote_code),
    )
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token
    model_kwargs = {
        "local_files_only": bool(args.local_files_only),
        "trust_remote_code": bool(args.trust_remote_code),
        "low_cpu_mem_usage": True,
    }
    dtype = parse_dtype(str(args.dtype))
    try:
        model = AutoModelForCausalLM.from_pretrained(str(args.model_path), dtype=dtype, **model_kwargs)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(str(args.model_path), torch_dtype=dtype, **model_kwargs)
    model = model.to(str(args.device))
    model.eval()
    return model, tokenizer


def make_transformers_config(args: argparse.Namespace, model: Any, tokenizer: Any) -> TransformersConfig:
    gen_kwargs: dict[str, Any] = {
        "max_new_tokens": int(args.max_new_tokens),
        "min_new_tokens": int(args.min_new_tokens),
        "do_sample": True,
        "temperature": float(args.temperature),
        "top_k": int(args.top_k),
        "top_p": float(args.top_p),
    }
    if tokenizer.pad_token_id is not None:
        gen_kwargs["pad_token_id"] = int(tokenizer.pad_token_id)
    return TransformersConfig(
        model=model,
        tokenizer=tokenizer,
        device=str(args.device),
        **gen_kwargs,
    )


def default_config_path(channel: str) -> Path:
    names = {
        "optimal_transport": "optimal_transport.json",
        "kgw": "kgw.json",
        "unbiased_multi_layer": "unbiased_multi_layer.json",
    }
    return RELEASE_ROOT / "configs" / names[str(channel)]


def use_batch_channel(args: argparse.Namespace) -> bool:
    return str(args.channel) == "optimal_transport" and int(args.batch_size) > 1


def build_channel(args: argparse.Namespace, transformers_config: TransformersConfig) -> Any:
    config_path = Path(args.config_path) if args.config_path else default_config_path(str(args.channel))
    channel_kwargs: dict[str, Any] = {}
    if args.repeated_prefix_policy:
        channel_kwargs["repeated_prefix_policy"] = str(args.repeated_prefix_policy)
    if str(args.channel) == "optimal_transport":
        if args.token_mapping_path:
            channel_kwargs["token_mapping_mode"] = "file"
            channel_kwargs["token_mapping_path"] = str(args.token_mapping_path)
        if args.token_mapping_seed is not None:
            channel_kwargs["token_mapping_seed"] = int(args.token_mapping_seed)

    channel_map = {
        "optimal_transport": OptimalTransportBatchChannel if use_batch_channel(args) else OptimalTransportChannel,
        "kgw": KGWChannel,
        "unbiased_multi_layer": UnbiasedMultiLayerChannel,
    }
    return channel_map[str(args.channel)](str(config_path), transformers_config, **channel_kwargs)


def parse_bits(value: str | None, *, width: int, rng: random.Random) -> list[int]:
    if value:
        cleaned = "".join(ch for ch in str(value).strip() if ch in "01")
        if not cleaned:
            raise ValueError("bit string must contain 0/1 characters.")
        return [int(ch) for ch in cleaned]
    return [rng.randrange(2) for _ in range(int(width))]


def load_prompts(args: argparse.Namespace) -> list[str]:
    if str(args.prompts_jsonl).strip():
        path = Path(str(args.prompts_jsonl)).expanduser()
        prompts: list[str] = []
        with path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                stripped = line.strip()
                if not stripped:
                    continue
                payload = json.loads(stripped)
                if not isinstance(payload, dict):
                    prompts.append(str(payload))
                    continue
                if str(args.prompt_field) not in payload:
                    raise ValueError(f"missing prompt field '{args.prompt_field}' on line {line_number}.")
                prompts.append(str(payload[str(args.prompt_field)]))
                if int(args.limit) > 0 and len(prompts) >= int(args.limit):
                    break
        if not prompts:
            raise ValueError(f"no prompts found in {path}.")
        return prompts
    return [str(args.prompt)]


def final_config_dict(channel: Any) -> dict[str, Any]:
    config = channel.config
    payload = dict(getattr(config, "config_dict", {}) or {})
    payload.update(
        {
            "ngram_len": int(config.ngram_len),
            "keys": [int(x) for x in list(config.keys)],
            "carrier_bits": int(config.carrier_bits),
            "candidate_top_k": int(config.candidate_top_k),
            "align_ngram_prefix": bool(config.align_ngram_prefix),
            "repeated_prefix_policy": str(config.repeated_prefix_policy),
        }
    )
    for name in (
        "mask_key",
        "routing_key",
        "token_mapping_mode",
        "token_mapping_seed",
        "token_mapping_path",
        "ot_solver",
        "sinkhorn_backend",
        "sinkhorn_reg",
        "sinkhorn_num_iters",
        "sinkhorn_stop_threshold",
        "sinkhorn_warm_start",
        "fallback_to_original",
        "ot_original_mix_ratio",
        "target_beta",
        "repeated_prefix_policy",
        "kgw_delta",
        "multi_layer_delta",
        "multi_layer_alpha",
    ):
        if hasattr(config, name):
            value = getattr(config, name)
            if isinstance(value, np.generic):
                value = value.item()
            payload[name] = value
    return payload


def clean_model_name(path: str) -> str:
    text = str(path).rstrip("/").strip()
    return text.split("/")[-1] if text else ""


def generate_rows(args: argparse.Namespace, channel: Any, prompts: list[str], messages: list[list[int]]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    if use_batch_channel(args):
        batch_size = max(1, int(args.batch_size))
        for start in range(0, len(prompts), batch_size):
            prompt_batch = prompts[start : start + batch_size]
            message_batch = messages[start : start + batch_size]
            texts = channel.generate_watermarked_texts(prompt_batch, message_batch)
            for local_index, text in enumerate(texts):
                record_index = start + local_index
                records.append(
                    {
                        "record_index": int(record_index),
                        "target_bits": [int(x) for x in message_batch[local_index]],
                        "generated_text": str(text),
                    }
                )
        return records

    for record_index, (prompt, message_bits) in enumerate(zip(prompts, messages)):
        text = channel.generate_watermarked_text(str(prompt), message=[int(x) for x in message_bits])
        records.append(
            {
                "record_index": int(record_index),
                "target_bits": [int(x) for x in message_bits],
                "generated_text": str(text),
            }
        )
    return records


def write_output(payload: dict[str, Any], output_path: str) -> None:
    text = json.dumps(payload, ensure_ascii=False, indent=2)
    if str(output_path).strip():
        path = Path(str(output_path))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text + "\n", encoding="utf-8")
    else:
        print(text)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate UniComark watermark records without retaining prompts.")
    parser.add_argument("--model_path", default=DEFAULT_MODEL_PATH)
    parser.add_argument("--config_path", default="")
    parser.add_argument("--channel", choices=["optimal_transport", "kgw", "unbiased_multi_layer"], default="optimal_transport")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--prompts_jsonl", default="")
    parser.add_argument("--prompt_field", default="prompt")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--output", default="")
    parser.add_argument("--device", default=("cuda" if torch.cuda.is_available() else "cpu"))
    parser.add_argument("--dtype", choices=["auto", "float16", "bfloat16", "float32"], default="auto")
    parser.add_argument("--local_files_only", action="store_true")
    parser.add_argument("--trust_remote_code", action="store_true")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--message_seed", type=int, default=None)
    parser.add_argument("--message_bits", default="")
    parser.add_argument("--total_message_bits", type=int, default=64)
    parser.add_argument("--token_mapping_path", default="")
    parser.add_argument("--token_mapping_seed", type=int, default=None)
    parser.add_argument("--repeated_prefix_policy", choices=["skip", "rehash"], default=None)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--max_new_tokens", type=int, default=96)
    parser.add_argument("--min_new_tokens", type=int, default=32)
    parser.add_argument("--top_k", type=int, default=64)
    parser.add_argument("--top_p", type=float, default=0.95)
    parser.add_argument("--temperature", type=float, default=1.0)
    args = parser.parse_args()

    set_seed(int(args.seed))
    prompts = load_prompts(args)
    message_rng = random.Random(int(args.seed if args.message_seed is None else args.message_seed))
    messages = [
        parse_bits(args.message_bits, width=int(args.total_message_bits), rng=message_rng)
        for _ in range(len(prompts))
    ]

    model, tokenizer = load_model_and_tokenizer(args)
    transformers_config = make_transformers_config(args, model, tokenizer)
    channel = build_channel(args, transformers_config)
    records = generate_rows(args, channel, prompts, messages)

    payload = {
        "schema": "unicomark_generation_v1",
        "channel": str(args.channel),
        "channel_impl": "batch" if use_batch_channel(args) else "single",
        "codec": "majority",
        "model": {
            "model_name": clean_model_name(str(args.model_path)),
            "model_path": str(args.model_path),
            "tokenizer_path": str(args.model_path),
            "dtype": str(args.dtype),
            "device": str(args.device),
            "vocab_size": int(transformers_config.vocab_size),
            "local_files_only": bool(args.local_files_only),
            "trust_remote_code": bool(args.trust_remote_code),
        },
        "sampling": {
            "do_sample": True,
            "temperature": float(args.temperature),
            "top_k": int(args.top_k),
            "top_p": float(args.top_p),
            "max_new_tokens": int(args.max_new_tokens),
            "min_new_tokens": int(args.min_new_tokens),
        },
        "seeds": {
            "generation_seed": int(args.seed),
            "message_seed": int(args.seed if args.message_seed is None else args.message_seed),
            "hash_keys": [int(x) for x in list(channel.config.keys)],
            "token_mapping_seed": None
            if not hasattr(channel.config, "token_mapping_seed")
            else int(channel.config.token_mapping_seed),
        },
        "watermark": {
            "config": final_config_dict(channel),
        },
        "records": records,
    }
    write_output(payload, str(args.output))


if __name__ == "__main__":
    main()
