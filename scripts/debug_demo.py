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
from watermarking.channels import KGWChannel, OptimalTransportChannel, UnbiasedMultiLayerChannel
from watermarking.codecs import MajorityCodec
from watermarking.outer_codes import GeneralLinearCodeOSDCodec, ShortenedBCHOSDCodec


DEFAULT_PROMPT = "Write a concise paragraph about reliable communication over noisy channels."


def parse_bits(value: str | None, *, width: int, seed: int) -> list[int]:
    if value:
        cleaned = "".join(ch for ch in str(value).strip() if ch in "01")
        if not cleaned:
            raise ValueError("bit string must contain 0/1 characters.")
        return [int(ch) for ch in cleaned]
    rng = random.Random(int(seed))
    return [rng.randrange(2) for _ in range(int(width))]


def clean_debug_payload(value: Any) -> Any:
    excluded_keys = {
        "assumed_flip_rate",
        "llr_prior",
        "majority_decode_seconds",
        "osd_decode_seconds",
        "total_decode_seconds",
        "bit_error_rate",
    }
    if isinstance(value, dict):
        return {
            str(key): clean_debug_payload(item)
            for key, item in value.items()
            if str(key) not in excluded_keys and not str(key).endswith("_seconds")
        }
    if isinstance(value, list):
        return [clean_debug_payload(item) for item in value]
    return value


def load_model_and_tokenizer(args: argparse.Namespace):
    dtype_map = {
        "auto": "auto",
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_path,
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
    try:
        model = AutoModelForCausalLM.from_pretrained(args.model_path, dtype=dtype_map[args.dtype], **model_kwargs)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(args.model_path, torch_dtype=dtype_map[args.dtype], **model_kwargs)
    model = model.to(args.device)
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


def build_channel(args: argparse.Namespace, transformers_config: TransformersConfig):
    config_path = Path(args.config_path) if args.config_path else default_config_path(args.channel)
    channel_kwargs: dict[str, Any] = {}
    if args.repeated_prefix_policy:
        channel_kwargs["repeated_prefix_policy"] = str(args.repeated_prefix_policy)
    if args.token_mapping_path:
        channel_kwargs["token_mapping_mode"] = "file"
        channel_kwargs["token_mapping_path"] = str(args.token_mapping_path)
    if args.token_mapping_seed is not None:
        channel_kwargs["token_mapping_seed"] = int(args.token_mapping_seed)

    channel_map = {
        "optimal_transport": OptimalTransportChannel,
        "kgw": KGWChannel,
        "unbiased_multi_layer": UnbiasedMultiLayerChannel,
    }
    channel_cls = channel_map[str(args.channel)]
    return channel_cls(str(config_path), transformers_config, **channel_kwargs)


def default_config_path(channel: str) -> Path:
    names = {
        "optimal_transport": "optimal_transport.json",
        "kgw": "kgw.json",
        "unbiased_multi_layer": "unbiased_multi_layer.json",
    }
    return RELEASE_ROOT / "configs" / names[str(channel)]


def encode_message(args: argparse.Namespace, carrier_bits: int) -> tuple[list[int], list[int], Any, dict[str, Any]]:
    if args.codec == "majority":
        message_bits = parse_bits(args.message_bits, width=int(args.total_message_bits), seed=int(args.seed))
        codec = MajorityCodec(carrier_bits=int(carrier_bits))
        return message_bits, message_bits, codec, {"codec": "majority", "payload_num_bits": len(message_bits)}

    payload_bits = parse_bits(args.payload_bits, width=int(args.payload_bits_width), seed=int(args.seed))
    if args.codec == "general_linear":
        codec = GeneralLinearCodeOSDCodec(
            carrier_bits=int(carrier_bits),
            assumed_flip_rate=float(args.assumed_flip_rate),
            osd_order=int(args.osd_order),
            max_candidate_patterns=int(args.max_candidate_patterns),
            max_codeword_bits=int(args.max_codeword_bits),
            target_length_multiplier=float(args.target_length_multiplier),
        )
    elif args.codec == "shortened_bch":
        codec = ShortenedBCHOSDCodec(
            carrier_bits=int(carrier_bits),
            assumed_flip_rate=float(args.assumed_flip_rate),
            osd_order=int(args.osd_order),
            max_candidate_patterns=int(args.max_candidate_patterns),
            max_codeword_bits=int(args.max_codeword_bits),
            target_length_multiplier=float(args.target_length_multiplier),
        )
    else:
        raise ValueError(f"unsupported codec: {args.codec}")
    encoded = codec.encode_payload_bits(payload_bits)
    return payload_bits, [int(x) for x in encoded["outer_codeword_bits"]], codec, encoded


def decode_message(codec: Any, generation_info: dict[str, Any], encoded_meta: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    if args.codec == "majority":
        return codec.decode_from_generation_info(generation_info, total_message_bits=int(encoded_meta["payload_num_bits"]))
    return codec.decode_from_generation_info(
        generation_info,
        payload_num_bits=int(encoded_meta["payload_num_bits"]),
        total_message_bits=int(encoded_meta["outer_codeword_num_bits"]),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a single anonymized watermarking demo.")
    parser.add_argument("--model_path", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--config_path", default="")
    parser.add_argument("--channel", choices=["optimal_transport", "kgw", "unbiased_multi_layer"], default="optimal_transport")
    parser.add_argument("--codec", choices=["majority", "general_linear", "shortened_bch"], default="majority")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--device", default=("cuda" if torch.cuda.is_available() else "cpu"))
    parser.add_argument("--dtype", choices=["auto", "float16", "bfloat16", "float32"], default="auto")
    parser.add_argument("--local_files_only", action="store_true")
    parser.add_argument("--trust_remote_code", action="store_true")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--message_bits", default="")
    parser.add_argument("--total_message_bits", type=int, default=64)
    parser.add_argument("--payload_bits", default="")
    parser.add_argument("--payload_bits_width", type=int, default=32)
    parser.add_argument("--assumed_flip_rate", type=float, default=0.38)
    parser.add_argument("--osd_order", type=int, default=2)
    parser.add_argument("--max_candidate_patterns", type=int, default=20000)
    parser.add_argument("--max_codeword_bits", type=int, default=255)
    parser.add_argument("--target_length_multiplier", type=float, default=2.0)
    parser.add_argument("--token_mapping_path", default="")
    parser.add_argument("--token_mapping_seed", type=int, default=None)
    parser.add_argument("--repeated_prefix_policy", choices=["skip", "rehash"], default=None)
    parser.add_argument("--max_new_tokens", type=int, default=96)
    parser.add_argument("--min_new_tokens", type=int, default=32)
    parser.add_argument("--top_k", type=int, default=64)
    parser.add_argument("--top_p", type=float, default=0.95)
    parser.add_argument("--temperature", type=float, default=1.0)
    args = parser.parse_args()

    random.seed(int(args.seed))
    np.random.seed(int(args.seed))
    torch.manual_seed(int(args.seed))

    model, tokenizer = load_model_and_tokenizer(args)
    transformers_config = make_transformers_config(args, model, tokenizer)
    channel = build_channel(args, transformers_config)
    target_bits, channel_message, codec, encoded_meta = encode_message(args, int(channel.config.carrier_bits))

    generated_text = channel.generate_watermarked_text(args.prompt, message=channel_message)
    generation_info = channel.last_generation_info or {}
    decode_result = decode_message(codec, generation_info, encoded_meta, args)
    decoded_bits = decode_result.get("decoded_payload_bits") or decode_result.get("decoded_bits") or []

    print(
        json.dumps(
            {
                "channel": str(args.channel),
                "codec": str(args.codec),
                "carrier_bits": int(channel.config.carrier_bits),
                "target_bits": [int(x) for x in target_bits],
                "decoded_bits": [int(x) for x in decoded_bits],
                "generated_text": generated_text,
                "encoded": clean_debug_payload(encoded_meta),
                "decode": clean_debug_payload(decode_result),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
