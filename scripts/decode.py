from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch
from transformers import AutoTokenizer

RELEASE_ROOT = Path(__file__).resolve().parents[1]
if str(RELEASE_ROOT) not in sys.path:
    sys.path.insert(0, str(RELEASE_ROOT))

from watermarking import TransformersConfig
from watermarking.channels import KGWChannel, OptimalTransportChannel, UnbiasedMultiLayerChannel


def load_payload(path: str) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_tokenizer(model_path: str, *, local_files_only: bool, trust_remote_code: bool) -> Any:
    tokenizer = AutoTokenizer.from_pretrained(
        str(model_path),
        local_files_only=bool(local_files_only),
        trust_remote_code=bool(trust_remote_code),
    )
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def build_channel(payload: dict[str, Any], tokenizer: Any, args: argparse.Namespace) -> Any:
    model_info = dict(payload.get("model") or {})
    vocab_size = int(args.vocab_size or model_info.get("vocab_size") or len(tokenizer))
    transformers_config = TransformersConfig(
        model=None,
        tokenizer=tokenizer,
        vocab_size=int(vocab_size),
        device=str(args.device),
    )
    channel_name = str(payload.get("channel", "optimal_transport"))
    config = dict((payload.get("watermark") or {}).get("config") or {})
    if not config:
        raise ValueError("input payload does not contain watermark.config.")
    channel_map = {
        "optimal_transport": OptimalTransportChannel,
        "kgw": KGWChannel,
        "unbiased_multi_layer": UnbiasedMultiLayerChannel,
    }
    if channel_name not in channel_map:
        raise ValueError(f"unsupported channel: {channel_name}")
    return channel_map[channel_name](config, transformers_config)


def bits_to_int(bits: list[int]) -> int | None:
    if not bits:
        return None
    return int("".join(str(int(x)) for x in bits), 2)


def decode_records(channel: Any, payload: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for record in list(payload.get("records") or []):
        target_bits = [int(x) for x in list(record.get("target_bits") or [])]
        generated_text = str(record.get("generated_text", ""))
        decoded = channel.decode_generated_text(
            generated_text,
            total_message_bits=len(target_bits),
        )
        decode_result = dict(decoded.get("decode_result") or {})
        decoded_bits = [int(x) for x in list(decode_result.get("decoded_bits") or [])]
        rows.append(
            {
                "record_index": int(record.get("record_index", len(rows))),
                "target_bits": target_bits,
                "decoded_bits": decoded_bits,
                "decoded_value": bits_to_int(decoded_bits),
                "exact_match": bool(decoded_bits[: len(target_bits)] == target_bits),
                "num_observations": int(decode_result.get("num_observations", 0)),
                "votes_ones": [int(x) for x in list(decode_result.get("ones_per_bit") or [])],
                "votes_zeros": [int(x) for x in list(decode_result.get("zeros_per_bit") or [])],
                "votes_total": [int(x) for x in list(decode_result.get("votes_per_bit") or [])],
            }
        )
    return rows


def write_output(payload: dict[str, Any], output_path: str) -> None:
    text = json.dumps(payload, ensure_ascii=False, indent=2)
    if str(output_path).strip():
        path = Path(str(output_path))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text + "\n", encoding="utf-8")
    else:
        print(text)


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay-decode UniComark generation records from text.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", default="")
    parser.add_argument("--model_path", default="", help="Tokenizer path override. Defaults to input model.tokenizer_path.")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--vocab_size", type=int, default=0)
    parser.add_argument("--local_files_only", action="store_true")
    parser.add_argument("--trust_remote_code", action="store_true")
    args = parser.parse_args()

    payload = load_payload(str(args.input))
    model_info = dict(payload.get("model") or {})
    tokenizer_path = str(args.model_path or model_info.get("tokenizer_path") or model_info.get("model_path") or "")
    if not tokenizer_path:
        raise ValueError("tokenizer path is required; provide --model_path or include model.tokenizer_path in the input.")
    local_files_only = bool(args.local_files_only or model_info.get("local_files_only", False))
    trust_remote_code = bool(args.trust_remote_code or model_info.get("trust_remote_code", False))

    tokenizer = load_tokenizer(
        tokenizer_path,
        local_files_only=local_files_only,
        trust_remote_code=trust_remote_code,
    )
    channel = build_channel(payload, tokenizer, args)
    rows = decode_records(channel, payload)
    result = {
        "schema": "unicomark_decode_v1",
        "source_schema": str(payload.get("schema", "")),
        "channel": str(payload.get("channel", "optimal_transport")),
        "codec": "majority",
        "model": {
            "tokenizer_path": tokenizer_path,
            "vocab_size": int(channel.config.vocab_size),
            "device": str(args.device),
        },
        "watermark": {
            "config": dict((payload.get("watermark") or {}).get("config") or {}),
        },
        "records": rows,
    }
    write_output(result, str(args.output))


if __name__ == "__main__":
    main()
