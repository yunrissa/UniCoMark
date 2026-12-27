from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

try:
    from .random_mapping import TokenBitMapping
except ImportError:  # pragma: no cover - allows direct script execution.
    from random_mapping import TokenBitMapping


DEFAULT_MODEL_PATH = "Qwen/Qwen3-4B-base"


def _load_model_and_tokenizer(
    model_path: str,
    *,
    device: str,
    dtype_name: str,
    local_files_only: bool,
):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype_map = {
        "auto": "auto",
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }
    load_dtype = dtype_map[str(dtype_name).lower()]
    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        local_files_only=bool(local_files_only),
        trust_remote_code=True,
    )
    model_kwargs = {
        "local_files_only": bool(local_files_only),
        "trust_remote_code": True,
        "low_cpu_mem_usage": True,
    }
    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            dtype=load_dtype,
            **model_kwargs,
        )
    except TypeError:
        # Backward compatibility with transformers versions that still expect
        # `torch_dtype` instead of `dtype`.
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=load_dtype,
            **model_kwargs,
        )
    model = model.to(device)
    model.eval()
    return model, tokenizer


def _extract_normalized_embeddings(model: Any) -> torch.Tensor:
    input_embeddings = model.get_input_embeddings()
    if input_embeddings is None or getattr(input_embeddings, "weight", None) is None:
        raise ValueError("model.get_input_embeddings().weight is unavailable.")
    weight = input_embeddings.weight.detach().float().cpu()
    return torch.nn.functional.normalize(weight, p=2.0, dim=1, eps=1e-12)


def _normalize_token_text(token_text: str) -> str:
    normalized = str(token_text)
    for marker in ("Ġ", "▁"):
        normalized = normalized.replace(marker, " ")
    normalized = normalized.replace("Ċ", "\n").replace("ĉ", "\n")
    return normalized.strip()


def _token_priority_from_text(token_text: str, token_id: int, special_ids: set[int]) -> tuple[int, int, int]:
    if int(token_id) in special_ids:
        return (-100, 0, -int(token_id))
    normalized = _normalize_token_text(str(token_text))
    if not normalized:
        return (0, 0, -int(token_id))
    has_alpha = any(ch.isalpha() for ch in normalized)
    has_alnum = any(ch.isalnum() for ch in normalized)
    punct_only = all((not ch.isalnum()) for ch in normalized)
    priority = 0
    if has_alpha:
        priority += 4
    elif has_alnum:
        priority += 3
    elif not punct_only:
        priority += 1
    if len(normalized) >= 2:
        priority += 1
    if " " not in normalized and "\n" not in normalized:
        priority += 1
    return (priority, len(normalized), -int(token_id))


def _select_semantic_token_ids(
    *,
    token_texts: list[str],
    special_ids: set[int],
    semantic_top_tokens: int,
) -> np.ndarray:
    scored: list[tuple[tuple[int, int, int], int]] = []
    for token_id, token_text in enumerate(token_texts):
        score = _token_priority_from_text(str(token_text), int(token_id), special_ids)
        if score[0] <= 0:
            continue
        scored.append((score, int(token_id)))
    scored.sort(key=lambda item: item[0], reverse=True)
    if int(semantic_top_tokens) > 0:
        scored = scored[: int(semantic_top_tokens)]
    return np.asarray([token_id for _, token_id in scored], dtype=np.int64)


def _build_neighbor_graph(
    embeddings: torch.Tensor,
    *,
    neighbor_k: int,
    batch_size: int,
    similarity_threshold: float,
    device: str,
) -> tuple[np.ndarray, np.ndarray]:
    num_tokens = int(embeddings.shape[0])
    if num_tokens <= 0:
        return (
            np.zeros((0, 0), dtype=np.int32),
            np.zeros((0, 0), dtype=np.float32),
        )
    if num_tokens == 1:
        return (
            np.full((1, 0), -1, dtype=np.int32),
            np.zeros((1, 0), dtype=np.float32),
        )
    k = min(max(int(neighbor_k), 1), num_tokens - 1)
    work = embeddings.to(device)
    neighbor_indices = np.full((num_tokens, k), -1, dtype=np.int32)
    neighbor_weights = np.zeros((num_tokens, k), dtype=np.float32)
    for start in range(0, num_tokens, int(batch_size)):
        end = min(start + int(batch_size), num_tokens)
        chunk = work[start:end]
        sims = torch.matmul(chunk, work.T)
        row_ids = torch.arange(end - start, device=work.device)
        col_ids = torch.arange(start, end, device=work.device)
        sims[row_ids, col_ids] = -1e9
        topk = torch.topk(sims, k=k, dim=1)
        top_values = topk.values.detach().cpu().numpy().astype(np.float32)
        top_indices = topk.indices.detach().cpu().numpy().astype(np.int32)
        top_values = np.clip(top_values, a_min=float(similarity_threshold), a_max=None)
        top_values = top_values - float(similarity_threshold)
        valid_mask = top_values > 0.0
        top_indices[~valid_mask] = -1
        # Square the residual similarity so only very close neighbors dominate.
        top_values = np.square(top_values, dtype=np.float32)
        top_values[~valid_mask] = 0.0
        neighbor_indices[start:end] = top_indices
        neighbor_weights[start:end] = top_values
    return neighbor_indices, neighbor_weights


def _build_codebook_bits(k_bits: int) -> np.ndarray:
    codebook_size = 1 << int(k_bits)
    bit_strings = [
        [int(ch) for ch in format(code_value, f"0{int(k_bits)}b")]
        for code_value in range(codebook_size)
    ]
    return np.asarray(bit_strings, dtype=np.uint8)


def _build_hamming_matrix(codebook_bits: np.ndarray) -> np.ndarray:
    return np.sum(
        np.bitwise_xor(codebook_bits[:, None, :], codebook_bits[None, :, :]),
        axis=2,
        dtype=np.int16,
    ).astype(np.float32)


def _build_codeword_seed_order(codebook_size: int, seed: int) -> np.ndarray:
    if codebook_size <= 1:
        return np.arange(codebook_size, dtype=np.int64)
    rng = np.random.default_rng(int(seed))
    half = codebook_size // 2
    bases = rng.permutation(half).astype(np.int64)
    order: list[int] = []
    all_ones = codebook_size - 1
    for base in bases.tolist():
        order.append(int(base))
        order.append(int(base ^ all_ones))
    return np.asarray(order[:codebook_size], dtype=np.int64)


def _weighted_neighbor_hamming(
    assignments: np.ndarray,
    neighbor_indices: np.ndarray,
    neighbor_weights: np.ndarray,
    hamming_matrix: np.ndarray,
) -> float | None:
    total_weight = 0.0
    total_hamming = 0.0
    for token_pos in range(int(assignments.size)):
        token_code = int(assignments[token_pos])
        if token_code < 0:
            continue
        for neighbor_pos, weight in zip(neighbor_indices[token_pos], neighbor_weights[token_pos]):
            if int(neighbor_pos) < 0 or float(weight) <= 0.0:
                continue
            neighbor_code = int(assignments[int(neighbor_pos)])
            if neighbor_code < 0:
                continue
            total_weight += float(weight)
            total_hamming += float(weight) * float(hamming_matrix[token_code, neighbor_code])
    if total_weight <= 0.0:
        return None
    return float(total_hamming / total_weight)


def _greedy_semantic_assignment(
    neighbor_indices: np.ndarray,
    neighbor_weights: np.ndarray,
    hamming_matrix: np.ndarray,
    *,
    seed: int,
    balance_penalty: float,
) -> tuple[np.ndarray, np.ndarray]:
    num_tokens = int(neighbor_indices.shape[0])
    codebook_size = int(hamming_matrix.shape[0])
    assignments = np.full((num_tokens,), -1, dtype=np.int64)
    base_capacity = num_tokens // max(codebook_size, 1)
    extra = num_tokens % max(codebook_size, 1)
    capacities = np.full((codebook_size,), base_capacity, dtype=np.int64)
    if extra > 0:
        capacities[:extra] += 1
    loads = np.zeros((codebook_size,), dtype=np.int64)
    code_order = _build_codeword_seed_order(codebook_size, seed=int(seed))
    code_rank = np.empty((codebook_size,), dtype=np.int64)
    code_rank[code_order] = np.arange(codebook_size, dtype=np.int64)
    rng = np.random.default_rng(int(seed))
    degrees = np.sum(neighbor_weights, axis=1, dtype=np.float64)
    jitter = rng.random(num_tokens) * 1e-9
    assignment_order = np.argsort(-(degrees + jitter))
    for token_pos in assignment_order.tolist():
        available = loads < capacities
        if not np.any(available):
            raise RuntimeError("no codewords with remaining capacity.")
        token_neighbors = neighbor_indices[token_pos]
        token_weights = neighbor_weights[token_pos]
        valid_neighbor_mask = token_neighbors >= 0
        if np.any(valid_neighbor_mask):
            valid_neighbors = token_neighbors[valid_neighbor_mask]
            valid_weights = token_weights[valid_neighbor_mask].astype(np.float64, copy=False)
            assigned_mask = assignments[valid_neighbors] >= 0
            valid_neighbors = valid_neighbors[assigned_mask]
            valid_weights = valid_weights[assigned_mask]
        else:
            valid_neighbors = np.zeros((0,), dtype=np.int32)
            valid_weights = np.zeros((0,), dtype=np.float64)
        if valid_neighbors.size > 0:
            neighbor_codes = assignments[valid_neighbors]
            scores = np.sum(
                hamming_matrix[:, neighbor_codes] * valid_weights[None, :],
                axis=1,
                dtype=np.float64,
            )
            fill_ratio = np.divide(
                loads.astype(np.float64),
                np.maximum(capacities.astype(np.float64), 1.0),
            )
            scores = scores - float(balance_penalty) * fill_ratio
            scores[~available] = -1e18
            best_score = float(np.max(scores[available]))
            candidates = np.flatnonzero(available & (scores >= (best_score - 1e-9)))
        else:
            min_load = int(np.min(loads[available]))
            candidates = np.flatnonzero(available & (loads == min_load))
        if candidates.size <= 0:
            candidates = np.flatnonzero(available)
        candidate_loads = loads[candidates]
        min_candidate_load = int(np.min(candidate_loads))
        candidates = candidates[candidate_loads == min_candidate_load]
        best_rank = int(np.min(code_rank[candidates]))
        chosen_code = int(candidates[code_rank[candidates] == best_rank][0])
        assignments[token_pos] = chosen_code
        loads[chosen_code] += 1
    return assignments, capacities


def _build_random_mapping(
    *,
    vocab_size: int,
    k_bits: int,
    mapping_seed: int,
) -> np.ndarray:
    return TokenBitMapping(
        vocab_size=int(vocab_size),
        k_bits=int(k_bits),
        mapping_mode="random",
        mapping_seed=int(mapping_seed),
    ).token_bit_values.astype(np.int64)


def _load_token_texts_from_path(path: str, *, vocab_size: int) -> list[str]:
    token_path = Path(path)
    suffix = token_path.suffix.lower()
    if suffix == ".json":
        payload = json.loads(token_path.read_text(encoding="utf-8"))
        raw_values = payload.get("token_texts") if isinstance(payload, dict) else payload
        if raw_values is None:
            raise ValueError("token text json must be a list or contain a 'token_texts' field.")
        token_texts = [str(value) for value in list(raw_values)]
    else:
        token_texts = token_path.read_text(encoding="utf-8").splitlines()
    if len(token_texts) != int(vocab_size):
        raise ValueError(
            f"token text size mismatch: expected {int(vocab_size)} entries, got {len(token_texts)}."
        )
    return token_texts


def _infer_special_token_ids(token_texts: list[str]) -> set[int]:
    special_markers = {
        "[pad]",
        "[unk]",
        "[cls]",
        "[sep]",
        "[mask]",
        "<pad>",
        "<unk>",
        "<bos>",
        "<eos>",
        "<s>",
        "</s>",
    }
    special_ids: set[int] = set()
    for token_id, token_text in enumerate(token_texts):
        normalized = _normalize_token_text(str(token_text)).lower()
        if normalized in special_markers or normalized.startswith("<|") or normalized.endswith("|>"):
            special_ids.add(int(token_id))
    return special_ids


def _load_semantic_source(
    *,
    model_path: str,
    embedding_path: str,
    token_text_path: str,
    vocab_size: int | None,
    device: str,
    dtype_name: str,
    local_files_only: bool,
) -> tuple[torch.Tensor, list[str], set[int], dict[str, Any]]:
    if str(embedding_path).strip():
        raw_embeddings = np.load(Path(embedding_path))
        embedding_matrix = np.asarray(raw_embeddings, dtype=np.float32)
        if embedding_matrix.ndim != 2 or embedding_matrix.shape[0] <= 0:
            raise ValueError("embedding_path must point to a 2D .npy array shaped [vocab_size, dim].")
        resolved_vocab_size = int(embedding_matrix.shape[0])
        if vocab_size is not None and int(vocab_size) != int(resolved_vocab_size):
            raise ValueError(
                f"--vocab_size={int(vocab_size)} does not match embedding vocab_size={int(resolved_vocab_size)}."
            )
        if str(token_text_path).strip():
            token_texts = _load_token_texts_from_path(
                str(token_text_path),
                vocab_size=int(resolved_vocab_size),
            )
        else:
            token_texts = [f"token_{token_id}" for token_id in range(int(resolved_vocab_size))]
        special_ids = _infer_special_token_ids(token_texts)
        normalized_embeddings = torch.nn.functional.normalize(
            torch.as_tensor(embedding_matrix, dtype=torch.float32),
            p=2.0,
            dim=1,
            eps=1e-12,
        )
        source_info = {
            "source_type": "embedding_file",
            "embedding_path": str(embedding_path),
            "token_text_path": str(token_text_path),
        }
        return normalized_embeddings, token_texts, special_ids, source_info

    model, tokenizer = _load_model_and_tokenizer(
        model_path,
        device=str(device),
        dtype_name=str(dtype_name),
        local_files_only=bool(local_files_only),
    )
    try:
        embedding_matrix = _extract_normalized_embeddings(model)
        token_texts = [
            str(tokenizer.convert_ids_to_tokens(int(token_id)))
            for token_id in range(int(embedding_matrix.shape[0]))
        ]
        special_ids = {int(x) for x in getattr(tokenizer, "all_special_ids", [])}
    finally:
        del tokenizer
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    source_info = {
        "source_type": "model_embeddings",
        "model_path": str(model_path),
        "device": str(device),
        "dtype": str(dtype_name),
        "local_files_only": bool(local_files_only),
    }
    return embedding_matrix, token_texts, special_ids, source_info


def _build_embedding_heuristic_mapping(
    *,
    model_path: str,
    embedding_path: str,
    token_text_path: str,
    vocab_size: int | None,
    k_bits: int,
    mapping_seed: int,
    device: str,
    dtype_name: str,
    local_files_only: bool,
    semantic_top_tokens: int,
    neighbor_k: int,
    similarity_threshold: float,
    batch_size: int,
    balance_penalty: float,
) -> tuple[np.ndarray, dict[str, Any]]:
    embedding_matrix, token_texts, special_ids, source_info = _load_semantic_source(
        model_path=str(model_path),
        embedding_path=str(embedding_path),
        token_text_path=str(token_text_path),
        vocab_size=None if vocab_size is None else int(vocab_size),
        device=str(device),
        dtype_name=str(dtype_name),
        local_files_only=bool(local_files_only),
    )
    try:
        resolved_vocab_size = int(embedding_matrix.shape[0])
        base_mapping = _build_random_mapping(
            vocab_size=int(resolved_vocab_size),
            k_bits=int(k_bits),
            mapping_seed=int(mapping_seed),
        )
        selected_token_ids = _select_semantic_token_ids(
            token_texts=token_texts,
            special_ids=special_ids,
            semantic_top_tokens=int(semantic_top_tokens),
        )
        if selected_token_ids.size <= 1:
            summary = {
                "selected_token_count": int(selected_token_ids.size),
                "message": "semantic candidate set is too small; fell back to random only.",
            }
            return base_mapping.astype(np.int64), summary
        selected_embeddings = embedding_matrix[selected_token_ids]
        neighbor_indices, neighbor_weights = _build_neighbor_graph(
            selected_embeddings,
            neighbor_k=int(neighbor_k),
            batch_size=int(batch_size),
            similarity_threshold=float(similarity_threshold),
            device=str(device),
        )
        codebook_bits = _build_codebook_bits(int(k_bits))
        hamming_matrix = _build_hamming_matrix(codebook_bits)
        semantic_assignments, capacities = _greedy_semantic_assignment(
            neighbor_indices,
            neighbor_weights,
            hamming_matrix,
            seed=int(mapping_seed),
            balance_penalty=float(balance_penalty),
        )
        base_selected_assignments = base_mapping[selected_token_ids]
        semantic_neighbor_hamming = _weighted_neighbor_hamming(
            semantic_assignments,
            neighbor_indices,
            neighbor_weights,
            hamming_matrix,
        )
        base_neighbor_hamming = _weighted_neighbor_hamming(
            base_selected_assignments,
            neighbor_indices,
            neighbor_weights,
            hamming_matrix,
        )
        mapping_values = base_mapping.copy()
        mapping_values[selected_token_ids] = semantic_assignments.astype(np.int64)
        summary = {
            "selected_token_count": int(selected_token_ids.size),
            "source_info": dict(source_info),
            "neighbor_k": int(min(max(int(neighbor_k), 1), max(int(selected_token_ids.size) - 1, 1))),
            "similarity_threshold": float(similarity_threshold),
            "balance_penalty": float(balance_penalty),
            "mean_neighbor_hamming_random": None
            if base_neighbor_hamming is None
            else float(base_neighbor_hamming),
            "mean_neighbor_hamming_embedding_heuristic": None
            if semantic_neighbor_hamming is None
            else float(semantic_neighbor_hamming),
            "num_nonempty_codewords_in_selected_set": int(np.unique(semantic_assignments).size),
            "min_selected_codeword_load": int(np.min(np.bincount(semantic_assignments, minlength=(1 << int(k_bits)))))
            if semantic_assignments.size > 0
            else 0,
            "max_selected_codeword_load": int(np.max(np.bincount(semantic_assignments, minlength=(1 << int(k_bits)))))
            if semantic_assignments.size > 0
            else 0,
            "target_capacity_min": int(np.min(capacities)) if capacities.size > 0 else 0,
            "target_capacity_max": int(np.max(capacities)) if capacities.size > 0 else 0,
        }
        return mapping_values.astype(np.int64), summary
    finally:
        del embedding_matrix
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _write_output(
    *,
    output_path: Path,
    output_format: str,
    mapping_values: np.ndarray,
    payload: dict[str, Any],
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if str(output_format) == "npy":
        np.save(output_path, mapping_values.astype(np.int64))
        return
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a predefined token-to-bit mapping for OptimalTransport.")
    parser.add_argument("--vocab_size", type=int, default=None)
    parser.add_argument("--k_bits", type=int, required=True)
    parser.add_argument("--mapping_mode", choices=["random", "embedding_heuristic"], default="random")
    parser.add_argument("--mapping_seed", type=int, default=0)
    parser.add_argument("--output_path", required=True)
    parser.add_argument("--output_format", choices=["npy", "json"], default="npy")
    parser.add_argument("--model_path", default=DEFAULT_MODEL_PATH)
    parser.add_argument("--embedding_path", default="")
    parser.add_argument("--token_text_path", default="")
    parser.add_argument("--device", default=("cuda" if torch.cuda.is_available() else "cpu"))
    parser.add_argument("--dtype", default="auto", choices=["auto", "float16", "bfloat16", "float32"])
    parser.add_argument("--local_files_only", action="store_true")
    parser.add_argument("--semantic_top_tokens", type=int, default=4096)
    parser.add_argument("--neighbor_k", type=int, default=8)
    parser.add_argument("--similarity_threshold", type=float, default=0.25)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--balance_penalty", type=float, default=0.05)
    args = parser.parse_args()

    if str(args.mapping_mode) == "random":
        if args.vocab_size is None:
            raise ValueError("--vocab_size is required when --mapping_mode=random.")
        mapping_values = _build_random_mapping(
            vocab_size=int(args.vocab_size),
            k_bits=int(args.k_bits),
            mapping_seed=int(args.mapping_seed),
        )
        summary: dict[str, Any] = {}
        resolved_vocab_size = int(args.vocab_size)
    else:
        mapping_values, summary = _build_embedding_heuristic_mapping(
            model_path=str(args.model_path),
            embedding_path=str(args.embedding_path),
            token_text_path=str(args.token_text_path),
            vocab_size=None if args.vocab_size is None else int(args.vocab_size),
            k_bits=int(args.k_bits),
            mapping_seed=int(args.mapping_seed),
            device=str(args.device),
            dtype_name=str(args.dtype),
            local_files_only=bool(args.local_files_only),
            semantic_top_tokens=int(args.semantic_top_tokens),
            neighbor_k=int(args.neighbor_k),
            similarity_threshold=float(args.similarity_threshold),
            batch_size=int(args.batch_size),
            balance_penalty=float(args.balance_penalty),
        )
        resolved_vocab_size = int(mapping_values.size)

    output_path = Path(args.output_path)
    payload = {
        "vocab_size": int(resolved_vocab_size),
        "k_bits": int(args.k_bits),
        "mapping_mode": str(args.mapping_mode),
        "mapping_seed": int(args.mapping_seed),
        "builder_summary": dict(summary),
        "token_bit_values": mapping_values.astype(int).tolist(),
    }
    if str(args.mapping_mode) == "embedding_heuristic":
        payload["builder_config"] = {
            "model_path": str(args.model_path),
            "embedding_path": str(args.embedding_path),
            "token_text_path": str(args.token_text_path),
            "device": str(args.device),
            "dtype": str(args.dtype),
            "local_files_only": bool(args.local_files_only),
            "semantic_top_tokens": int(args.semantic_top_tokens),
            "neighbor_k": int(args.neighbor_k),
            "similarity_threshold": float(args.similarity_threshold),
            "batch_size": int(args.batch_size),
            "balance_penalty": float(args.balance_penalty),
        }
    _write_output(
        output_path=output_path,
        output_format=str(args.output_format),
        mapping_values=mapping_values.astype(np.int64),
        payload=payload,
    )
    print(
        json.dumps(
            {
                "output_path": str(output_path),
                "mapping_mode": str(args.mapping_mode),
                "vocab_size": int(resolved_vocab_size),
                "k_bits": int(args.k_bits),
                "builder_summary": dict(summary),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
