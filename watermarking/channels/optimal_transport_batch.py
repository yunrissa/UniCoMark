from __future__ import annotations

from functools import partial
from pathlib import Path
from typing import Any, Optional, Sequence
import sys
import time


import numpy as np
import torch
from transformers import LogitsProcessorList

from ..runtime import TransformersConfig
from ..runtime import DataForVisualization
from ..runtime import BaseWatermark

from .optimal_transport import (
    OptimalTransportChannelConfig,
    OptimalTransportLogitsProcessor,
    OptimalTransportStepMetadata,
    OptimalTransportTextReplayDetector,
)
from ._optimal_transport_core import (
    PrefixHashUtils,
    _bit_array_to_int,
    _normalize_any_bit_sequence,
    _signed64_constant,
    _splitmix64_scalar,
    _splitmix64_torch,
    _torch_uint64_remainder,
    _torch_uint64_sort_key,
)
from ..codecs.majority import MajorityCodec


def _terminal_token_ids(tokenizer) -> set[int]:
    token_ids: set[int] = set()
    eos_token_id = getattr(tokenizer, "eos_token_id", None)
    if isinstance(eos_token_id, int):
        token_ids.add(int(eos_token_id))
    elif isinstance(eos_token_id, (list, tuple, set)):
        token_ids.update(int(x) for x in eos_token_id)
    pad_token_id = getattr(tokenizer, "pad_token_id", None)
    if pad_token_id is not None:
        token_ids.add(int(pad_token_id))
    return token_ids


class OptimalTransportBatchLogitsProcessor(OptimalTransportLogitsProcessor):
    def __init__(self, config: OptimalTransportChannelConfig, utils: PrefixHashUtils) -> None:
        super().__init__(config, utils)
        self._row_messages: list[np.ndarray] = []
        self._row_messages_torch: torch.Tensor | None = None
        self._bit_value_weights_torch = (
            1
            << torch.arange(
                int(self.k_bits) - 1,
                -1,
                -1,
                dtype=torch.long,
                device=self.device,
            )
        )
        self._mask_seed_torch = torch.as_tensor(
            [
                _signed64_constant(_splitmix64_scalar(int(self.mask_key) + bit_index * 0x9E3779B9))
                for bit_index in range(int(self.k_bits))
            ],
            dtype=torch.long,
            device=self.device,
        )
        self._pending_step_metadata_by_row: list[OptimalTransportStepMetadata | None] = []
        self._pending_mask_bits_by_row: list[np.ndarray | None] = []
        self._pending_raw_target_bits_by_row: list[np.ndarray | None] = []
        self._runtime_debugs_by_row: list[list[dict[str, Any]]] = []
        self._observed_bit_values_by_row: list[list[int]] = []
        self._observed_bits_by_row: list[list[list[int]]] = []
        self._prob_sq_sums_by_row: list[list[float]] = []
        self._generated_token_counts: list[int] = []
        self._generated_token_counts_torch: torch.Tensor | None = None
        self.last_generation_results: list[dict[str, Any]] = []
        self._terminal_ids = _terminal_token_ids(config.generation_tokenizer)
        self._terminal_ids_torch = (
            torch.as_tensor(sorted(self._terminal_ids), dtype=torch.long, device=self.device)
            if self._terminal_ids
            else None
        )

    @property
    def generated_token_counts(self) -> list[int]:
        if self._generated_token_counts_torch is not None and bool(self.runtime_fast_path_enable):
            return [int(x) for x in self._generated_token_counts_torch.detach().cpu().tolist()]
        return [int(x) for x in self._generated_token_counts]

    def enable_step_bit_resolver_mode(self, *args, **kwargs) -> None:
        raise NotImplementedError("OptimalTransportBatchChannel does not support feedback-driven step resolution.")

    def disable_step_bit_resolver_mode(self) -> None:
        raise NotImplementedError("OptimalTransportBatchChannel does not support feedback-driven step resolution.")

    def set_batch_messages(self, messages: Sequence[Sequence[int] | np.ndarray]) -> None:
        normalized_messages: list[np.ndarray] = []
        for message in messages:
            bits = _normalize_any_bit_sequence(message).astype(np.uint8)
            normalized_messages.append(bits)
        if not normalized_messages:
            raise ValueError("messages must be non-empty.")
        self._row_messages = normalized_messages
        message_lengths = {int(message.size) for message in normalized_messages}
        if len(message_lengths) == 1:
            self._row_messages_torch = torch.as_tensor(
                np.stack(normalized_messages, axis=0),
                dtype=torch.uint8,
                device=self.device,
            )
        else:
            self._row_messages_torch = None
        self.target_bits = None
        self.target_value = None
        self.full_message_bits = None
        self.step_bit_resolver_fn = None
        self.feedback_observer_fn = None

    def reset_stream(self) -> None:
        self.state = None
        self._pending_step_metadata = None
        self._pending_mask_bits = None
        self._pending_raw_target_bits = None
        self.observed_bit_values = []
        self.observed_bits = []
        self.runtime_debug = []
        self.prob_sq_sums = []
        self.last_generation_result = None
        self.last_generation_results = []
        self.resolver_call_count = 0
        self._pending_step_metadata_by_row = []
        self._pending_mask_bits_by_row = []
        self._pending_raw_target_bits_by_row = []
        self._runtime_debugs_by_row = []
        self._observed_bit_values_by_row = []
        self._observed_bits_by_row = []
        self._prob_sq_sums_by_row = []
        self._generated_token_counts = []
        self._generated_token_counts_torch = None
        self._reset_sinkhorn_warm_start()

    def _ensure_batch_state(self, batch_size: int) -> None:
        if len(self._row_messages) != int(batch_size):
            raise ValueError(
                f"configured message batch has size {len(self._row_messages)}, but generation received batch_size={int(batch_size)}."
            )
        if self.state is not None:
            return
        context_width = max(int(self.config.ngram_len) - 1, 0)
        self.state = {
            "context": torch.zeros((batch_size, context_width), dtype=torch.long, device=self.device),
            "num_calls": 0,
            "prefix_occurrence_counts": [{} for _ in range(batch_size)],
            "prefix_seen_hashes": [set() for _ in range(batch_size)],
            "prefix_seen_hashes_tensor": torch.empty((batch_size, 0), dtype=torch.long, device=self.device),
            "prefix_seen_hashes_mask": torch.empty((batch_size, 0), dtype=torch.bool, device=self.device),
            "alive_mask": torch.ones((batch_size,), dtype=torch.bool, device=self.device),
        }
        self._pending_step_metadata_by_row = [None for _ in range(batch_size)]
        self._pending_mask_bits_by_row = [None for _ in range(batch_size)]
        self._pending_raw_target_bits_by_row = [None for _ in range(batch_size)]
        self._runtime_debugs_by_row = [[] for _ in range(batch_size)]
        self._observed_bit_values_by_row = [[] for _ in range(batch_size)]
        self._observed_bits_by_row = [[] for _ in range(batch_size)]
        self._prob_sq_sums_by_row = [[] for _ in range(batch_size)]
        self._generated_token_counts = [0 for _ in range(batch_size)]
        self._generated_token_counts_torch = torch.zeros((batch_size,), dtype=torch.long, device=self.device)

    def _row_is_active(self, row_index: int) -> bool:
        if self.state is None:
            return False
        return bool(self.state["alive_mask"][row_index].item())

    def _profile_stage_start(self, name: str) -> float | None:
        del name
        if not bool(getattr(self, "stage_profile_enabled", False)):
            return None
        if bool(getattr(self, "stage_profile_sync", True)) and str(self.device).startswith("cuda") and torch.cuda.is_available():
            torch.cuda.synchronize(device=self.device)
        return time.perf_counter()

    def _profile_stage_end(self, name: str, started: float | None) -> None:
        if started is None:
            return
        if bool(getattr(self, "stage_profile_sync", True)) and str(self.device).startswith("cuda") and torch.cuda.is_available():
            torch.cuda.synchronize(device=self.device)
        elapsed = time.perf_counter() - float(started)
        stage_seconds = getattr(self, "stage_seconds", None)
        stage_calls = getattr(self, "stage_calls", None)
        if isinstance(stage_seconds, dict):
            stage_seconds[str(name)] = float(stage_seconds.get(str(name), 0.0) + elapsed)
        if isinstance(stage_calls, dict):
            stage_calls[str(name)] = int(stage_calls.get(str(name), 0) + 1)

    def _profile_stage_add_count(self, name: str, value: int | float) -> None:
        if not bool(getattr(self, "stage_profile_enabled", False)):
            return
        stage_counts = getattr(self, "stage_counts", None)
        if isinstance(stage_counts, dict):
            stage_counts[str(name)] = float(stage_counts.get(str(name), 0.0) + float(value))

    def _context_for_row(self, row_index: int) -> torch.LongTensor:
        if self.state is None:
            raise RuntimeError("batch state is not initialized.")
        return self.state["context"][row_index : row_index + 1]

    def _consume_prefix_repeat_count_for_row(self, row_index: int) -> int:
        if self.state is None:
            raise RuntimeError("batch state is not initialized.")
        counts = self.state["prefix_occurrence_counts"][row_index]
        return super()._consume_prefix_repeat_count(self._context_for_row(row_index).clone(), counts)

    def _compute_prefix_hash_for_row(self, row_index: int, prefix_repeat_count: int) -> int:
        return super()._compute_prefix_hash_from_context(
            self._context_for_row(row_index).clone(),
            prefix_repeat_count=prefix_repeat_count,
        )

    def _resolve_target_for_row(
        self,
        *,
        row_index: int,
        prefix_hash: int,
    ) -> tuple[np.ndarray, np.ndarray, int, np.ndarray, np.ndarray]:
        message_bits = self._row_messages[row_index]
        if message_bits.size == self.k_bits:
            raw_target_bits = message_bits.astype(np.uint8)
            routed_positions = np.arange(self.k_bits, dtype=np.int64)
        else:
            routed_positions = self._select_routed_message_positions(prefix_hash, int(message_bits.size))
            raw_target_bits = message_bits[routed_positions].astype(np.uint8)
        mask_bits = self._compute_prefix_mask_bits(prefix_hash)
        masked_target_bits = np.bitwise_xor(raw_target_bits, mask_bits).astype(np.uint8)
        masked_target_value = _bit_array_to_int(masked_target_bits)
        return raw_target_bits, masked_target_bits, int(masked_target_value), routed_positions.astype(np.int64), mask_bits

    def _compute_prefix_hashes_batch(self, row_indices: torch.LongTensor) -> torch.LongTensor:
        if self.state is None:
            raise RuntimeError("batch state is not initialized.")
        context = self.state["context"][row_indices]
        if context.ndim != 2:
            context = context.view(context.shape[0], -1)
        hash_seed = torch.ones(context.shape[0], device=self.device, dtype=torch.long)
        return self.utils.accumulate_hash(hash_seed, context.to(self.device))

    def _select_unseen_prefix_rows(
        self,
        active_indices: torch.LongTensor,
        prefix_hashes_t: torch.LongTensor,
    ) -> tuple[torch.LongTensor, torch.LongTensor, list[int]]:
        if self.state is None:
            raise RuntimeError("batch state is not initialized.")
        seen_by_row = self.state.setdefault("prefix_seen_hashes", [set() for _ in range(len(self._row_messages))])
        row_indices = [int(x) for x in active_indices.detach().cpu().tolist()]
        prefix_hashes = [int(x) for x in prefix_hashes_t.detach().cpu().tolist()]
        kept_local_indices: list[int] = []
        kept_hashes: list[int] = []
        for local_index, (row_index, prefix_hash) in enumerate(zip(row_indices, prefix_hashes)):
            seen = seen_by_row[row_index]
            if prefix_hash in seen:
                continue
            seen.add(prefix_hash)
            kept_local_indices.append(int(local_index))
            kept_hashes.append(int(prefix_hash))
        if not kept_local_indices:
            empty = torch.empty((0,), dtype=torch.long, device=active_indices.device)
            return empty, empty, []
        kept_local_t = torch.as_tensor(kept_local_indices, dtype=torch.long, device=active_indices.device)
        return active_indices.index_select(0, kept_local_t), kept_local_t, kept_hashes

    def _select_unseen_prefix_rows_torch(
        self,
        active_indices: torch.LongTensor,
        prefix_hashes_t: torch.LongTensor,
    ) -> tuple[torch.LongTensor, torch.LongTensor]:
        if self.state is None:
            raise RuntimeError("batch state is not initialized.")
        seen_values = self.state.get("prefix_seen_hashes_tensor")
        seen_mask = self.state.get("prefix_seen_hashes_mask")
        batch_size = int(self.state["alive_mask"].shape[0])
        if not isinstance(seen_values, torch.Tensor) or not isinstance(seen_mask, torch.Tensor):
            seen_values = torch.empty((batch_size, 0), dtype=torch.long, device=self.device)
            seen_mask = torch.empty((batch_size, 0), dtype=torch.bool, device=self.device)
        seen_values = seen_values.to(device=self.device, dtype=torch.long)
        seen_mask = seen_mask.to(device=self.device, dtype=torch.bool)
        active_indices_dev = active_indices.to(device=self.device, dtype=torch.long)
        prefix_hashes_dev = prefix_hashes_t.to(device=self.device, dtype=torch.long).reshape(-1)
        if int(seen_values.shape[1]) > 0:
            row_seen_values = seen_values.index_select(0, active_indices_dev)
            row_seen_mask = seen_mask.index_select(0, active_indices_dev)
            already_seen = torch.any((row_seen_values == prefix_hashes_dev[:, None]) & row_seen_mask, dim=1)
        else:
            already_seen = torch.zeros((int(active_indices_dev.numel()),), dtype=torch.bool, device=self.device)
        kept_local_indices = torch.nonzero(~already_seen, as_tuple=False).reshape(-1)

        new_values = torch.zeros((batch_size, 1), dtype=torch.long, device=self.device)
        new_mask = torch.zeros((batch_size, 1), dtype=torch.bool, device=self.device)
        new_values[active_indices_dev, 0] = prefix_hashes_dev
        new_mask[active_indices_dev, 0] = True
        self.state["prefix_seen_hashes_tensor"] = torch.cat((seen_values, new_values), dim=1)
        self.state["prefix_seen_hashes_mask"] = torch.cat((seen_mask, new_mask), dim=1)
        if kept_local_indices.numel() <= 0:
            empty = torch.empty((0,), dtype=torch.long, device=active_indices.device)
            return empty, empty
        kept_local_indices = kept_local_indices.to(device=active_indices.device, dtype=torch.long)
        return active_indices.index_select(0, kept_local_indices), kept_local_indices

    def _resolve_targets_for_rows_torch(
        self,
        row_indices: torch.LongTensor,
        prefix_hashes_t: torch.LongTensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.LongTensor, torch.LongTensor, torch.Tensor]:
        if self._row_messages_torch is None:
            raise RuntimeError("batch GPU target resolution requires equal-length row messages.")
        messages = self._row_messages_torch.index_select(0, row_indices.to(device=self.device, dtype=torch.long))
        message_len = int(messages.shape[1])
        if message_len <= 0:
            raise ValueError("message_len must be positive.")
        batch_size = int(row_indices.numel())
        if message_len == int(self.k_bits):
            routed_positions_t = torch.arange(int(self.k_bits), device=self.device, dtype=torch.long).expand(batch_size, -1)
            raw_target_bits_t = messages
        else:
            base = _splitmix64_torch(prefix_hashes_t.to(device=self.device, dtype=torch.long) ^ int(_signed64_constant(self.routing_key)))
            if message_len < int(self.k_bits):
                slot_offsets = torch.arange(int(self.k_bits), dtype=torch.long, device=self.device) + int(
                    _signed64_constant(0xD1B54A32D192ED03)
                )
                slot_seed = _splitmix64_torch(slot_offsets)
                routed_positions_t = _torch_uint64_remainder(
                    _splitmix64_torch(base[:, None] ^ slot_seed[None, :]),
                    message_len,
                ).to(dtype=torch.long)
            else:
                pos_offsets = torch.arange(message_len, dtype=torch.long, device=self.device) + 0x9E3779B9
                pos_seed = _splitmix64_torch(pos_offsets)
                hashed_positions = _splitmix64_torch(base[:, None] ^ pos_seed[None, :])
                routed_positions_t = torch.argsort(_torch_uint64_sort_key(hashed_positions), dim=1)[:, : int(self.k_bits)]
            raw_target_bits_t = torch.gather(messages, 1, routed_positions_t)
        mask_bits_t = torch.bitwise_and(
            _splitmix64_torch(prefix_hashes_t.to(device=self.device, dtype=torch.long)[:, None] ^ self._mask_seed_torch[None, :]),
            1,
        ).to(dtype=torch.uint8)
        masked_target_bits_t = torch.bitwise_xor(raw_target_bits_t.to(dtype=torch.uint8), mask_bits_t)
        target_values_t = torch.sum(masked_target_bits_t.to(dtype=torch.long) * self._bit_value_weights_torch[None, :], dim=1)
        return raw_target_bits_t, masked_target_bits_t, target_values_t, routed_positions_t, mask_bits_t

    def _sampled_raw_mapping_from_token_id(self, sampled_token_id: int) -> tuple[int | None, np.ndarray | None]:
        token_id = int(sampled_token_id)
        if token_id < 0 or token_id >= int(self.config.vocab_size):
            return None, None
        return int(self.token_mapping.token_bit_values[token_id]), np.asarray(
            self.token_mapping.token_bits[token_id],
            dtype=np.uint8,
        )

    def _candidate_size_for_metadata(self, metadata: OptimalTransportStepMetadata) -> int:
        if metadata.candidate_token_ids:
            return int(len(metadata.candidate_token_ids))
        candidate_token_ids_tensor = getattr(metadata, "candidate_token_ids_tensor", None)
        if isinstance(candidate_token_ids_tensor, torch.Tensor):
            return int(candidate_token_ids_tensor.numel())
        candidate_bit_values_tensor = getattr(metadata, "candidate_bit_values_tensor", None)
        if isinstance(candidate_bit_values_tensor, torch.Tensor):
            return int(candidate_bit_values_tensor.numel())
        return 0

    def _candidate_debug_lists_for_metadata(
        self,
        metadata: OptimalTransportStepMetadata,
    ) -> tuple[list[int], list[int], list[list[int]]]:
        if metadata.candidate_token_ids:
            return (
                [int(x) for x in metadata.candidate_token_ids],
                [int(x) for x in metadata.candidate_bit_values],
                [[int(v) for v in bits] for bits in metadata.candidate_bits],
            )
        if not self.runtime_debug_full_candidates:
            return [], [], []
        candidate_token_ids_tensor = getattr(metadata, "candidate_token_ids_tensor", None)
        candidate_bit_values_tensor = getattr(metadata, "candidate_bit_values_tensor", None)
        candidate_bits_tensor = getattr(metadata, "candidate_bits_tensor", None)
        if not (
            isinstance(candidate_token_ids_tensor, torch.Tensor)
            and isinstance(candidate_bit_values_tensor, torch.Tensor)
            and isinstance(candidate_bits_tensor, torch.Tensor)
        ):
            return [], [], []
        candidate_token_ids = candidate_token_ids_tensor.detach().cpu().tolist()
        candidate_bit_values = candidate_bit_values_tensor.detach().cpu().tolist()
        candidate_bits = candidate_bits_tensor.to(dtype=torch.int64).detach().cpu().tolist()
        return (
            [int(x) for x in candidate_token_ids],
            [int(x) for x in candidate_bit_values],
            [[int(v) for v in bits] for bits in candidate_bits],
        )

    def _lightweight_entropy_info(self) -> dict[str, Any]:
        return {
            "entropy_before": 0.0,
            "entropy_after": 0.0,
            "entropy_max": 0.0,
            "entropy_adjusted": False,
            "entropy_adapt_mode": "disabled",
            "entropy_adapt_param": None,
        }

    def _maybe_entropy_adapt_torch_hot_path(self, probs: torch.Tensor) -> tuple[torch.Tensor, dict[str, Any]]:
        if self.entropy_adapt_enable or self.runtime_debug_metrics_enable:
            return self._maybe_entropy_adapt_torch(probs)
        probs = probs.float()
        probs = probs / probs.sum().clamp_min(1e-12)
        return probs, self._lightweight_entropy_info()

    def _maybe_entropy_adapt_numpy_hot_path(self, probs: torch.Tensor) -> tuple[np.ndarray, dict[str, Any]]:
        if self.entropy_adapt_enable or self.runtime_debug_metrics_enable:
            return self._maybe_entropy_adapt(probs)
        probs_t = probs.float()
        probs_t = probs_t / probs_t.sum().clamp_min(1e-12)
        return probs_t.detach().cpu().numpy().astype(np.float64), self._lightweight_entropy_info()

    def _append_prob_square_for_row(self, row_index: int, row_scores: torch.Tensor) -> None:
        if not self.runtime_debug_metrics_enable:
            self._prob_sq_sums_by_row[row_index].append(None)
            return
        prob_sq_sum = float(torch.sum(torch.softmax(row_scores.float(), dim=-1).pow(2)).item())
        self._prob_sq_sums_by_row[row_index].append(prob_sq_sum)

    def _finalize_row(self, row_index: int, sampled_token_id: int) -> None:
        metadata = self._pending_step_metadata_by_row[row_index]
        if metadata is None:
            return
        sampled_raw_bits = None
        sampled_bits = None
        sampled_bit_value = None
        sampled_raw_bit_value = None
        sampled_hamming = None
        pending_mask_bits = self._pending_mask_bits_by_row[row_index]
        pending_raw_target_bits = self._pending_raw_target_bits_by_row[row_index]
        mask_bits = np.asarray([] if pending_mask_bits is None else pending_mask_bits, dtype=np.uint8).reshape(-1)
        raw_target_bits = np.asarray(
            [] if pending_raw_target_bits is None else pending_raw_target_bits,
            dtype=np.uint8,
        ).reshape(-1)
        candidate_token_ids, candidate_bit_values, candidate_bits = self._candidate_debug_lists_for_metadata(metadata)
        if metadata.candidate_token_ids:
            try:
                candidate_position = metadata.candidate_token_ids.index(int(sampled_token_id))
            except ValueError:
                candidate_position = -1
            if candidate_position >= 0:
                sampled_raw_bit_value = int(metadata.candidate_bit_values[candidate_position])
                sampled_raw_bits = np.asarray(metadata.candidate_bits[candidate_position], dtype=np.uint8)
        else:
            sampled_raw_bit_value, sampled_raw_bits = self._sampled_raw_mapping_from_token_id(int(sampled_token_id))
        if sampled_raw_bits is not None:
            sampled_raw_bit_value = None if sampled_raw_bit_value is None else int(sampled_raw_bit_value)
            if mask_bits.size == sampled_raw_bits.size:
                sampled_recovered_bits = np.bitwise_xor(sampled_raw_bits, mask_bits).astype(np.uint8)
            else:
                sampled_recovered_bits = sampled_raw_bits.astype(np.uint8)
            sampled_bits = [int(x) for x in sampled_recovered_bits.tolist()]
            sampled_bit_value = int(_bit_array_to_int(sampled_recovered_bits))
            if raw_target_bits.size == sampled_recovered_bits.size:
                sampled_hamming = int(np.sum(np.bitwise_xor(sampled_recovered_bits, raw_target_bits), dtype=np.int64))
            self._observed_bit_values_by_row[row_index].append(int(sampled_bit_value))
            self._observed_bits_by_row[row_index].append(list(sampled_bits))
        prob_sq_sums = self._prob_sq_sums_by_row[row_index]
        prob_square = (
            prob_sq_sums[metadata.effective_step_index]
            if 0 <= metadata.effective_step_index < len(prob_sq_sums)
            else None
        )
        record = {
            "token_index": int(metadata.token_index),
            "effective_step_index": int(metadata.effective_step_index),
            "prefix_hash": int(metadata.prefix_hash),
            "prefix_repeat_count": int(metadata.prefix_repeat_count),
            "target_bits": [int(x) for x in raw_target_bits.astype(int).tolist()],
            "target_value": None if raw_target_bits.size <= 0 else int(_bit_array_to_int(raw_target_bits)),
            "masked_target_bits": [int(x) for x in metadata.target_bits],
            "masked_target_value": int(metadata.target_value),
            "mask_bits": [int(x) for x in mask_bits.astype(int).tolist()],
            "routed_message_positions": [int(x) for x in metadata.routed_message_positions],
            "sampled_token_id": int(sampled_token_id),
            "sampled_bit_value": None if sampled_bit_value is None else int(sampled_bit_value),
            "sampled_bits": None if sampled_bits is None else [int(x) for x in sampled_bits],
            "sampled_raw_bit_value": None if sampled_raw_bit_value is None else int(sampled_raw_bit_value),
            "sampled_raw_bits": None if sampled_raw_bits is None else sampled_raw_bits.astype(int).tolist(),
            "sampled_hamming_distance": None if sampled_hamming is None else int(sampled_hamming),
            "used_ot": bool(metadata.used_ot),
            "ot_solver": str(metadata.ot_solver),
            "entropy_before": float(metadata.entropy_before),
            "entropy_after": float(metadata.entropy_after),
            "entropy_max": float(metadata.entropy_max),
            "entropy_adjusted": bool(metadata.entropy_adjusted),
            "entropy_adapt_mode": str(metadata.entropy_adapt_mode),
            "entropy_adapt_param": None if metadata.entropy_adapt_param is None else float(metadata.entropy_adapt_param),
            "ot_original_mix_ratio": float(metadata.ot_original_mix_ratio),
            "target_mass_at_message": float(metadata.target_mass_at_message),
            "candidate_size": self._candidate_size_for_metadata(metadata),
            "candidate_token_ids": candidate_token_ids,
            "candidate_bit_values": candidate_bit_values,
            "candidate_bits": candidate_bits,
            "prob_square": None if prob_square is None else float(prob_square),
        }
        self._runtime_debugs_by_row[row_index].append(record)
        self._pending_step_metadata_by_row[row_index] = None
        self._pending_mask_bits_by_row[row_index] = None
        self._pending_raw_target_bits_by_row[row_index] = None

    def _advance_previous_step(self, input_ids: torch.LongTensor) -> None:
        if self.state is None:
            return
        previous_alive = self.state["alive_mask"].clone()
        if input_ids.ndim != 2 or input_ids.shape[1] <= 0:
            return
        sampled_tokens = input_ids[:, -1]
        if bool(self.runtime_fast_path_enable):
            if self._generated_token_counts_torch is None or int(self._generated_token_counts_torch.numel()) != int(input_ids.shape[0]):
                self._generated_token_counts_torch = torch.zeros(
                    (int(input_ids.shape[0]),),
                    dtype=torch.long,
                    device=input_ids.device,
                )
            self._generated_token_counts_torch = self._generated_token_counts_torch.to(device=input_ids.device)
            self._generated_token_counts_torch += previous_alive.to(dtype=torch.long)
            if self._terminal_ids_torch is not None and int(self._terminal_ids_torch.numel()) > 0:
                terminal_ids = self._terminal_ids_torch.to(device=input_ids.device)
                terminal_mask = torch.isin(sampled_tokens.to(dtype=torch.long), terminal_ids)
                newly_finished = previous_alive & terminal_mask
            else:
                newly_finished = torch.zeros_like(previous_alive)
            self.state["alive_mask"] = previous_alive & (~newly_finished)
            if int(self.state["num_calls"]) > 0 and self.state["context"].shape[1] > 0:
                alive_indices = torch.nonzero(self.state["alive_mask"], as_tuple=False).reshape(-1)
                if alive_indices.numel() > 0:
                    updated_context = torch.cat(
                        (self.state["context"][alive_indices], sampled_tokens[alive_indices, None]),
                        dim=1,
                    )
                    self.state["context"][alive_indices] = updated_context[:, 1:]
            return
        for row_index in range(input_ids.shape[0]):
            if not bool(previous_alive[row_index].item()):
                continue
            self._generated_token_counts[row_index] += 1
            self._finalize_row(row_index, int(sampled_tokens[row_index].item()))
        newly_finished = torch.zeros_like(previous_alive)
        if self._terminal_ids:
            terminal_mask = torch.tensor(
                [int(token.item()) in self._terminal_ids for token in sampled_tokens],
                dtype=torch.bool,
                device=input_ids.device,
            )
            newly_finished = previous_alive & terminal_mask
        self.state["alive_mask"] = previous_alive & (~newly_finished)
        if int(self.state["num_calls"]) > 0 and self.state["context"].shape[1] > 0:
            alive_indices = torch.nonzero(self.state["alive_mask"], as_tuple=False).reshape(-1)
            if alive_indices.numel() > 0:
                updated_context = torch.cat(
                    (self.state["context"][alive_indices], sampled_tokens[alive_indices, None]),
                    dim=1,
                )
                self.state["context"][alive_indices] = updated_context[:, 1:]

    def finalize_after_generation(self, encoded_ids: torch.LongTensor) -> None:
        if self.state is None:
            self.last_generation_results = []
            self.last_generation_result = None
            return
        final_alive = self.state["alive_mask"].clone()
        if bool(self.runtime_fast_path_enable):
            if self._generated_token_counts_torch is None or int(self._generated_token_counts_torch.numel()) != int(final_alive.numel()):
                self._generated_token_counts_torch = torch.zeros_like(final_alive, dtype=torch.long)
            self._generated_token_counts_torch = self._generated_token_counts_torch.to(device=final_alive.device)
            self._generated_token_counts_torch += final_alive.to(dtype=torch.long)
            self.last_generation_results = []
            for message_bits in self._row_messages:
                if int(message_bits.size) == int(self.k_bits):
                    target_bits = message_bits.astype(int).tolist()
                    target_value = int(_bit_array_to_int(message_bits))
                    full_message_bits = None
                    message_total_bits = None
                else:
                    target_bits = None
                    target_value = None
                    full_message_bits = message_bits.astype(int).tolist()
                    message_total_bits = int(message_bits.size)
                self.last_generation_results.append(
                    {
                        "target_bits": target_bits,
                        "target_value": target_value,
                        "full_message_bits": full_message_bits,
                        "message_total_bits": message_total_bits,
                        "step_resolver_mode": False,
                        "token_bit_mapping": "predefined_fixed",
                        "observed_bit_values": [],
                        "observed_bits": [],
                        "runtime_debug": [],
                        "token_offset": int(self.token_offset),
                        "sampling_mode": "optimal_transport_mask_xor_fast_path",
                        "ot_original_mix_ratio": float(self.ot_original_mix_ratio),
                    }
                )
            self.last_generation_result = None if not self.last_generation_results else self.last_generation_results[0]
            return
        if encoded_ids.ndim == 2 and encoded_ids.shape[1] > 0:
            sampled_tokens = encoded_ids[:, -1]
            for row_index in range(encoded_ids.shape[0]):
                if not bool(final_alive[row_index].item()):
                    continue
                self._generated_token_counts[row_index] += 1
                self._finalize_row(row_index, int(sampled_tokens[row_index].item()))
        self.last_generation_results = []
        for row_index, message_bits in enumerate(self._row_messages):
            if int(message_bits.size) == int(self.k_bits):
                target_bits = message_bits.astype(int).tolist()
                target_value = int(_bit_array_to_int(message_bits))
                full_message_bits = None
                message_total_bits = None
            else:
                target_bits = None
                target_value = None
                full_message_bits = message_bits.astype(int).tolist()
                message_total_bits = int(message_bits.size)
            result = {
                "target_bits": target_bits,
                "target_value": target_value,
                "full_message_bits": full_message_bits,
                "message_total_bits": message_total_bits,
                "step_resolver_mode": False,
                "token_bit_mapping": "predefined_fixed",
                "observed_bit_values": [int(x) for x in self._observed_bit_values_by_row[row_index]],
                "observed_bits": [[int(v) for v in bits] for bits in self._observed_bits_by_row[row_index]],
                "runtime_debug": list(self._runtime_debugs_by_row[row_index]),
                "token_offset": int(self.token_offset),
                "sampling_mode": "optimal_transport_mask_xor",
                "ot_original_mix_ratio": float(self.ot_original_mix_ratio),
            }
            self.last_generation_results.append(result)
        self.last_generation_result = None if not self.last_generation_results else self.last_generation_results[0]

    def _call_torch_sinkhorn_backend_skip_repeats(
        self,
        *,
        scores: torch.FloatTensor,
        active_indices: torch.LongTensor,
        token_index: int,
        batch_size: int,
        vocab_size: int,
    ) -> torch.FloatTensor:
        self._profile_stage_add_count("active_rows_before_repeat", int(active_indices.numel()))
        prefix_repeat_counts: list[int]
        if str(self.repeated_prefix_policy) == "skip":
            started = self._profile_stage_start("prefix_hash")
            prefix_hashes_all_t = self._compute_prefix_hashes_batch(active_indices)
            self._profile_stage_end("prefix_hash", started)
            started = self._profile_stage_start("repeat_filter")
            if bool(self.runtime_fast_path_enable):
                active_indices, kept_local_indices = self._select_unseen_prefix_rows_torch(active_indices, prefix_hashes_all_t)
                prefix_hashes: list[int] = []
            else:
                active_indices, kept_local_indices, prefix_hashes = self._select_unseen_prefix_rows(active_indices, prefix_hashes_all_t)
            self._profile_stage_end("repeat_filter", started)
            prefix_repeat_counts = [0 for _ in range(int(active_indices.numel()))]
        else:
            started = self._profile_stage_start("prefix_hash")
            row_indices = [int(x) for x in active_indices.detach().cpu().tolist()]
            prefix_hashes = []
            prefix_repeat_counts = []
            for row_index in row_indices:
                prefix_repeat_count = self._consume_prefix_repeat_count_for_row(row_index)
                prefix_repeat_counts.append(int(prefix_repeat_count))
                prefix_hashes.append(int(self._compute_prefix_hash_for_row(row_index, prefix_repeat_count)))
            prefix_hashes_t = torch.as_tensor(prefix_hashes, dtype=torch.long, device=self.device)
            kept_local_indices = torch.arange(int(active_indices.numel()), dtype=torch.long, device=active_indices.device)
            self._profile_stage_end("prefix_hash", started)
        self._profile_stage_add_count("active_rows_after_repeat", int(active_indices.numel()))
        if active_indices.numel() <= 0:
            return scores
        if str(self.repeated_prefix_policy) == "skip":
            started = self._profile_stage_start("prefix_hash_select")
            prefix_hashes_t = prefix_hashes_all_t.index_select(0, kept_local_indices)
            self._profile_stage_end("prefix_hash_select", started)
        top_k = min(max(int(self.candidate_top_k), 2), int(vocab_size))
        started = self._profile_stage_start("topk")
        top_k_result = torch.topk(scores[active_indices], k=top_k, dim=1)
        self._profile_stage_end("topk", started)
        active_top_k_indices = top_k_result.indices
        started = self._profile_stage_start("candidate_lookup")
        active_candidate_bit_values_t, active_candidate_bits_t = self._compute_candidate_bit_values_torch(
            prefix_hash=0,
            candidate_token_ids=active_top_k_indices,
        )
        self._profile_stage_end("candidate_lookup", started)
        started = self._profile_stage_start("target_resolve")
        raw_target_bits_t, masked_target_bits_t, target_values_t, routed_positions_t, mask_bits_t = self._resolve_targets_for_rows_torch(
            active_indices,
            prefix_hashes_t,
        )
        self._profile_stage_end("target_resolve", started)
        started = self._profile_stage_start("prob_softmax")
        if self.entropy_adapt_enable or self.runtime_debug_metrics_enable:
            active_probs_t: list[torch.Tensor] = []
            entropy_infos: list[dict[str, Any]] = []
            for local_index, row_index_tensor in enumerate(active_indices):
                row_index = int(row_index_tensor.item())
                self._append_prob_square_for_row(row_index, scores[row_index])
                top_k_probs = torch.softmax(top_k_result.values[local_index].float(), dim=-1)
                probs_t, entropy_info = self._maybe_entropy_adapt_torch_hot_path(top_k_probs)
                active_probs_t.append(probs_t)
                entropy_infos.append(dict(entropy_info))
            probs_batch_t = torch.stack(active_probs_t, dim=0)
        else:
            probs_batch_t = torch.softmax(top_k_result.values.float(), dim=-1)
            probs_batch_t = probs_batch_t / probs_batch_t.sum(dim=1, keepdim=True).clamp_min(1e-12)
            entropy_infos = [self._lightweight_entropy_info() for _ in range(int(active_indices.numel()))]
            if not bool(self.runtime_fast_path_enable):
                for row_index in active_indices.detach().cpu().tolist():
                    self._prob_sq_sums_by_row[int(row_index)].append(None)
        self._profile_stage_end("prob_softmax", started)

        started = self._profile_stage_start("cost_lookup")
        cost_batch_t = self._hamming_cost_lookup_torch[active_candidate_bit_values_t]
        self._profile_stage_end("cost_lookup", started)
        started = self._profile_stage_start("warm_start_prepare")
        initial_log_v_batch_t = self._prepare_sinkhorn_initial_log_v(
            batch_size=int(active_indices.numel()),
            active_indices=active_indices,
        )
        self._profile_stage_end("warm_start_prepare", started)
        started = self._profile_stage_start("transport")
        used_ot_batch_t, sampling_probs_batch_t, log_v_batch_t = self._compute_transport_plan_batch_torch(
            probs_batch_t,
            cost_batch_t,
            self._target_mass_torch,
            target_values_t,
            initial_log_v=initial_log_v_batch_t,
        )
        self._profile_stage_end("transport", started)
        started = self._profile_stage_start("warm_start_store")
        self._store_sinkhorn_warm_start_log_v(
            log_v_batch_t,
            used_ot=used_ot_batch_t,
            active_indices=active_indices,
            full_batch_size=int(batch_size),
        )
        self._profile_stage_end("warm_start_store", started)
        started = self._profile_stage_start("mix_and_log")
        sampling_probs_batch_t = self._mix_ot_sampling_probs_torch(sampling_probs_batch_t, probs_batch_t)
        if (not self.fallback_to_original) and bool(torch.any(~used_ot_batch_t).item()):
            raise RuntimeError("OptimalTransport OT failed to converge and fallback is disabled.")
        candidate_log_probs_batch_t = torch.log(sampling_probs_batch_t.clamp_min(1e-20)).to(dtype=scores.dtype)
        self._profile_stage_end("mix_and_log", started)

        if bool(self.runtime_fast_path_enable):
            started = self._profile_stage_start("score_rewrite")
            updated_scores = scores.clone()
            updated_scores[active_indices] = -1e12
            updated_scores[active_indices[:, None], active_top_k_indices] = candidate_log_probs_batch_t
            self._profile_stage_end("score_rewrite", started)
            return updated_scores

        started = self._profile_stage_start("metadata_cpu_transfer")
        raw_target_bits_np = raw_target_bits_t.detach().cpu().numpy().astype(np.uint8)
        masked_target_bits_np = masked_target_bits_t.detach().cpu().numpy().astype(np.uint8)
        routed_positions_np = routed_positions_t.detach().cpu().numpy().astype(np.int64)
        mask_bits_np = mask_bits_t.detach().cpu().numpy().astype(np.uint8)
        target_values = [int(x) for x in target_values_t.detach().cpu().tolist()]
        used_ot_values = [bool(x) for x in used_ot_batch_t.detach().cpu().tolist()]
        row_indices = [int(x) for x in active_indices.detach().cpu().tolist()]
        self._profile_stage_end("metadata_cpu_transfer", started)

        started = self._profile_stage_start("score_rewrite")
        updated_scores = scores.clone()
        for local_index, row_index in enumerate(row_indices):
            top_k_indices = active_top_k_indices[local_index]
            entropy_info = entropy_infos[local_index]
            masked_target_value = int(target_values[local_index])
            self._pending_step_metadata_by_row[row_index] = OptimalTransportStepMetadata(
                token_index=int(token_index),
                effective_step_index=int(token_index - self.token_offset),
                prefix_hash=int(prefix_hashes[local_index]),
                prefix_repeat_count=int(prefix_repeat_counts[local_index]),
                target_bits=masked_target_bits_np[local_index].astype(int).tolist(),
                target_value=int(masked_target_value),
                routed_message_positions=routed_positions_np[local_index].astype(int).tolist(),
                candidate_token_ids=[],
                candidate_bit_values=[],
                candidate_bits=[],
                target_mass_at_message=float(self.target_mass[int(masked_target_value)]),
                used_ot=used_ot_values[local_index],
                ot_solver=str(self.ot_solver),
                entropy_before=float(entropy_info["entropy_before"]),
                entropy_after=float(entropy_info["entropy_after"]),
                entropy_max=float(entropy_info["entropy_max"]),
                entropy_adjusted=bool(entropy_info["entropy_adjusted"]),
                entropy_adapt_mode=str(entropy_info["entropy_adapt_mode"]),
                entropy_adapt_param=entropy_info["entropy_adapt_param"],
                ot_original_mix_ratio=float(self.ot_original_mix_ratio),
                raw_target_bits=raw_target_bits_np[local_index].astype(int).tolist(),
                mask_bits=mask_bits_np[local_index].astype(int).tolist(),
                candidate_token_ids_tensor=top_k_indices.detach(),
                candidate_bit_values_tensor=active_candidate_bit_values_t[local_index].detach(),
                candidate_bits_tensor=active_candidate_bits_t[local_index].detach(),
            )
            self._pending_mask_bits_by_row[row_index] = mask_bits_np[local_index].copy()
            self._pending_raw_target_bits_by_row[row_index] = raw_target_bits_np[local_index].copy()
            updated_scores[row_index].fill_(-1e12)
            updated_scores[row_index].scatter_(0, top_k_indices, candidate_log_probs_batch_t[local_index])
        self._profile_stage_end("score_rewrite", started)
        return updated_scores

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        batch_size, vocab_size = scores.shape
        started = self._profile_stage_start("ensure_batch_state")
        self._ensure_batch_state(batch_size)
        self._profile_stage_end("ensure_batch_state", started)
        if self.state is None:
            return scores
        if int(self.state["num_calls"]) > 0:
            started = self._profile_stage_start("advance_previous_step")
            self._advance_previous_step(input_ids)
            self._profile_stage_end("advance_previous_step", started)
        token_index = int(self.state["num_calls"])
        self.state["num_calls"] = token_index + 1
        if token_index < int(self.token_offset):
            return scores
        started = self._profile_stage_start("active_indices")
        active_indices = torch.nonzero(self.state["alive_mask"], as_tuple=False).reshape(-1)
        self._profile_stage_end("active_indices", started)
        if active_indices.numel() <= 0:
            return scores
        if self._use_torch_sinkhorn_backend() and self._row_messages_torch is not None:
            return self._call_torch_sinkhorn_backend_skip_repeats(
                scores=scores,
                active_indices=active_indices,
                token_index=token_index,
                batch_size=int(batch_size),
                vocab_size=int(vocab_size),
            )

        updated_scores = scores.clone()
        top_k = min(max(int(self.candidate_top_k), 2), int(vocab_size))
        top_k_result = torch.topk(scores[active_indices], k=top_k, dim=1)

        if not self._use_torch_sinkhorn_backend():
            for local_index, row_index_tensor in enumerate(active_indices):
                row_index = int(row_index_tensor.item())
                row_scores = scores[row_index]
                self._append_prob_square_for_row(row_index, row_scores)
                prefix_repeat_count = self._consume_prefix_repeat_count_for_row(row_index)
                if self._should_skip_repeated_prefix(prefix_repeat_count):
                    continue
                prefix_hash = self._compute_prefix_hash_for_row(row_index, prefix_repeat_count)
                raw_target_bits, masked_target_bits, masked_target_value, routed_positions, mask_bits = self._resolve_target_for_row(
                    row_index=row_index,
                    prefix_hash=prefix_hash,
                )
                top_k_indices = top_k_result.indices[local_index]
                top_k_probs = torch.softmax(top_k_result.values[local_index].float(), dim=-1)
                probs, entropy_info = self._maybe_entropy_adapt_numpy_hot_path(top_k_probs)
                candidate_bit_values, candidate_bits = self._compute_candidate_bit_values(prefix_hash, top_k_indices)
                cost = self._compute_hamming_cost_from_values(candidate_bit_values)
                target_mass = self._compute_target_mass()
                used_ot, sampling_probs = self._compute_transport_plan(
                    probs,
                    cost,
                    target_mass,
                    int(masked_target_value),
                )
                sampling_probs = self._mix_ot_sampling_probs(sampling_probs, probs)
                if (not used_ot) and (not self.fallback_to_original):
                    raise RuntimeError("OptimalTransport OT failed to converge and fallback is disabled.")
                self._pending_step_metadata_by_row[row_index] = OptimalTransportStepMetadata(
                    token_index=int(token_index),
                    effective_step_index=int(token_index - self.token_offset),
                    prefix_hash=int(prefix_hash),
                    prefix_repeat_count=int(prefix_repeat_count),
                    target_bits=masked_target_bits.astype(int).tolist(),
                    target_value=int(masked_target_value),
                    routed_message_positions=routed_positions.astype(int).tolist(),
                    candidate_token_ids=top_k_indices.detach().cpu().tolist(),
                    candidate_bit_values=candidate_bit_values.astype(int).tolist(),
                    candidate_bits=candidate_bits.astype(int).tolist(),
                    target_mass_at_message=float(target_mass[int(masked_target_value)]),
                    used_ot=bool(used_ot),
                    ot_solver=str(self.ot_solver),
                    entropy_before=float(entropy_info["entropy_before"]),
                    entropy_after=float(entropy_info["entropy_after"]),
                    entropy_max=float(entropy_info["entropy_max"]),
                    entropy_adjusted=bool(entropy_info["entropy_adjusted"]),
                    entropy_adapt_mode=str(entropy_info["entropy_adapt_mode"]),
                    entropy_adapt_param=entropy_info["entropy_adapt_param"],
                    ot_original_mix_ratio=float(self.ot_original_mix_ratio),
                    raw_target_bits=raw_target_bits.astype(int).tolist(),
                    mask_bits=mask_bits.astype(int).tolist(),
                )
                self._pending_mask_bits_by_row[row_index] = mask_bits.copy()
                self._pending_raw_target_bits_by_row[row_index] = raw_target_bits.copy()
                candidate_log_probs = np.log(np.clip(sampling_probs, 1e-20, None))
                updated_scores[row_index].fill_(-1e12)
                updated_scores[row_index].scatter_(
                    0,
                    top_k_indices,
                    torch.as_tensor(candidate_log_probs, dtype=scores.dtype, device=self.device),
                )
            return updated_scores

        active_top_k_indices = top_k_result.indices
        active_candidate_bit_values_t, active_candidate_bits_t = self._compute_candidate_bit_values_torch(
            prefix_hash=0,
            candidate_token_ids=active_top_k_indices,
        )
        active_probs_t: list[torch.Tensor] = []
        active_target_values: list[int] = []
        active_row_payloads: list[dict[str, Any]] = []
        kept_local_indices: list[int] = []

        for local_index, row_index_tensor in enumerate(active_indices):
            row_index = int(row_index_tensor.item())
            row_scores = scores[row_index]
            self._append_prob_square_for_row(row_index, row_scores)
            prefix_repeat_count = self._consume_prefix_repeat_count_for_row(row_index)
            if self._should_skip_repeated_prefix(prefix_repeat_count):
                continue
            kept_local_indices.append(int(local_index))
            prefix_hash = self._compute_prefix_hash_for_row(row_index, prefix_repeat_count)
            raw_target_bits, masked_target_bits, masked_target_value, routed_positions, mask_bits = self._resolve_target_for_row(
                row_index=row_index,
                prefix_hash=prefix_hash,
            )
            top_k_probs = torch.softmax(top_k_result.values[local_index].float(), dim=-1)
            probs_t, entropy_info = self._maybe_entropy_adapt_torch_hot_path(top_k_probs)
            active_probs_t.append(probs_t)
            active_target_values.append(int(masked_target_value))
            active_row_payloads.append(
                {
                    "row_index": int(row_index),
                    "prefix_hash": int(prefix_hash),
                    "prefix_repeat_count": int(prefix_repeat_count),
                    "raw_target_bits": raw_target_bits.astype(np.uint8).copy(),
                    "masked_target_bits": masked_target_bits.astype(np.uint8).copy(),
                    "masked_target_value": int(masked_target_value),
                    "routed_positions": routed_positions.astype(np.int64).copy(),
                    "mask_bits": mask_bits.astype(np.uint8).copy(),
                    "entropy_info": dict(entropy_info),
                }
            )

        if not active_row_payloads:
            return updated_scores
        kept_local_t = torch.as_tensor(kept_local_indices, dtype=torch.long, device=scores.device)
        active_top_k_indices = active_top_k_indices.index_select(0, kept_local_t)
        active_candidate_bit_values_t = active_candidate_bit_values_t.index_select(0, kept_local_t)
        active_candidate_bits_t = active_candidate_bits_t.index_select(0, kept_local_t)
        probs_batch_t = torch.stack(active_probs_t, dim=0)
        target_values_t = torch.as_tensor(
            active_target_values,
            dtype=torch.long,
            device=scores.device,
        )
        cost_batch_t = self._hamming_cost_lookup_torch[active_candidate_bit_values_t]
        initial_log_v_batch_t = self._prepare_sinkhorn_initial_log_v(
            batch_size=int(active_indices.numel()),
            active_indices=active_indices,
        )
        used_ot_batch_t, sampling_probs_batch_t, log_v_batch_t = self._compute_transport_plan_batch_torch(
            probs_batch_t,
            cost_batch_t,
            self._target_mass_torch,
            target_values_t,
            initial_log_v=initial_log_v_batch_t,
        )
        self._store_sinkhorn_warm_start_log_v(
            log_v_batch_t,
            used_ot=used_ot_batch_t,
            active_indices=active_indices,
            full_batch_size=int(batch_size),
        )
        sampling_probs_batch_t = self._mix_ot_sampling_probs_torch(sampling_probs_batch_t, probs_batch_t)
        if (not self.fallback_to_original) and bool(torch.any(~used_ot_batch_t).item()):
            raise RuntimeError("OptimalTransport OT failed to converge and fallback is disabled.")
        candidate_log_probs_batch_t = torch.log(sampling_probs_batch_t.clamp_min(1e-20)).to(dtype=scores.dtype)
        used_ot_values = [bool(x) for x in used_ot_batch_t.detach().cpu().tolist()]

        for local_index, row_payload in enumerate(active_row_payloads):
            row_index = int(row_payload["row_index"])
            top_k_indices = active_top_k_indices[local_index]
            entropy_info = dict(row_payload["entropy_info"])
            self._pending_step_metadata_by_row[row_index] = OptimalTransportStepMetadata(
                token_index=int(token_index),
                effective_step_index=int(token_index - self.token_offset),
                prefix_hash=int(row_payload["prefix_hash"]),
                prefix_repeat_count=int(row_payload["prefix_repeat_count"]),
                target_bits=row_payload["masked_target_bits"].astype(int).tolist(),
                target_value=int(row_payload["masked_target_value"]),
                routed_message_positions=row_payload["routed_positions"].astype(int).tolist(),
                candidate_token_ids=[],
                candidate_bit_values=[],
                candidate_bits=[],
                target_mass_at_message=float(self.target_mass[int(row_payload["masked_target_value"])]),
                used_ot=used_ot_values[local_index],
                ot_solver=str(self.ot_solver),
                entropy_before=float(entropy_info["entropy_before"]),
                entropy_after=float(entropy_info["entropy_after"]),
                entropy_max=float(entropy_info["entropy_max"]),
                entropy_adjusted=bool(entropy_info["entropy_adjusted"]),
                entropy_adapt_mode=str(entropy_info["entropy_adapt_mode"]),
                entropy_adapt_param=entropy_info["entropy_adapt_param"],
                ot_original_mix_ratio=float(self.ot_original_mix_ratio),
                raw_target_bits=row_payload["raw_target_bits"].astype(int).tolist(),
                mask_bits=row_payload["mask_bits"].astype(int).tolist(),
                candidate_token_ids_tensor=top_k_indices.detach(),
                candidate_bit_values_tensor=active_candidate_bit_values_t[local_index].detach(),
                candidate_bits_tensor=active_candidate_bits_t[local_index].detach(),
            )
            self._pending_mask_bits_by_row[row_index] = row_payload["mask_bits"].copy()
            self._pending_raw_target_bits_by_row[row_index] = row_payload["raw_target_bits"].copy()
            updated_scores[row_index].fill_(-1e12)
            updated_scores[row_index].scatter_(
                0,
                top_k_indices,
                candidate_log_probs_batch_t[local_index],
            )
        return updated_scores


class OptimalTransportBatchChannel(BaseWatermark):
    def __init__(
        self,
        algorithm_config: str | OptimalTransportChannelConfig | None,
        transformers_config: TransformersConfig | None = None,
        *args,
        **kwargs,
    ) -> None:
        if transformers_config is None:
            raise ValueError("transformers_config must be provided.")
        if isinstance(algorithm_config, OptimalTransportChannelConfig):
            self.config = algorithm_config
        else:
            self.config = OptimalTransportChannelConfig(algorithm_config, transformers_config, *args, **kwargs)
        self.utils = PrefixHashUtils(self.config.device)
        self.logits_processor = OptimalTransportBatchLogitsProcessor(self.config, self.utils)
        self.last_generation_info: dict[str, Any] | None = None
        self.last_generation_infos: list[dict[str, Any]] = []
        self.text_replay_detector = OptimalTransportTextReplayDetector(self)

    def _generate_with_processor(self, prompts: Sequence[str]) -> list[str]:
        if not prompts:
            raise ValueError("prompts must be non-empty.")
        generate_with_watermark = partial(
            self.config.generation_model.generate,
            logits_processor=LogitsProcessorList([self.logits_processor]),
            **self.config.gen_kwargs,
        )
        tokenizer = self.config.generation_tokenizer
        original_padding_side = getattr(tokenizer, "padding_side", "right")
        tokenizer.padding_side = "left"
        try:
            encoded_prompt = tokenizer(
                list(prompts),
                return_tensors="pt",
                padding=True,
                add_special_tokens=True,
            ).to(self.config.device)
        finally:
            tokenizer.padding_side = original_padding_side
        encoded_watermarked_text = generate_with_watermark(**encoded_prompt)
        prompt_width = int(encoded_prompt["input_ids"].shape[1])
        self.logits_processor.finalize_after_generation(encoded_watermarked_text)

        generation_infos: list[dict[str, Any]] = []
        generated_texts: list[str] = []
        prompt_ids = encoded_prompt["input_ids"].detach().cpu()
        attention_mask = encoded_prompt["attention_mask"].detach().cpu()
        output_ids = encoded_watermarked_text.detach().cpu()
        generated_counts = self.logits_processor.generated_token_counts
        generation_results = self.logits_processor.last_generation_results

        for row_index, prompt_text in enumerate(prompts):
            prompt_token_ids = prompt_ids[row_index][attention_mask[row_index].bool()].tolist()
            generated_count = int(generated_counts[row_index]) if row_index < len(generated_counts) else 0
            generated_token_ids = output_ids[row_index, prompt_width : prompt_width + generated_count].tolist()
            output_token_ids = [int(x) for x in prompt_token_ids] + [int(x) for x in generated_token_ids]
            generated_text = tokenizer.decode(generated_token_ids, skip_special_tokens=True)
            full_text = tokenizer.decode(output_token_ids, skip_special_tokens=True)
            generation_info = {
                "prompt_token_ids": [int(x) for x in prompt_token_ids],
                "output_token_ids": [int(x) for x in output_token_ids],
                "generated_token_ids": [int(x) for x in generated_token_ids],
                "generated_text": str(generated_text),
                "full_text": str(full_text),
                "prompt": str(prompt_text),
                "channel_result": generation_results[row_index] if row_index < len(generation_results) else None,
            }
            generation_infos.append(generation_info)
            generated_texts.append(str(generated_text))

        self.last_generation_infos = generation_infos
        self.last_generation_info = None if not generation_infos else generation_infos[0]
        return generated_texts

    def generate_watermarked_texts(
        self,
        prompts: Sequence[str],
        messages: Sequence[Sequence[int] | np.ndarray],
        *args,
        **kwargs,
    ) -> list[str]:
        del args
        del kwargs
        prompts_list = [str(prompt) for prompt in prompts]
        if len(prompts_list) != len(messages):
            raise ValueError("prompts and messages must have matching lengths.")
        self.logits_processor.set_batch_messages(messages)
        self.logits_processor.reset_stream()
        return self._generate_with_processor(prompts_list)

    def generate_watermarked_text(
        self,
        prompt: str,
        message: Sequence[int] | np.ndarray | None = None,
        *args,
        **kwargs,
    ) -> str:
        del args
        del kwargs
        if message is None:
            raise ValueError("message is required for OptimalTransportBatchChannel.")
        texts = self.generate_watermarked_texts([str(prompt)], [message])
        return texts[0]

    def enable_step_bit_resolver_mode(self, *args, **kwargs) -> None:
        raise NotImplementedError("OptimalTransportBatchChannel does not support feedback-driven step resolution.")

    def disable_step_bit_resolver_mode(self) -> None:
        raise NotImplementedError("OptimalTransportBatchChannel does not support feedback-driven step resolution.")

    def set_ot_original_mix_ratio(self, value: float) -> None:
        ratio = self.logits_processor._validate_ot_original_mix_ratio(value)
        self.config.ot_original_mix_ratio = float(ratio)
        self.logits_processor.set_ot_original_mix_ratio(float(ratio))

    def set_sinkhorn_backend(self, value: str) -> None:
        backend = self.logits_processor._validate_sinkhorn_backend(value)
        self.config.sinkhorn_backend = str(backend)
        self.logits_processor.set_sinkhorn_backend(str(backend))

    def analyze_generated_text(
        self,
        text: str,
        *,
        message_total_bits: int | None = None,
    ) -> dict[str, Any]:
        return self.text_replay_detector.analyze_text(
            generated_text=text,
            message_total_bits=message_total_bits,
        )

    def decode_generated_text(
        self,
        text: str,
        *,
        total_message_bits: int,
    ) -> dict[str, Any]:
        detection_result = self.analyze_generated_text(
            text,
            message_total_bits=total_message_bits,
        )
        codec = MajorityCodec(carrier_bits=int(self.config.carrier_bits))
        decode_result = codec.decode_detection_result(
            detection_result,
            total_message_bits=total_message_bits,
        )
        return {
            "detection_result": detection_result,
            "decode_result": decode_result,
        }

    def detect_watermark(self, text: str, return_dict: bool = True, *args, **kwargs):
        del args
        use_model_replay = bool(kwargs.pop("use_model_replay", False))
        if use_model_replay:
            total_message_bits = kwargs.pop("total_message_bits", None)
            detection_result = self.analyze_generated_text(
                text,
                message_total_bits=total_message_bits,
            )
            if total_message_bits is not None:
                codec = MajorityCodec(carrier_bits=int(self.config.carrier_bits))
                detection_result["decode_result"] = codec.decode_detection_result(
                    detection_result,
                    total_message_bits=int(total_message_bits),
                )
            if return_dict:
                return detection_result
            return detection_result
        result = self.last_generation_info["channel_result"] if self.last_generation_info is not None else None
        if return_dict:
            return {"available": result is not None, "channel_result": result}
        return result

    def get_data_for_visualization(self, text: str, *args, **kwargs) -> DataForVisualization:
        del args
        del kwargs
        encoded_text = self.config.generation_tokenizer(
            text,
            return_tensors="pt",
            add_special_tokens=False,
        )["input_ids"][0].to(self.config.device)
        decoded_tokens = []
        highlight_values = []
        for token_id in encoded_text:
            decoded_tokens.append(self.config.generation_tokenizer.decode(token_id.item()))
            highlight_values.append(0)
        return DataForVisualization(decoded_tokens, highlight_values)


__all__ = ["OptimalTransportBatchChannel", "OptimalTransportBatchLogitsProcessor"]
