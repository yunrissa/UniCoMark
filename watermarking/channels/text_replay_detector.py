from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import torch


def _normalize_token_ids(token_ids: Sequence[int] | np.ndarray | torch.Tensor, *, name: str) -> list[int]:
    if isinstance(token_ids, torch.Tensor):
        values = token_ids.detach().cpu().reshape(-1).tolist()
    else:
        values = np.asarray(token_ids, dtype=np.int64).reshape(-1).tolist()
    normalized = [int(x) for x in values]
    if any(value < 0 for value in normalized):
        raise ValueError(f"{name} must contain non-negative token ids.")
    return normalized


class TextReplayDetector:
    def __init__(self, channel: Any) -> None:
        self.channel = channel
        self.config = channel.config
        self.processor = channel.logits_processor
        self.tokenizer = self.config.generation_tokenizer
        self.device = self.config.device

    def _build_generated_context(self, generated_token_ids: Sequence[int], token_index: int) -> torch.LongTensor:
        context_width = max(int(self.config.ngram_len) - 1, 0)
        if context_width <= 0:
            return torch.zeros((1, 0), dtype=torch.long, device=self.device)
        generated = [int(x) for x in generated_token_ids[: max(int(token_index), 0)]]
        padded = [0 for _ in range(max(context_width - len(generated), 0))] + generated[-context_width:]
        return torch.as_tensor([padded], dtype=torch.long, device=self.device)

    def analyze_token_ids(
        self,
        *,
        generated_token_ids: Sequence[int] | np.ndarray | torch.Tensor,
        message_total_bits: int | None = None,
    ) -> dict[str, Any]:
        generated_ids = _normalize_token_ids(generated_token_ids, name="generated_token_ids")
        if not generated_ids:
            return {
                "generated_token_ids": [],
                "message_total_bits": None if message_total_bits is None else int(message_total_bits),
                "token_offset": int(self.processor.token_offset),
                "sampling_mode": "token_hash_replay",
                "token_bit_mapping": str(self.processor.token_bit_mapping),
                "observed_bit_values": [],
                "observed_bits": [],
                "observed_records": [],
            }

        replay_message_bits = int(message_total_bits) if message_total_bits is not None else int(self.processor.k_bits)
        if replay_message_bits <= 0:
            raise ValueError("message_total_bits must be positive when provided.")

        observed_bit_values: list[int] = []
        observed_bits: list[list[int]] = []
        observed_records: list[dict[str, Any]] = []

        token_offset = int(self.processor.token_offset)
        prefix_occurrence_counts: dict[tuple[int, ...], int] = {}

        for token_index, sampled_token_id in enumerate(generated_ids):
            if token_index < token_offset:
                continue

            context = self._build_generated_context(generated_ids, token_index)
            prefix_repeat_count = self.processor._consume_prefix_repeat_count(context, prefix_occurrence_counts)
            if self.processor._should_skip_repeated_prefix(prefix_repeat_count):
                continue
            prefix_hash = self.processor._compute_prefix_hash_from_context(
                context,
                prefix_repeat_count=prefix_repeat_count,
            )
            routed_positions = self.processor._select_routed_message_positions(
                prefix_hash,
                replay_message_bits,
            )
            token_tensor = torch.as_tensor([int(sampled_token_id)], dtype=torch.long, device=self.device)
            candidate_bit_values, candidate_bits = self.processor._compute_candidate_bit_values(
                prefix_hash,
                token_tensor,
            )
            sampled_bit_value = int(candidate_bit_values[0])
            sampled_bits = [int(x) for x in candidate_bits[0]]
            observed_bit_values.append(int(sampled_bit_value))
            observed_bits.append(list(sampled_bits))

            observed_records.append(
                {
                    "token_index": int(token_index),
                    "effective_step_index": int(token_index - token_offset),
                    "prefix_hash": int(prefix_hash),
                    "prefix_repeat_count": int(prefix_repeat_count),
                    "target_bits": None,
                    "target_value": None,
                    "routed_message_positions": routed_positions.astype(int).tolist(),
                    "sampled_token_id": int(sampled_token_id),
                    "sampled_bit_value": int(sampled_bit_value),
                    "sampled_bits": [int(x) for x in sampled_bits],
                    "sampled_hamming_distance": None,
                    "used_ot": None,
                    "ot_solver": "token_hash_replay",
                    "entropy_before": None,
                    "entropy_after": None,
                    "entropy_max": None,
                    "entropy_adjusted": None,
                    "entropy_adapt_mode": None,
                    "entropy_adapt_param": None,
                    "target_mass_at_message": None,
                    "candidate_size": 1,
                    "candidate_token_ids": [int(sampled_token_id)],
                    "candidate_bit_values": [int(sampled_bit_value)],
                    "prob_square": None,
                    "sampled_token_in_candidates": True,
                }
            )

        return {
            "generated_token_ids": list(generated_ids),
            "message_total_bits": int(replay_message_bits),
            "token_offset": int(token_offset),
            "sampling_mode": "token_hash_replay",
            "token_bit_mapping": str(self.processor.token_bit_mapping),
            "observed_bit_values": [int(x) for x in observed_bit_values],
            "observed_bits": [[int(v) for v in bits] for bits in observed_bits],
            "observed_records": list(observed_records),
        }

    def analyze_text(
        self,
        *,
        generated_text: str,
        message_total_bits: int | None = None,
    ) -> dict[str, Any]:
        generated_ids = self.tokenizer(generated_text, return_tensors="pt", add_special_tokens=False)["input_ids"][0]
        result = self.analyze_token_ids(
            generated_token_ids=generated_ids,
            message_total_bits=message_total_bits,
        )
        result.update(
            {
                "generated_text": str(generated_text),
            }
        )
        return result


__all__ = ["TextReplayDetector"]
