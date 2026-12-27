from __future__ import annotations

from functools import partial
from pathlib import Path
from typing import Any, Sequence
import sys


import numpy as np
import torch
from transformers import LogitsProcessorList

from ..runtime import TransformersConfig
from ..runtime import DataForVisualization
from ..runtime import BaseWatermark

from .kgw import KGWChannelConfig, KGWChannelLogitsProcessor
from ._optimal_transport_core import PrefixHashUtils, StepMetadata, _bit_array_to_int, _normalize_any_bit_sequence
from ..codecs.majority import MajorityCodec
from .text_replay_detector import TextReplayDetector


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


class KGWPrefixBatchLogitsProcessor(KGWChannelLogitsProcessor):
    def __init__(self, config: KGWChannelConfig, utils: PrefixHashUtils) -> None:
        super().__init__(config, utils)
        self._row_messages: list[np.ndarray] = []
        self._pending_step_metadata_by_row: list[StepMetadata | None] = []
        self._runtime_debugs_by_row: list[list[dict[str, Any]]] = []
        self._observed_bit_values_by_row: list[list[int]] = []
        self._observed_bits_by_row: list[list[list[int]]] = []
        self._prob_sq_sums_by_row: list[list[float]] = []
        self._generated_token_counts: list[int] = []
        self._pending_kgw_bias_debug_by_row: list[list[dict[str, Any]] | None] = []
        self.last_generation_results: list[dict[str, Any]] = []
        self._terminal_ids = _terminal_token_ids(config.generation_tokenizer)

    @property
    def generated_token_counts(self) -> list[int]:
        return [int(x) for x in self._generated_token_counts]

    def enable_step_bit_resolver_mode(self, *args, **kwargs) -> None:
        raise NotImplementedError("KGWPrefixBatchChannel does not support feedback-driven step resolution.")

    def disable_step_bit_resolver_mode(self) -> None:
        raise NotImplementedError("KGWPrefixBatchChannel does not support feedback-driven step resolution.")

    def set_batch_messages(self, messages: Sequence[Sequence[int] | np.ndarray]) -> None:
        normalized_messages: list[np.ndarray] = []
        for message in messages:
            bits = _normalize_any_bit_sequence(message).astype(np.uint8)
            normalized_messages.append(bits)
        if not normalized_messages:
            raise ValueError("messages must be non-empty.")
        self._row_messages = normalized_messages
        self.target_bits = None
        self.target_value = None
        self.full_message_bits = None
        self.step_bit_resolver_fn = None
        self.feedback_observer_fn = None

    def reset_stream(self) -> None:
        self.state = None
        self._pending_step_metadata = None
        self.observed_bit_values = []
        self.observed_bits = []
        self.runtime_debug = []
        self.prob_sq_sums = []
        self.last_generation_result = None
        self.last_generation_results = []
        self.resolver_call_count = 0
        self._pending_step_metadata_by_row = []
        self._runtime_debugs_by_row = []
        self._observed_bit_values_by_row = []
        self._observed_bits_by_row = []
        self._prob_sq_sums_by_row = []
        self._generated_token_counts = []
        self._pending_kgw_bias_debug_by_row = []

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
            "alive_mask": torch.ones((batch_size,), dtype=torch.bool, device=self.device),
        }
        self._pending_step_metadata_by_row = [None for _ in range(batch_size)]
        self._runtime_debugs_by_row = [[] for _ in range(batch_size)]
        self._observed_bit_values_by_row = [[] for _ in range(batch_size)]
        self._observed_bits_by_row = [[] for _ in range(batch_size)]
        self._prob_sq_sums_by_row = [[] for _ in range(batch_size)]
        self._generated_token_counts = [0 for _ in range(batch_size)]
        self._pending_kgw_bias_debug_by_row = [None for _ in range(batch_size)]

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
    ) -> tuple[np.ndarray, int, np.ndarray]:
        message_bits = self._row_messages[row_index]
        if int(message_bits.size) == int(self.k_bits):
            target_bits = message_bits.astype(np.uint8)
            routed_positions = np.arange(self.k_bits, dtype=np.int64)
        else:
            routed_positions = self._select_routed_message_positions(prefix_hash, int(message_bits.size))
            target_bits = message_bits[routed_positions].astype(np.uint8)
        target_value = int(_bit_array_to_int(target_bits))
        return target_bits, target_value, routed_positions.astype(np.int64)

    def _finalize_row(self, row_index: int, sampled_token_id: int) -> None:
        metadata = self._pending_step_metadata_by_row[row_index]
        if metadata is None:
            return
        sampled_bits = None
        sampled_bit_value = None
        sampled_hamming = None
        try:
            candidate_position = metadata.candidate_token_ids.index(int(sampled_token_id))
        except ValueError:
            candidate_position = -1
        if candidate_position >= 0:
            sampled_bits_arr = np.asarray(metadata.candidate_bits[candidate_position], dtype=np.uint8)
            sampled_bits = [int(x) for x in sampled_bits_arr.tolist()]
            sampled_bit_value = int(metadata.candidate_bit_values[candidate_position])
            target_bits_arr = np.asarray(metadata.target_bits, dtype=np.uint8)
            if target_bits_arr.size == sampled_bits_arr.size:
                sampled_hamming = int(np.sum(np.bitwise_xor(sampled_bits_arr, target_bits_arr), dtype=np.int64))
            self._observed_bit_values_by_row[row_index].append(int(sampled_bit_value))
            self._observed_bits_by_row[row_index].append(list(sampled_bits))
        prob_sq_sums = self._prob_sq_sums_by_row[row_index]
        record = {
            "token_index": int(metadata.token_index),
            "effective_step_index": int(metadata.effective_step_index),
            "prefix_hash": int(metadata.prefix_hash),
            "prefix_repeat_count": int(metadata.prefix_repeat_count),
            "target_bits": [int(x) for x in metadata.target_bits],
            "target_value": int(metadata.target_value),
            "routed_message_positions": [int(x) for x in metadata.routed_message_positions],
            "sampled_token_id": int(sampled_token_id),
            "sampled_bit_value": None if sampled_bit_value is None else int(sampled_bit_value),
            "sampled_bits": None if sampled_bits is None else [int(x) for x in sampled_bits],
            "sampled_hamming_distance": None if sampled_hamming is None else int(sampled_hamming),
            "used_ot": False,
            "ot_solver": "kgw_bias",
            "entropy_before": float(metadata.entropy_before),
            "entropy_after": float(metadata.entropy_after),
            "entropy_max": float(metadata.entropy_max),
            "entropy_adjusted": bool(metadata.entropy_adjusted),
            "entropy_adapt_mode": str(metadata.entropy_adapt_mode),
            "entropy_adapt_param": None if metadata.entropy_adapt_param is None else float(metadata.entropy_adapt_param),
            "candidate_size": int(len(metadata.candidate_token_ids)),
            "candidate_token_ids": [int(x) for x in metadata.candidate_token_ids],
            "candidate_bit_values": [int(x) for x in metadata.candidate_bit_values],
            "candidate_bits": [[int(v) for v in bits] for bits in metadata.candidate_bits],
            "prob_square": float(prob_sq_sums[metadata.effective_step_index])
            if 0 <= metadata.effective_step_index < len(prob_sq_sums)
            else None,
        }
        kgw_debug = self._pending_kgw_bias_debug_by_row[row_index]
        if kgw_debug is not None:
            record["kgw_bias_debug"] = list(kgw_debug)
        self._runtime_debugs_by_row[row_index].append(record)
        self._pending_step_metadata_by_row[row_index] = None
        self._pending_kgw_bias_debug_by_row[row_index] = None

    def _advance_previous_step(self, input_ids: torch.LongTensor) -> None:
        if self.state is None:
            return
        previous_alive = self.state["alive_mask"].clone()
        if input_ids.ndim != 2 or input_ids.shape[1] <= 0:
            return
        sampled_tokens = input_ids[:, -1]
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
                "sampling_mode": "kgw_bias",
                "kgw_delta": float(self.bias_delta),
            }
            self.last_generation_results.append(result)
        self.last_generation_result = None if not self.last_generation_results else self.last_generation_results[0]

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.Tensor:
        batch_size, vocab_size = scores.shape
        self._ensure_batch_state(batch_size)
        if self.state is None:
            return scores
        if int(self.state["num_calls"]) > 0:
            self._advance_previous_step(input_ids)
        token_index = int(self.state["num_calls"])
        self.state["num_calls"] = token_index + 1
        if token_index < int(self.token_offset):
            return scores
        active_indices = torch.nonzero(self.state["alive_mask"], as_tuple=False).reshape(-1)
        if active_indices.numel() <= 0:
            return scores

        updated_scores = scores.clone()
        top_k = min(max(int(self.candidate_top_k), 2), int(vocab_size))
        top_k_result = torch.topk(scores[active_indices], k=top_k, dim=1)

        for local_index, row_index_tensor in enumerate(active_indices):
            row_index = int(row_index_tensor.item())
            row_scores = scores[row_index]
            prob_sq_sum = float(torch.sum(torch.softmax(row_scores.float(), dim=-1).pow(2)).item())
            self._prob_sq_sums_by_row[row_index].append(prob_sq_sum)
            prefix_repeat_count = self._consume_prefix_repeat_count_for_row(row_index)
            if self._should_skip_repeated_prefix(prefix_repeat_count):
                continue
            prefix_hash = self._compute_prefix_hash_for_row(row_index, prefix_repeat_count)
            target_bits, target_value, routed_positions = self._resolve_target_for_row(
                row_index=row_index,
                prefix_hash=prefix_hash,
            )
            top_k_indices = top_k_result.indices[local_index]
            top_k_probs = torch.softmax(top_k_result.values[local_index].float(), dim=-1)
            probs, entropy_info = self._maybe_entropy_adapt(top_k_probs)
            candidate_bit_values, candidate_bits = self._compute_candidate_bit_values(prefix_hash, top_k_indices)
            sampling_probs, kgw_bias_debug = self._compute_kgw_bias_probs(
                probs=probs,
                candidate_bits=candidate_bits,
                target_bits=target_bits,
            )
            self._pending_step_metadata_by_row[row_index] = StepMetadata(
                token_index=int(token_index),
                effective_step_index=int(token_index - self.token_offset),
                prefix_hash=int(prefix_hash),
                prefix_repeat_count=int(prefix_repeat_count),
                target_bits=target_bits.astype(int).tolist(),
                target_value=int(target_value),
                routed_message_positions=routed_positions.astype(int).tolist(),
                candidate_token_ids=top_k_indices.detach().cpu().tolist(),
                candidate_bit_values=candidate_bit_values.astype(int).tolist(),
                candidate_bits=candidate_bits.astype(int).tolist(),
                target_mass_at_message=float(1.0 / float(1 << len(target_bits))),
                used_ot=False,
                ot_solver="kgw_bias",
                entropy_before=float(entropy_info["entropy_before"]),
                entropy_after=float(entropy_info["entropy_after"]),
                entropy_max=float(entropy_info["entropy_max"]),
                entropy_adjusted=bool(entropy_info["entropy_adjusted"]),
                entropy_adapt_mode=str(entropy_info["entropy_adapt_mode"]),
                entropy_adapt_param=entropy_info["entropy_adapt_param"],
            )
            self._pending_kgw_bias_debug_by_row[row_index] = kgw_bias_debug
            candidate_log_probs = np.log(np.clip(sampling_probs, 1e-20, None))
            updated_scores[row_index].fill_(-1e12)
            updated_scores[row_index].scatter_(
                0,
                top_k_indices,
                torch.as_tensor(candidate_log_probs, dtype=scores.dtype, device=self.device),
            )
        return updated_scores


class KGWPrefixBatchChannel(BaseWatermark):
    def __init__(
        self,
        algorithm_config: str | KGWChannelConfig | None,
        transformers_config: TransformersConfig | None = None,
        *args,
        **kwargs,
    ) -> None:
        if transformers_config is None:
            raise ValueError("transformers_config must be provided.")
        if isinstance(algorithm_config, KGWChannelConfig):
            self.config = algorithm_config
        else:
            self.config = KGWChannelConfig(algorithm_config, transformers_config, *args, **kwargs)
        self.utils = PrefixHashUtils(self.config.device)
        self.logits_processor = KGWPrefixBatchLogitsProcessor(self.config, self.utils)
        self.last_generation_info: dict[str, Any] | None = None
        self.last_generation_infos: list[dict[str, Any]] = []
        self.text_replay_detector = TextReplayDetector(self)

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
            raise ValueError("message is required for KGWPrefixBatchChannel.")
        texts = self.generate_watermarked_texts([str(prompt)], [message])
        return texts[0]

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


__all__ = ["KGWPrefixBatchChannel", "KGWPrefixBatchLogitsProcessor"]
