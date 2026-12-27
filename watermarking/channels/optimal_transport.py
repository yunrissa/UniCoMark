from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, Callable, Optional, Sequence
import sys


import numpy as np
import torch
from transformers import LogitsProcessorList

from ..runtime import TransformersConfig
from ..runtime import DataForVisualization
from ..runtime import BaseWatermark

from ..token_mappings.random_mapping import TokenBitMapping
from ._optimal_transport_core import (
    OptimalTransportBaseConfig,
    OptimalTransportBaseLogitsProcessor,
    PrefixHashUtils,
    StepMetadata,
    _bit_array_to_int,
    _normalize_bit_sequence,
    _splitmix64_scalar,
)
from ..codecs.majority import MajorityCodec


@dataclass
class OptimalTransportStepMetadata(StepMetadata):
    raw_target_bits: list[int] | None = None
    mask_bits: list[int] | None = None
    candidate_token_ids_tensor: torch.Tensor | None = None
    candidate_bit_values_tensor: torch.Tensor | None = None
    candidate_bits_tensor: torch.Tensor | None = None


class OptimalTransportChannelConfig(OptimalTransportBaseConfig):
    def initialize_parameters(self) -> None:
        super().initialize_parameters()
        self.token_mapping_mode = str(self.config_dict.get("token_mapping_mode", "random")).lower()
        if self.token_mapping_mode not in {"random", "file"}:
            raise ValueError("token_mapping_mode must be 'random' or 'file'.")
        self.token_mapping_path = str(self.config_dict.get("token_mapping_path", "")).strip()
        self.token_mapping_seed = int(self.config_dict.get("token_mapping_seed", self.keys[0]))
        default_mask_key = self.keys[1] if len(self.keys) > 1 else (int(self.keys[0]) + 1)
        self.mask_key = int(self.config_dict.get("mask_key", default_mask_key))

    @property
    def algorithm_name(self) -> str:
        return "OptimalTransportChannel"


class OptimalTransportLogitsProcessor(OptimalTransportBaseLogitsProcessor):
    def __init__(self, config: OptimalTransportChannelConfig, utils: PrefixHashUtils) -> None:
        super().__init__(config, utils)
        self.mask_key = int(config.mask_key)
        self.token_mapping = TokenBitMapping(
            vocab_size=int(config.vocab_size),
            k_bits=int(config.carrier_bits),
            mapping_mode=str(config.token_mapping_mode),
            mapping_seed=int(config.token_mapping_seed),
            mapping_path=str(config.token_mapping_path),
        )
        self.token_bit_values_torch = torch.as_tensor(
            self.token_mapping.token_bit_values,
            dtype=torch.long,
            device=self.device,
        )
        self.token_bits_torch = torch.as_tensor(
            self.token_mapping.token_bits,
            dtype=torch.uint8,
            device=self.device,
        )
        self._pending_mask_bits: np.ndarray | None = None
        self._pending_raw_target_bits: np.ndarray | None = None

    def reset_stream(self) -> None:
        super().reset_stream()
        self._pending_mask_bits = None
        self._pending_raw_target_bits = None

    def _compute_prefix_mask_bits(self, prefix_hash: int) -> np.ndarray:
        mask = np.zeros((self.k_bits,), dtype=np.uint8)
        for bit_index in range(self.k_bits):
            seed = _splitmix64_scalar(int(prefix_hash) ^ _splitmix64_scalar(self.mask_key + bit_index * 0x9E3779B9))
            mask[bit_index] = np.uint8(seed & 1)
        return mask

    def _resolve_raw_target_for_step(
        self,
        prefix_hash: int,
        prefix_repeat_count: int = 0,
    ) -> tuple[np.ndarray, int, np.ndarray]:
        if self.full_message_bits is not None:
            positions = self._select_routed_message_positions(prefix_hash, int(self.full_message_bits.size))
            bits = self.full_message_bits[positions].astype(np.uint8)
            return bits, _bit_array_to_int(bits), positions.astype(np.int64)
        if self.step_bit_resolver_fn is not None:
            resolved = self.step_bit_resolver_fn(self._build_step_resolver_info(prefix_hash, prefix_repeat_count))
            if resolved is None:
                raise ValueError("step_bit_resolver_fn returned None.")
            bits = _normalize_bit_sequence(resolved, self.k_bits)
            return bits.astype(np.uint8), _bit_array_to_int(bits), np.arange(self.k_bits, dtype=np.int64)
        if self.target_bits is None or self.target_value is None:
            raise ValueError("target bits are not set.")
        return self.target_bits.astype(np.uint8), int(self.target_value), np.arange(self.k_bits, dtype=np.int64)

    def _resolve_target_for_step(
        self,
        prefix_hash: int,
        prefix_repeat_count: int = 0,
    ) -> tuple[np.ndarray, int, np.ndarray]:
        raw_target_bits, _, routed_positions = self._resolve_raw_target_for_step(
            prefix_hash,
            prefix_repeat_count,
        )
        mask_bits = self._compute_prefix_mask_bits(prefix_hash)
        masked_target_bits = np.bitwise_xor(raw_target_bits, mask_bits).astype(np.uint8)
        self._pending_mask_bits = mask_bits.copy()
        self._pending_raw_target_bits = raw_target_bits.copy()
        return masked_target_bits, _bit_array_to_int(masked_target_bits), routed_positions

    def _compute_candidate_bit_values(
        self,
        prefix_hash: int,
        candidate_token_ids: torch.LongTensor,
    ) -> tuple[np.ndarray, np.ndarray]:
        del prefix_hash
        token_ids = candidate_token_ids.detach().cpu().numpy().astype(np.int64).reshape(-1)
        if token_ids.size <= 0:
            raise ValueError("candidate_token_ids must be non-empty.")
        candidate_bit_values = self.token_mapping.token_bit_values[token_ids]
        candidate_bits = self.token_mapping.token_bits[token_ids]
        return candidate_bit_values.astype(np.int64), candidate_bits.astype(np.uint8)

    def _compute_candidate_bit_values_torch(
        self,
        prefix_hash: int,
        candidate_token_ids: torch.LongTensor,
    ) -> tuple[torch.LongTensor, torch.Tensor]:
        del prefix_hash
        token_ids = candidate_token_ids.to(device=self.device, dtype=torch.long)
        if token_ids.numel() <= 0:
            raise ValueError("candidate_token_ids must be non-empty.")
        candidate_bit_values = self.token_bit_values_torch[token_ids]
        candidate_bits = self.token_bits_torch[token_ids]
        return candidate_bit_values, candidate_bits

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        updated_scores = super().__call__(input_ids, scores)
        if self._pending_step_metadata is not None:
            metadata = self._pending_step_metadata
            self._pending_step_metadata = OptimalTransportStepMetadata(
                token_index=int(metadata.token_index),
                effective_step_index=int(metadata.effective_step_index),
                prefix_hash=int(metadata.prefix_hash),
                prefix_repeat_count=int(metadata.prefix_repeat_count),
                target_bits=[int(x) for x in metadata.target_bits],
                target_value=int(metadata.target_value),
                routed_message_positions=[int(x) for x in metadata.routed_message_positions],
                candidate_token_ids=[int(x) for x in metadata.candidate_token_ids],
                candidate_bit_values=[int(x) for x in metadata.candidate_bit_values],
                candidate_bits=[[int(v) for v in bits] for bits in metadata.candidate_bits],
                target_mass_at_message=float(metadata.target_mass_at_message),
                used_ot=bool(metadata.used_ot),
                ot_solver=str(metadata.ot_solver),
                entropy_before=float(metadata.entropy_before),
                entropy_after=float(metadata.entropy_after),
                entropy_max=float(metadata.entropy_max),
                entropy_adjusted=bool(metadata.entropy_adjusted),
                entropy_adapt_mode=str(metadata.entropy_adapt_mode),
                entropy_adapt_param=metadata.entropy_adapt_param,
                ot_original_mix_ratio=float(metadata.ot_original_mix_ratio),
                raw_target_bits=[]
                if self._pending_raw_target_bits is None
                else self._pending_raw_target_bits.astype(int).tolist(),
                mask_bits=[] if self._pending_mask_bits is None else self._pending_mask_bits.astype(int).tolist(),
            )
        return updated_scores

    def _finalize_previous_sample(self, input_ids: torch.LongTensor) -> None:
        if self._pending_step_metadata is None:
            return
        metadata = self._pending_step_metadata
        sampled_token_id = int(input_ids[0, -1].item())
        sampled_raw_bits = None
        sampled_bits = None
        sampled_bit_value = None
        sampled_raw_bit_value = None
        sampled_hamming = None
        mask_bits = np.asarray(getattr(metadata, "mask_bits", []), dtype=np.uint8).reshape(-1)
        raw_target_bits = np.asarray(getattr(metadata, "raw_target_bits", []), dtype=np.uint8).reshape(-1)
        try:
            candidate_position = metadata.candidate_token_ids.index(int(sampled_token_id))
        except ValueError:
            candidate_position = -1
        if candidate_position >= 0:
            sampled_raw_bit_value = int(metadata.candidate_bit_values[candidate_position])
            sampled_raw_bits = np.asarray(metadata.candidate_bits[candidate_position], dtype=np.uint8)
            if mask_bits.size == sampled_raw_bits.size:
                sampled_recovered_bits = np.bitwise_xor(sampled_raw_bits, mask_bits).astype(np.uint8)
            else:
                sampled_recovered_bits = sampled_raw_bits.astype(np.uint8)
            sampled_bits = [int(x) for x in sampled_recovered_bits.tolist()]
            sampled_bit_value = _bit_array_to_int(sampled_recovered_bits)
            if raw_target_bits.size == sampled_recovered_bits.size:
                sampled_hamming = int(
                    np.sum(
                        np.bitwise_xor(sampled_recovered_bits, raw_target_bits),
                        dtype=np.int64,
                    )
                )
            self.observed_bit_values.append(int(sampled_bit_value))
            self.observed_bits.append(list(sampled_bits))
        record = {
            "token_index": int(metadata.token_index),
            "effective_step_index": int(metadata.effective_step_index),
            "prefix_hash": int(metadata.prefix_hash),
            "prefix_repeat_count": int(metadata.prefix_repeat_count),
            "target_bits": [int(x) for x in getattr(metadata, "raw_target_bits", metadata.target_bits)],
            "target_value": None if raw_target_bits.size <= 0 else int(_bit_array_to_int(raw_target_bits)),
            "masked_target_bits": [int(x) for x in metadata.target_bits],
            "masked_target_value": int(metadata.target_value),
            "mask_bits": [int(x) for x in getattr(metadata, "mask_bits", [])],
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
            "candidate_size": int(len(metadata.candidate_token_ids)),
            "candidate_token_ids": [int(x) for x in metadata.candidate_token_ids],
            "candidate_bit_values": [int(x) for x in metadata.candidate_bit_values],
            "candidate_bits": [[int(v) for v in bits] for bits in metadata.candidate_bits],
            "prob_square": float(self.prob_sq_sums[metadata.effective_step_index])
            if 0 <= metadata.effective_step_index < len(self.prob_sq_sums)
            else None,
        }
        self.runtime_debug.append(record)
        if self.feedback_observer_fn is not None:
            self.feedback_observer_fn(dict(record))
        self._pending_step_metadata = None
        self._pending_mask_bits = None
        self._pending_raw_target_bits = None

    def finalize_after_generation(self, encoded_ids: torch.LongTensor) -> None:
        super().finalize_after_generation(encoded_ids)
        if self.last_generation_result is not None:
            self.last_generation_result["sampling_mode"] = "optimal_transport_mask_xor"
            self.last_generation_result["token_bit_mapping"] = "predefined_fixed"


class OptimalTransportTextReplayDetector:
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
        if isinstance(generated_token_ids, torch.Tensor):
            generated_ids = generated_token_ids.detach().cpu().reshape(-1).tolist()
        else:
            generated_ids = np.asarray(generated_token_ids, dtype=np.int64).reshape(-1).tolist()
        generated_ids = [int(x) for x in generated_ids]
        if not generated_ids:
            return {
                "generated_token_ids": [],
                "message_total_bits": None if message_total_bits is None else int(message_total_bits),
                "token_offset": int(self.processor.token_offset),
                "sampling_mode": "optimal_transport_token_mapping_replay",
                "token_bit_mapping": "predefined_fixed",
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
            mask_bits = self.processor._compute_prefix_mask_bits(prefix_hash)
            routed_positions = self.processor._select_routed_message_positions(
                prefix_hash,
                replay_message_bits,
            )
            token_tensor = torch.as_tensor([int(sampled_token_id)], dtype=torch.long, device=self.device)
            candidate_bit_values, candidate_bits = self.processor._compute_candidate_bit_values(
                prefix_hash,
                token_tensor,
            )
            sampled_raw_bit_value = int(candidate_bit_values[0])
            sampled_raw_bits = np.asarray(candidate_bits[0], dtype=np.uint8)
            sampled_bits_arr = np.bitwise_xor(sampled_raw_bits, mask_bits).astype(np.uint8)
            sampled_bits = [int(x) for x in sampled_bits_arr.tolist()]
            sampled_bit_value = int(_bit_array_to_int(sampled_bits_arr))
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
                    "masked_target_bits": None,
                    "masked_target_value": None,
                    "mask_bits": mask_bits.astype(int).tolist(),
                    "routed_message_positions": routed_positions.astype(int).tolist(),
                    "sampled_token_id": int(sampled_token_id),
                    "sampled_bit_value": int(sampled_bit_value),
                    "sampled_bits": [int(x) for x in sampled_bits],
                    "sampled_raw_bit_value": int(sampled_raw_bit_value),
                    "sampled_raw_bits": sampled_raw_bits.astype(int).tolist(),
                    "sampled_hamming_distance": None,
                    "used_ot": None,
                    "ot_solver": "optimal_transport_token_mapping_replay",
                    "entropy_before": None,
                    "entropy_after": None,
                    "entropy_max": None,
                    "entropy_adjusted": None,
                    "entropy_adapt_mode": None,
                    "entropy_adapt_param": None,
                    "target_mass_at_message": None,
                    "candidate_size": 1,
                    "candidate_token_ids": [int(sampled_token_id)],
                    "candidate_bit_values": [int(sampled_raw_bit_value)],
                    "candidate_bits": [sampled_raw_bits.astype(int).tolist()],
                    "prob_square": None,
                    "sampled_token_in_candidates": True,
                }
            )
        return {
            "generated_token_ids": list(generated_ids),
            "message_total_bits": int(replay_message_bits),
            "token_offset": int(token_offset),
            "sampling_mode": "optimal_transport_token_mapping_replay",
            "token_bit_mapping": "predefined_fixed",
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
        result["generated_text"] = str(generated_text)
        return result


class OptimalTransportChannel(BaseWatermark):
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
        self.logits_processor = OptimalTransportLogitsProcessor(self.config, self.utils)
        self.last_generation_info: dict[str, Any] | None = None
        self.text_replay_detector = OptimalTransportTextReplayDetector(self)

    def _generate_with_processor(self, prompt: str) -> str:
        generate_with_watermark = partial(
            self.config.generation_model.generate,
            logits_processor=LogitsProcessorList([self.logits_processor]),
            **self.config.gen_kwargs,
        )
        encoded_prompt = self.config.generation_tokenizer(prompt, return_tensors="pt", add_special_tokens=True).to(self.config.device)
        encoded_watermarked_text = generate_with_watermark(**encoded_prompt)
        prompt_token_count = int(encoded_prompt["input_ids"].shape[-1])
        generated_token_ids = encoded_watermarked_text[:, prompt_token_count:]
        self.logits_processor.finalize_after_generation(encoded_watermarked_text)
        generated_text = self.config.generation_tokenizer.batch_decode(generated_token_ids, skip_special_tokens=True)[0]
        full_text = self.config.generation_tokenizer.batch_decode(encoded_watermarked_text, skip_special_tokens=True)[0]
        self.last_generation_info = {
            "prompt_token_ids": encoded_prompt["input_ids"][0].detach().cpu().tolist(),
            "output_token_ids": encoded_watermarked_text[0].detach().cpu().tolist(),
            "generated_token_ids": generated_token_ids[0].detach().cpu().tolist(),
            "generated_text": generated_text,
            "full_text": full_text,
            "channel_result": self.logits_processor.last_generation_result,
        }
        return generated_text

    def generate_watermarked_text(
        self,
        prompt: str,
        message: int | Sequence[int] | np.ndarray | None = None,
        *args,
        **kwargs,
    ) -> str:
        if message is not None:
            self.logits_processor.set_target_bits(message)
        elif self.logits_processor.step_bit_resolver_fn is None:
            raise ValueError("message is required unless step bit resolver mode is enabled.")
        self.logits_processor.reset_stream()
        return self._generate_with_processor(prompt)

    def enable_step_bit_resolver_mode(
        self,
        step_bit_resolver_fn: Callable[[dict[str, Any]], Optional[Sequence[int] | np.ndarray]],
        feedback_observer_fn: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self.logits_processor.enable_step_bit_resolver_mode(step_bit_resolver_fn, feedback_observer_fn)

    def disable_step_bit_resolver_mode(self) -> None:
        self.logits_processor.disable_step_bit_resolver_mode()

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
        encoded_text = self.config.generation_tokenizer(text, return_tensors="pt", add_special_tokens=False)["input_ids"][0].to(
            self.config.device
        )
        decoded_tokens = []
        highlight_values = []
        for token_id in encoded_text:
            decoded_tokens.append(self.config.generation_tokenizer.decode(token_id.item()))
            highlight_values.append(0)
        return DataForVisualization(decoded_tokens, highlight_values)


__all__ = ["OptimalTransportChannel", "OptimalTransportChannelConfig", "OptimalTransportLogitsProcessor"]
