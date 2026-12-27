from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Optional, Sequence
import sys

import numpy as np
import torch
from transformers import LogitsProcessorList


from ..runtime import DataForVisualization
from ..runtime import BaseWatermark

from ._optimal_transport_core import (
    OptimalTransportBaseConfig,
    OptimalTransportBaseLogitsProcessor,
    PrefixHashUtils,
    StepMetadata,
)
from .text_replay_detector import TextReplayDetector


class KGWChannelConfig(OptimalTransportBaseConfig):
    def initialize_parameters(self) -> None:
        super().initialize_parameters()
        self.kgw_delta = float(self.config_dict.get("kgw_delta", 1.0))
        if self.kgw_delta < 0.0:
            raise ValueError("kgw_delta must be non-negative.")

    @property
    def algorithm_name(self) -> str:
        return "KGWChannel"


class KGWChannelLogitsProcessor(OptimalTransportBaseLogitsProcessor):
    def __init__(self, config: KGWChannelConfig, utils: PrefixHashUtils) -> None:
        super().__init__(config, utils)
        self.bias_delta = float(config.kgw_delta)
        self._pending_kgw_bias_debug: list[dict[str, Any]] | None = None

    def reset_stream(self) -> None:
        super().reset_stream()
        self._pending_kgw_bias_debug = None

    def _compute_kgw_bias_probs(
        self,
        probs: np.ndarray,
        candidate_bits: np.ndarray,
        target_bits: np.ndarray,
    ) -> tuple[np.ndarray, list[dict[str, Any]]]:
        base_probs = np.asarray(probs, dtype=np.float64).reshape(-1)
        if base_probs.size != int(candidate_bits.shape[0]):
            raise ValueError("candidate size mismatch.")
        if base_probs.size <= 0:
            raise ValueError("candidate distribution must be non-empty.")
        base_probs = np.clip(base_probs, 0.0, None)
        total = float(np.sum(base_probs))
        if total <= 0.0 or not np.isfinite(total):
            base_probs = np.full((candidate_bits.shape[0],), 1.0 / float(candidate_bits.shape[0]), dtype=np.float64)
        else:
            base_probs = base_probs / total

        adjusted_logits = np.log(np.clip(base_probs, 1e-20, None))
        debug_rows: list[dict[str, Any]] = []
        width = int(candidate_bits.shape[1])
        for bit_index in range(width):
            target_bit = int(target_bits[bit_index])
            target_mask = candidate_bits[:, bit_index].astype(np.int64) == target_bit
            adjusted_logits[target_mask] += float(self.bias_delta)
            debug_rows.append(
                {
                    "bit_index": int(bit_index),
                    "target_bit": int(target_bit),
                    "delta": float(self.bias_delta),
                    "match_candidate_count": int(np.sum(target_mask)),
                    "candidate_count": int(candidate_bits.shape[0]),
                }
            )

        adjusted_logits = adjusted_logits - float(np.max(adjusted_logits))
        adjusted_probs = np.exp(adjusted_logits)
        adjusted_sum = float(np.sum(adjusted_probs))
        if adjusted_sum <= 0.0 or not np.isfinite(adjusted_sum):
            return base_probs.astype(np.float64), debug_rows
        return (adjusted_probs / adjusted_sum).astype(np.float64), debug_rows

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.Tensor:
        batch_size, vocab_size = scores.shape
        if batch_size != 1:
            raise ValueError("KGWChannelLogitsProcessor currently supports batch_size=1 only.")
        if self.target_bits is None and self.full_message_bits is None and self.step_bit_resolver_fn is None:
            return scores
        probs0 = torch.softmax(scores[0].float(), dim=-1)
        prob_sq_sum = float(torch.sum(probs0 * probs0).item())
        if self.state is None:
            self.state = {
                "context": torch.zeros((batch_size, self.config.ngram_len - 1), dtype=torch.int64, device=self.device),
                "num_calls": 0,
                "prefix_occurrence_counts": {},
            }
        else:
            self._finalize_previous_sample(input_ids)
        if self.state["num_calls"] > 0:
            self.state["context"] = torch.cat((self.state["context"], input_ids[:, -1:]), dim=1)
            self.state["context"] = self.state["context"][:, 1:]
        self.state["num_calls"] += 1
        token_index = self.state["num_calls"] - 1
        if token_index < self.token_offset:
            return scores
        self.prob_sq_sums.append(prob_sq_sum)
        prefix_repeat_count = self._consume_prefix_repeat_count(
            self.state["context"].clone(),
            self.state["prefix_occurrence_counts"],
        )
        if self._should_skip_repeated_prefix(prefix_repeat_count):
            return scores
        prefix_hash = self._compute_prefix_hash_from_context(
            self.state["context"].clone(),
            prefix_repeat_count=prefix_repeat_count,
        )
        step_target_bits, step_target_value, routed_positions = self._resolve_target_for_step(
            prefix_hash,
            prefix_repeat_count,
        )
        top_k = min(max(int(self.candidate_top_k), 2), int(vocab_size))
        top_k_result = torch.topk(scores, k=top_k, dim=1)
        top_k_indices = top_k_result.indices
        top_k_probs = torch.softmax(top_k_result.values[0].float(), dim=-1)
        probs, entropy_info = self._maybe_entropy_adapt(top_k_probs)
        candidate_bit_values, candidate_bits = self._compute_candidate_bit_values(prefix_hash, top_k_indices[0])
        sampling_probs, kgw_bias_debug = self._compute_kgw_bias_probs(
            probs=probs,
            candidate_bits=candidate_bits,
            target_bits=step_target_bits,
        )
        self._pending_step_metadata = StepMetadata(
            token_index=int(token_index),
            effective_step_index=int(token_index - self.token_offset),
            prefix_hash=int(prefix_hash),
            prefix_repeat_count=int(prefix_repeat_count),
            target_bits=step_target_bits.astype(int).tolist(),
            target_value=int(step_target_value),
            routed_message_positions=routed_positions.astype(int).tolist(),
            candidate_token_ids=top_k_indices[0].detach().cpu().tolist(),
            candidate_bit_values=candidate_bit_values.astype(int).tolist(),
            candidate_bits=candidate_bits.astype(int).tolist(),
            target_mass_at_message=float(1.0 / float(1 << len(step_target_bits))),
            used_ot=False,
            ot_solver="kgw_bias",
            entropy_before=float(entropy_info["entropy_before"]),
            entropy_after=float(entropy_info["entropy_after"]),
            entropy_max=float(entropy_info["entropy_max"]),
            entropy_adjusted=bool(entropy_info["entropy_adjusted"]),
            entropy_adapt_mode=str(entropy_info["entropy_adapt_mode"]),
            entropy_adapt_param=entropy_info["entropy_adapt_param"],
        )
        candidate_log_probs = np.log(np.clip(sampling_probs, 1e-20, None))
        updated_scores = torch.full_like(scores, -1e12)
        updated_scores.scatter_(
            1,
            top_k_indices,
            torch.as_tensor(candidate_log_probs, dtype=scores.dtype, device=self.device).view(1, -1),
        )
        pending = self._pending_step_metadata
        if pending is not None:
            pending.entropy_adapt_mode = f"{pending.entropy_adapt_mode}|kgw_bias"
        self._pending_kgw_bias_debug = kgw_bias_debug
        return updated_scores

    def _finalize_previous_sample(self, input_ids: torch.LongTensor) -> None:
        super()._finalize_previous_sample(input_ids)
        if self.runtime_debug and self._pending_kgw_bias_debug is not None:
            self.runtime_debug[-1]["kgw_bias_debug"] = list(self._pending_kgw_bias_debug)
            self._pending_kgw_bias_debug = None

    def finalize_after_generation(self, encoded_ids: torch.LongTensor) -> None:
        super().finalize_after_generation(encoded_ids)
        if self.last_generation_result is not None:
            self.last_generation_result["sampling_mode"] = "kgw_bias"
            self.last_generation_result["kgw_delta"] = float(self.bias_delta)


class KGWChannel(BaseWatermark):
    def __init__(
        self,
        algorithm_config: str | KGWChannelConfig | None,
        transformers_config=None,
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
        self.logits_processor = KGWChannelLogitsProcessor(self.config, self.utils)
        self.last_generation_info: dict[str, Any] | None = None
        self.text_replay_detector = TextReplayDetector(self)

    def _generate_with_processor(self, prompt: str) -> str:
        generate_with_watermark = self.config.generation_model.generate
        encoded_prompt = self.config.generation_tokenizer(prompt, return_tensors="pt", add_special_tokens=True).to(self.config.device)
        encoded_watermarked_text = generate_with_watermark(
            **encoded_prompt,
            logits_processor=LogitsProcessorList([self.logits_processor]),
            **self.config.gen_kwargs,
        )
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
        from ..codecs.majority import MajorityCodec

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
                from ..codecs.majority import MajorityCodec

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


__all__ = ["KGWChannel", "KGWChannelConfig", "KGWChannelLogitsProcessor"]
