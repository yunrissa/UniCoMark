from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, Callable, Optional, Sequence
import importlib
import math
import sys
import warnings


import numpy as np
import torch
from transformers import LogitsProcessor, LogitsProcessorList

from ..runtime import TransformersConfig
from ..runtime import DataForVisualization
from ..runtime import BaseConfig, BaseWatermark
from .text_replay_detector import TextReplayDetector


_POT_MODULE = None


def _lazy_import_pot():
    global _POT_MODULE
    if _POT_MODULE is not None:
        return _POT_MODULE
    try:
        _POT_MODULE = importlib.import_module("ot")
        return _POT_MODULE
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "Optimal transport sampling requires the POT package. Install it with `pip install pot` in the active environment."
        ) from exc


def _normalize_bit_sequence(bits: Sequence[int] | np.ndarray, width: int) -> np.ndarray:
    arr = np.asarray(bits, dtype=np.int64).reshape(-1)
    if arr.size != int(width):
        raise ValueError(f"bit sequence must have length {int(width)}.")
    if np.any((arr != 0) & (arr != 1)):
        raise ValueError("bit sequence must contain only 0/1 values.")
    return arr.astype(np.uint8)


def _int_to_bit_array(value: int, width: int) -> np.ndarray:
    width_int = int(width)
    integer = int(value)
    if width_int <= 0:
        raise ValueError("width must be positive.")
    if integer < 0 or integer >= (1 << width_int):
        raise ValueError(f"value must be in [0, {1 << width_int}).")
    return np.fromiter((int(ch) for ch in format(integer, f"0{width_int}b")), dtype=np.uint8)


def _bit_array_to_int(bits: Sequence[int] | np.ndarray) -> int:
    arr = _normalize_bit_sequence(bits, len(np.asarray(bits).reshape(-1)))
    return int("".join(str(int(x)) for x in arr.tolist()), 2)


def _normalize_any_bit_sequence(bits: Sequence[int] | np.ndarray) -> np.ndarray:
    arr = np.asarray(bits, dtype=np.int64).reshape(-1)
    if arr.size <= 0:
        raise ValueError("bit sequence must be non-empty.")
    if np.any((arr != 0) & (arr != 1)):
        raise ValueError("bit sequence must contain only 0/1 values.")
    return arr.astype(np.uint8)


def _splitmix64_scalar(value: int) -> int:
    x = int(value) & ((1 << 64) - 1)
    x = (x + 0x9E3779B97F4A7C15) & ((1 << 64) - 1)
    z = x
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & ((1 << 64) - 1)
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & ((1 << 64) - 1)
    z = z ^ (z >> 31)
    return int(z & ((1 << 64) - 1))


def _signed64_constant(value: int) -> int:
    unsigned = int(value) & ((1 << 64) - 1)
    if unsigned >= (1 << 63):
        return int(unsigned - (1 << 64))
    return int(unsigned)


_SPLITMIX64_INCREMENT_SIGNED = _signed64_constant(0x9E3779B97F4A7C15)
_SPLITMIX64_MULT1_SIGNED = _signed64_constant(0xBF58476D1CE4E5B9)
_SPLITMIX64_MULT2_SIGNED = _signed64_constant(0x94D049BB133111EB)
_UINT64_SIGN_BIT_SIGNED = _signed64_constant(1 << 63)


def _torch_unsigned_right_shift_i64(values: torch.Tensor, shift: int) -> torch.Tensor:
    return (values >> int(shift)) & ((1 << (64 - int(shift))) - 1)


def _splitmix64_torch(values: torch.Tensor) -> torch.Tensor:
    x = values.to(dtype=torch.long) + int(_SPLITMIX64_INCREMENT_SIGNED)
    z = x
    z = (z ^ _torch_unsigned_right_shift_i64(z, 30)) * int(_SPLITMIX64_MULT1_SIGNED)
    z = (z ^ _torch_unsigned_right_shift_i64(z, 27)) * int(_SPLITMIX64_MULT2_SIGNED)
    z = z ^ _torch_unsigned_right_shift_i64(z, 31)
    return z


def _torch_uint64_sort_key(values: torch.Tensor) -> torch.Tensor:
    return torch.bitwise_xor(values.to(dtype=torch.long), int(_UINT64_SIGN_BIT_SIGNED))


def _torch_uint64_remainder(values: torch.Tensor, modulus: int) -> torch.Tensor:
    modulus_int = int(modulus)
    if modulus_int <= 0:
        raise ValueError("modulus must be positive.")
    base = torch.remainder(values.to(dtype=torch.long), modulus_int)
    if (1 << 64) % modulus_int == 0:
        return base
    correction = torch.where(
        values < 0,
        torch.full_like(base, int((1 << 64) % modulus_int)),
        torch.zeros_like(base),
    )
    return torch.remainder(base + correction, modulus_int)


def _torch_entropy(probs: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    probs = probs.clamp_min(float(eps))
    return -(probs * probs.log()).sum(dim=-1)


def _entropy_target_flatten(
    probs: torch.Tensor,
    alpha: float | torch.Tensor,
    iters: int = 24,
    eps: float = 1e-12,
) -> tuple[torch.Tensor, torch.Tensor]:
    squeeze = False
    if probs.dim() == 1:
        probs = probs.unsqueeze(0)
        squeeze = True
    probs = probs.clamp_min(float(eps))
    probs = probs / probs.sum(dim=-1, keepdim=True)
    batch_size, top_k = probs.shape
    logp = probs.log()
    entropy0 = _torch_entropy(probs, eps=eps)
    entropy_max = torch.log(torch.tensor(float(top_k), device=probs.device, dtype=probs.dtype))
    if not torch.is_tensor(alpha):
        alpha = torch.full((batch_size,), float(alpha), device=probs.device, dtype=probs.dtype)
    else:
        alpha = alpha.to(device=probs.device, dtype=probs.dtype).reshape(batch_size)
    target_entropy = (1.0 - alpha) * entropy0 + alpha * entropy_max
    lo = torch.zeros(batch_size, device=probs.device, dtype=probs.dtype)
    hi = torch.ones(batch_size, device=probs.device, dtype=probs.dtype)
    for _ in range(int(iters)):
        mid = (lo + hi) / 2.0
        candidate = torch.softmax(mid[:, None] * logp, dim=-1)
        entropy_mid = _torch_entropy(candidate, eps=eps)
        lo = torch.where(entropy_mid > target_entropy, mid, lo)
        hi = torch.where(entropy_mid <= target_entropy, mid, hi)
    gamma = (lo + hi) / 2.0
    flattened = torch.softmax(gamma[:, None] * logp, dim=-1)
    if squeeze:
        return flattened.squeeze(0), gamma.squeeze(0)
    return flattened, gamma


def _build_hamming_cost_lookup(codebook_bits: np.ndarray) -> np.ndarray:
    return np.sum(
        np.bitwise_xor(codebook_bits[:, None, :], codebook_bits[None, :, :]),
        axis=2,
        dtype=np.uint8,
    ).astype(np.uint8)


class OptimalTransportBaseConfig(BaseConfig):
    def initialize_parameters(self) -> None:
        self.ngram_len = int(self.config_dict["ngram_len"])
        raw_keys = list(self.config_dict["keys"])
        if len(raw_keys) == 0:
            raise ValueError("keys must be non-empty.")
        self.keys = raw_keys
        self.carrier_bits = int(self.config_dict.get("carrier_bits", 4))
        if self.carrier_bits <= 0:
            raise ValueError("carrier_bits must be positive.")
        if self.carrier_bits > 12:
            raise ValueError("carrier_bits > 12 is not supported.")
        self.candidate_top_k = int(
            self.config_dict.get(
                "candidate_top_k",
                getattr(self.transformers_config, "top_k", 64) if getattr(self.transformers_config, "top_k", -1) > 0 else 64,
            )
        )
        self.sinkhorn_reg = float(self.config_dict.get("sinkhorn_reg", 0.1))
        self.sinkhorn_num_iters = int(self.config_dict.get("sinkhorn_num_iters", 200))
        self.sinkhorn_stop_threshold = float(self.config_dict.get("sinkhorn_stop_threshold", 1e-6))
        self.sinkhorn_warm_start = bool(self.config_dict.get("sinkhorn_warm_start", False))
        self.runtime_debug_full_candidates = bool(self.config_dict.get("runtime_debug_full_candidates", False))
        self.runtime_debug_metrics = bool(self.config_dict.get("runtime_debug_metrics", False))
        self.runtime_fast_path = bool(self.config_dict.get("runtime_fast_path", False))
        self.ot_solver = str(self.config_dict.get("ot_solver", "sinkhorn")).lower()
        if self.ot_solver not in {"sinkhorn", "exact"}:
            raise ValueError("ot_solver must be 'sinkhorn' or 'exact'.")
        self.sinkhorn_backend = str(self.config_dict.get("sinkhorn_backend", "pot")).lower()
        if self.sinkhorn_backend not in {"pot", "torch", "triton"}:
            raise ValueError("sinkhorn_backend must be 'pot', 'torch', or 'triton'.")
        self.fallback_to_original = bool(self.config_dict.get("fallback_to_original", True))
        self.target_beta = float(self.config_dict.get("target_beta", 2.0))
        self.ot_original_mix_ratio = float(
            self.config_dict.get(
                "ot_original_mix_ratio",
                self.config_dict.get("ot_original_mix_ratio", 0.0),
            )
        )
        if not (0.0 <= self.ot_original_mix_ratio <= 1.0):
            raise ValueError("ot_original_mix_ratio must be in [0, 1].")
        self.align_ngram_prefix = bool(self.config_dict.get("align_ngram_prefix", True))
        self.repeated_prefix_policy = str(self.config_dict.get("repeated_prefix_policy", "skip")).lower()
        if self.repeated_prefix_policy not in {"skip", "rehash"}:
            raise ValueError("repeated_prefix_policy must be 'skip' or 'rehash'.")
        self.entropy_adapt_enable = bool(self.config_dict.get("entropy_adapt_enable", False))
        self.entropy_adapt_mode = str(self.config_dict.get("entropy_adapt_mode", "exact")).lower()
        if self.entropy_adapt_mode not in {"exact", "fixed"}:
            raise ValueError("entropy_adapt_mode must be 'exact' or 'fixed'.")
        self.entropy_adapt_min_ratio = float(self.config_dict.get("entropy_adapt_min_ratio", 0.0))
        raw_fixed_temps = self.config_dict.get("entropy_adapt_fixed_temps", [1.5, 2.0])
        self.entropy_adapt_fixed_temps = [float(x) for x in list(raw_fixed_temps)[:2]]
        self.token_bit_mapping = str(self.config_dict.get("token_bit_mapping", "codebook_hash")).lower()
        if self.token_bit_mapping not in {"codebook_hash", "full_vocab_partition_xor"}:
            raise ValueError("token_bit_mapping must be 'codebook_hash' or 'full_vocab_partition_xor'.")
        self.top_k = int(getattr(self.transformers_config, "top_k", -1))
        self.temperature = float(getattr(self.transformers_config, "temperature", 0.7))

    @property
    def algorithm_name(self) -> str:
        return "ClassicOptimalTransportChannel"


class PrefixHashUtils:
    def __init__(self, device: str | torch.device) -> None:
        self.device = device

    def accumulate_hash(
        self,
        current_hash: torch.LongTensor,
        data: torch.LongTensor,
        multiplier: int = 6364136223846793005,
        increment: int = 1,
    ) -> torch.LongTensor:
        for i in range(data.shape[-1]):
            current_hash = torch.add(current_hash, data[..., i])
            current_hash = torch.mul(current_hash, multiplier)
            current_hash = torch.add(current_hash, increment)
        return current_hash


@dataclass
class StepMetadata:
    token_index: int
    effective_step_index: int
    prefix_hash: int
    prefix_repeat_count: int
    target_bits: list[int]
    target_value: int
    routed_message_positions: list[int]
    candidate_token_ids: list[int]
    candidate_bit_values: list[int]
    candidate_bits: list[list[int]]
    target_mass_at_message: float
    used_ot: bool
    ot_solver: str
    entropy_before: float
    entropy_after: float
    entropy_max: float
    entropy_adjusted: bool
    entropy_adapt_mode: str
    entropy_adapt_param: float | None = None
    ot_original_mix_ratio: float = 0.0
    sampled_token_id: int | None = None
    sampled_bits: list[int] | None = None
    sampled_bit_value: int | None = None
    sampled_hamming_distance: int | None = None


class OptimalTransportBaseLogitsProcessor(LogitsProcessor):
    def __init__(self, config: OptimalTransportBaseConfig, utils: PrefixHashUtils) -> None:
        self.config = config
        self.utils = utils
        self.device = config.device
        self.state: dict[str, Any] | None = None
        self.k_bits = int(config.carrier_bits)
        self.candidate_top_k = max(2, int(config.candidate_top_k))
        self.sinkhorn_reg = float(config.sinkhorn_reg)
        self.sinkhorn_num_iters = int(config.sinkhorn_num_iters)
        self.sinkhorn_stop_thr = float(config.sinkhorn_stop_threshold)
        self.sinkhorn_warm_start_enable = bool(config.sinkhorn_warm_start)
        self.runtime_debug_full_candidates = bool(getattr(config, "runtime_debug_full_candidates", False))
        self.runtime_debug_metrics_enable = bool(getattr(config, "runtime_debug_metrics", False))
        self.runtime_fast_path_enable = bool(getattr(config, "runtime_fast_path", False))
        self.ot_solver = str(config.ot_solver)
        self.sinkhorn_backend = str(config.sinkhorn_backend)
        self.fallback_to_original = bool(config.fallback_to_original)
        self.ot_original_mix_ratio = self._validate_ot_original_mix_ratio(config.ot_original_mix_ratio)
        self.repeated_prefix_policy = str(config.repeated_prefix_policy)
        self.token_offset = max(int(config.ngram_len) - 1, 0) if bool(config.align_ngram_prefix) else 0
        self.entropy_adapt_enable = bool(config.entropy_adapt_enable)
        self.entropy_adapt_mode = str(config.entropy_adapt_mode)
        self.entropy_adapt_min_ratio = float(config.entropy_adapt_min_ratio)
        self.entropy_adapt_fixed_temps = [float(x) for x in config.entropy_adapt_fixed_temps]
        self.token_bit_mapping = str(config.token_bit_mapping)
        self.key_bits = int(config.keys[0])
        self.routing_key = int(config.keys[1]) if len(config.keys) > 1 else (int(config.keys[0]) + 1)
        self.codebook_size = 1 << self.k_bits
        self.codebook_values = np.arange(self.codebook_size, dtype=np.int64)
        self.codebook_bits = np.asarray(
            [_int_to_bit_array(int(value), self.k_bits) for value in self.codebook_values.tolist()],
            dtype=np.uint8,
        )
        self.hamming_cost_lookup = _build_hamming_cost_lookup(self.codebook_bits)
        self.target_mass = np.full((self.codebook_size,), 1.0 / float(self.codebook_size), dtype=np.float64)
        self._hamming_cost_lookup_torch = torch.as_tensor(
            self.hamming_cost_lookup,
            dtype=torch.uint8,
            device=self.device,
        )
        self._target_mass_torch = torch.as_tensor(
            self.target_mass,
            dtype=torch.float32,
            device=self.device,
        )
        kernel_dtype = torch.float32
        if float(self.sinkhorn_reg) > 0.0:
            self._sinkhorn_cost_kernel_values_torch = torch.exp(
                -torch.arange(self.k_bits + 1, dtype=kernel_dtype, device=self.device) / float(self.sinkhorn_reg)
            )
        else:
            self._sinkhorn_cost_kernel_values_torch = torch.ones(
                (self.k_bits + 1,),
                dtype=kernel_dtype,
                device=self.device,
            )
        self.target_bits: np.ndarray | None = None
        self.target_value: int | None = None
        self.full_message_bits: np.ndarray | None = None
        self.step_bit_resolver_fn: Callable[[dict[str, Any]], Optional[Sequence[int] | np.ndarray]] | None = None
        self.feedback_observer_fn: Callable[[dict[str, Any]], None] | None = None
        self._pending_step_metadata: StepMetadata | None = None
        self.observed_bit_values: list[int] = []
        self.observed_bits: list[list[int]] = []
        self.runtime_debug: list[dict[str, Any]] = []
        self.prob_sq_sums: list[float] = []
        self.last_generation_result: dict[str, Any] | None = None
        self.resolver_call_count = 0
        self._sinkhorn_warm_start_log_v: torch.Tensor | None = None
        self._sinkhorn_triton_warning_emitted = False

    @staticmethod
    def _validate_ot_original_mix_ratio(value: float) -> float:
        ratio = float(value)
        if not (0.0 <= ratio <= 1.0):
            raise ValueError("ot_original_mix_ratio must be in [0, 1].")
        return ratio

    @staticmethod
    def _validate_sinkhorn_backend(value: str) -> str:
        backend = str(value).strip().lower()
        if backend not in {"pot", "torch", "triton"}:
            raise ValueError("sinkhorn_backend must be 'pot', 'torch', or 'triton'.")
        return backend

    def set_ot_original_mix_ratio(self, value: float) -> None:
        self.ot_original_mix_ratio = self._validate_ot_original_mix_ratio(value)

    def set_sinkhorn_backend(self, value: str) -> None:
        backend = self._validate_sinkhorn_backend(value)
        if backend != self.sinkhorn_backend:
            self._reset_sinkhorn_warm_start()
        self.sinkhorn_backend = backend

    def _use_torch_sinkhorn_backend(self) -> bool:
        return str(self.ot_solver) == "sinkhorn" and str(self.sinkhorn_backend) in {"torch", "triton"}

    def _reset_sinkhorn_warm_start(self) -> None:
        self._sinkhorn_warm_start_log_v = None

    def _prepare_sinkhorn_initial_log_v(
        self,
        *,
        batch_size: int,
        active_indices: torch.LongTensor | None = None,
    ) -> torch.Tensor | None:
        if (not self.sinkhorn_warm_start_enable) or (not self._use_torch_sinkhorn_backend()):
            return None
        cached = self._sinkhorn_warm_start_log_v
        if cached is None:
            return None
        expected_width = int(self.codebook_size)
        if cached.ndim != 2 or int(cached.shape[1]) != expected_width:
            return None
        if active_indices is None:
            if int(cached.shape[0]) != int(batch_size):
                return None
            return cached.to(device=self.device).clone()
        if active_indices.numel() <= 0:
            return None
        if int(torch.max(active_indices).item()) >= int(cached.shape[0]):
            return None
        gather_indices = active_indices.to(device=cached.device, dtype=torch.long)
        return cached.index_select(0, gather_indices).clone()

    def _store_sinkhorn_warm_start_log_v(
        self,
        log_v: torch.Tensor | None,
        *,
        used_ot: torch.Tensor | None = None,
        active_indices: torch.LongTensor | None = None,
        full_batch_size: int | None = None,
    ) -> None:
        if not self.sinkhorn_warm_start_enable:
            self._sinkhorn_warm_start_log_v = None
            return
        if log_v is None:
            return
        cached_log_v = log_v.detach().to(device=self.device)
        if used_ot is not None:
            used_mask = used_ot.detach().to(device=cached_log_v.device, dtype=torch.bool).reshape(-1)
            if int(used_mask.shape[0]) == int(cached_log_v.shape[0]):
                cached_log_v = torch.where(used_mask.unsqueeze(1), cached_log_v, torch.zeros_like(cached_log_v))
        if active_indices is None:
            self._sinkhorn_warm_start_log_v = cached_log_v.clone()
            return
        if full_batch_size is None:
            raise ValueError("full_batch_size must be provided when active_indices are used.")
        cache = self._sinkhorn_warm_start_log_v
        if (
            cache is None
            or cache.ndim != 2
            or int(cache.shape[0]) != int(full_batch_size)
            or int(cache.shape[1]) != int(self.codebook_size)
        ):
            cache = torch.zeros(
                (int(full_batch_size), int(self.codebook_size)),
                dtype=cached_log_v.dtype,
                device=cached_log_v.device,
            )
        else:
            cache = cache.to(device=cached_log_v.device, dtype=cached_log_v.dtype).clone()
        scatter_indices = active_indices.to(device=cache.device, dtype=torch.long)
        cache[scatter_indices] = cached_log_v
        self._sinkhorn_warm_start_log_v = cache

    def _mix_ot_sampling_probs(
        self,
        ot_probs: np.ndarray,
        original_probs: np.ndarray,
    ) -> np.ndarray:
        ratio = float(self.ot_original_mix_ratio)
        ot_arr = np.asarray(ot_probs, dtype=np.float64).reshape(-1)
        if ot_arr.size <= 0:
            raise ValueError("ot_probs must be non-empty.")
        if ratio <= 0.0:
            total = float(np.sum(ot_arr))
            if total <= 0.0 or not np.isfinite(total):
                return np.full((ot_arr.size,), 1.0 / float(ot_arr.size), dtype=np.float64)
            return (ot_arr / total).astype(np.float64)
        original_arr = np.asarray(original_probs, dtype=np.float64).reshape(-1)
        if original_arr.shape != ot_arr.shape:
            raise ValueError("original_probs must match ot_probs shape.")
        ot_arr = np.clip(ot_arr, 0.0, None)
        original_arr = np.clip(original_arr, 0.0, None)
        ot_total = float(np.sum(ot_arr))
        original_total = float(np.sum(original_arr))
        if ot_total <= 0.0 or not np.isfinite(ot_total):
            ot_arr = np.full((ot_arr.size,), 1.0 / float(ot_arr.size), dtype=np.float64)
        else:
            ot_arr = ot_arr / ot_total
        if original_total <= 0.0 or not np.isfinite(original_total):
            original_arr = np.full((original_arr.size,), 1.0 / float(original_arr.size), dtype=np.float64)
        else:
            original_arr = original_arr / original_total
        mixed = (1.0 - ratio) * ot_arr + ratio * original_arr
        mixed_total = float(np.sum(mixed))
        if mixed_total <= 0.0 or not np.isfinite(mixed_total):
            return np.full((ot_arr.size,), 1.0 / float(ot_arr.size), dtype=np.float64)
        return (mixed / mixed_total).astype(np.float64)

    def _mix_ot_sampling_probs_torch(
        self,
        ot_probs: torch.Tensor,
        original_probs: torch.Tensor,
    ) -> torch.Tensor:
        ratio = float(self.ot_original_mix_ratio)
        ot_arr = ot_probs.to(dtype=torch.float32)
        if ot_arr.numel() <= 0:
            raise ValueError("ot_probs must be non-empty.")
        original_arr = original_probs.to(device=ot_arr.device, dtype=ot_arr.dtype)
        ot_arr = ot_arr.clamp_min(0.0)
        original_arr = original_arr.clamp_min(0.0)
        ot_arr = ot_arr / ot_arr.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        if ratio <= 0.0:
            return ot_arr
        original_arr = original_arr / original_arr.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        mixed = (1.0 - ratio) * ot_arr + ratio * original_arr
        return mixed / mixed.sum(dim=-1, keepdim=True).clamp_min(1e-12)

    def _maybe_entropy_adapt_torch(self, probs: torch.Tensor) -> tuple[torch.Tensor, dict[str, Any]]:
        probs = probs.float()
        probs = probs / probs.sum()
        entropy_before = float(_torch_entropy(probs).item())
        entropy_max = float(math.log(float(probs.numel())))
        ratio_before = entropy_before / entropy_max if entropy_max > 0.0 else 1.0
        info = {
            "entropy_before": entropy_before,
            "entropy_after": entropy_before,
            "entropy_max": entropy_max,
            "entropy_adjusted": False,
            "entropy_adapt_mode": "disabled",
            "entropy_adapt_param": None,
        }
        if (not self.entropy_adapt_enable) or probs.numel() <= 1 or ratio_before >= self.entropy_adapt_min_ratio:
            return probs, info
        if self.entropy_adapt_mode == "exact":
            target_entropy = float(self.entropy_adapt_min_ratio * entropy_max)
            alpha = float((target_entropy - entropy_before) / max(entropy_max - entropy_before, 1e-12))
            alpha = float(min(max(alpha, 0.0), 1.0))
            flattened, gamma = _entropy_target_flatten(probs, alpha=alpha)
            entropy_after = float(_torch_entropy(flattened).item())
            info.update(
                {
                    "entropy_after": entropy_after,
                    "entropy_adjusted": True,
                    "entropy_adapt_mode": "exact",
                    "entropy_adapt_param": float(gamma.item()) if gamma.dim() == 0 else float(gamma.reshape(-1)[0].item()),
                }
            )
            return flattened, info
        logp = probs.clamp_min(1e-12).log()
        current = probs
        chosen_temp = None
        for temperature in self.entropy_adapt_fixed_temps[:2]:
            current = torch.softmax(logp / float(temperature), dim=-1)
            chosen_temp = float(temperature)
            if float(_torch_entropy(current).item()) / entropy_max >= self.entropy_adapt_min_ratio:
                break
        info.update(
            {
                "entropy_after": float(_torch_entropy(current).item()),
                "entropy_adjusted": True,
                "entropy_adapt_mode": "fixed",
                "entropy_adapt_param": chosen_temp,
            }
        )
        return current, info

    def _maybe_entropy_adapt(self, probs: torch.Tensor) -> tuple[np.ndarray, dict[str, Any]]:
        adapted_probs, info = self._maybe_entropy_adapt_torch(probs)
        return adapted_probs.detach().cpu().numpy().astype(np.float64), info

    def set_target_bits(self, message: int | Sequence[int] | np.ndarray) -> np.ndarray:
        self.disable_step_bit_resolver_mode()
        if isinstance(message, (int, np.integer)):
            bits = _int_to_bit_array(int(message), self.k_bits)
            self.full_message_bits = None
            self.target_bits = bits.astype(np.uint8)
            self.target_value = _bit_array_to_int(self.target_bits)
            return self.target_bits.copy()
        arr = _normalize_any_bit_sequence(message)
        if arr.size == self.k_bits:
            self.full_message_bits = None
            self.target_bits = arr.astype(np.uint8)
            self.target_value = _bit_array_to_int(self.target_bits)
            return self.target_bits.copy()
        if arr.size <= 0:
            raise ValueError("message bit length must be positive.")
        self.full_message_bits = arr.astype(np.uint8)
        self.target_bits = None
        self.target_value = None
        return self.full_message_bits.copy()

    def enable_step_bit_resolver_mode(
        self,
        step_bit_resolver_fn: Callable[[dict[str, Any]], Optional[Sequence[int] | np.ndarray]],
        feedback_observer_fn: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        if not callable(step_bit_resolver_fn):
            raise ValueError("step_bit_resolver_fn must be callable.")
        self.target_bits = None
        self.target_value = None
        self.full_message_bits = None
        self.step_bit_resolver_fn = step_bit_resolver_fn
        self.feedback_observer_fn = feedback_observer_fn

    def disable_step_bit_resolver_mode(self) -> None:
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
        self.resolver_call_count = 0
        self._reset_sinkhorn_warm_start()

    def _context_key_from_context(self, context: torch.LongTensor) -> tuple[int, ...]:
        if context.ndim != 2:
            context = context.view(context.shape[0], -1)
        if context.shape[0] <= 0:
            return tuple()
        return tuple(int(x) for x in context[0].detach().cpu().reshape(-1).tolist())

    def _consume_prefix_repeat_count(
        self,
        context: torch.LongTensor,
        prefix_occurrence_counts: dict[tuple[int, ...], int],
    ) -> int:
        context_key = self._context_key_from_context(context)
        prefix_repeat_count = int(prefix_occurrence_counts.get(context_key, 0))
        prefix_occurrence_counts[context_key] = prefix_repeat_count + 1
        return prefix_repeat_count

    def _should_skip_repeated_prefix(self, prefix_repeat_count: int) -> bool:
        return str(self.repeated_prefix_policy) == "skip" and int(prefix_repeat_count) > 0

    def _prefix_repeat_count_for_hash(self, prefix_repeat_count: int) -> int:
        if str(self.repeated_prefix_policy) == "rehash":
            return int(prefix_repeat_count)
        return 0

    def _compute_prefix_hash_from_context(self, context: torch.LongTensor, prefix_repeat_count: int = 0) -> int:
        if context.ndim != 2:
            context = context.view(context.shape[0], -1)
        hash_seed = torch.ones(context.shape[0], device=self.device, dtype=torch.long)
        hash_context = self.utils.accumulate_hash(hash_seed, context.to(self.device))
        effective_repeat_count = self._prefix_repeat_count_for_hash(prefix_repeat_count)
        if effective_repeat_count <= 0:
            return 0 if hash_context.numel() <= 0 else int(hash_context[0].item())
        repeat_col = torch.full(
            (context.shape[0], 1),
            int(effective_repeat_count),
            device=self.device,
            dtype=torch.long,
        )
        hash_context = self.utils.accumulate_hash(hash_context, repeat_col)
        return 0 if hash_context.numel() <= 0 else int(hash_context[0].item())

    def _select_routed_message_positions(self, prefix_hash: int, message_len: int) -> np.ndarray:
        if message_len <= 0:
            raise ValueError("message_len must be positive.")
        if message_len < self.k_bits:
            base = _splitmix64_scalar(int(prefix_hash) ^ self.routing_key)
            positions = [
                int(
                    _splitmix64_scalar(base ^ _splitmix64_scalar(slot + 0xD1B54A32D192ED03))
                    % int(message_len)
                )
                for slot in range(self.k_bits)
            ]
            return np.asarray(positions, dtype=np.int64)
        if message_len == self.k_bits:
            return np.arange(self.k_bits, dtype=np.int64)
        base = _splitmix64_scalar(int(prefix_hash) ^ self.routing_key)
        hashed_positions = np.asarray(
            [_splitmix64_scalar(base ^ _splitmix64_scalar(pos + 0x9E3779B9)) for pos in range(int(message_len))],
            dtype=np.uint64,
        )
        return np.argsort(hashed_positions, kind="mergesort")[: self.k_bits].astype(np.int64)

    def _build_step_resolver_info(self, prefix_hash: int, prefix_repeat_count: int = 0) -> dict[str, Any]:
        return {
            "prefix_hash": int(prefix_hash),
            "prefix_repeat_count": int(prefix_repeat_count),
            "resolver_call_index": int(self.resolver_call_count),
        }

    def _resolve_target_for_step(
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

    def _compute_candidate_bit_values_codebook_hash(
        self,
        prefix_hash: int,
        candidate_token_ids: torch.LongTensor,
    ) -> tuple[np.ndarray, np.ndarray]:
        token_ids = candidate_token_ids.detach().to(self.device).reshape(-1)
        current_hash = torch.full(token_ids.shape, int(prefix_hash), device=self.device, dtype=torch.long)
        key_col = torch.full(token_ids.shape, int(self.key_bits), device=self.device, dtype=torch.long)
        data = torch.stack((token_ids, key_col), dim=1)
        hashes = self.utils.accumulate_hash(current_hash, data).detach().cpu().numpy().astype(np.uint64)
        candidate_bit_values = np.bitwise_and(hashes, np.uint64(self.codebook_size - 1)).astype(np.int64)
        candidate_bits = self.codebook_bits[candidate_bit_values].astype(np.uint8)
        return candidate_bit_values.astype(np.int64), candidate_bits

    def _compute_candidate_bit_values(self, prefix_hash: int, candidate_token_ids: torch.LongTensor) -> tuple[np.ndarray, np.ndarray]:
        if self.token_bit_mapping == "full_vocab_partition_xor":
            raise ValueError("full_vocab_partition_xor is only implemented for UnbiasedMultiLayerChannel.")
        return self._compute_candidate_bit_values_codebook_hash(prefix_hash, candidate_token_ids)

    def _compute_hamming_cost(self, candidate_bits: np.ndarray) -> np.ndarray:
        xor = np.bitwise_xor(candidate_bits[:, None, :], self.codebook_bits[None, :, :])
        return np.sum(xor, axis=2, dtype=np.int64).astype(np.float64)

    def _compute_hamming_cost_from_values(self, candidate_bit_values: np.ndarray) -> np.ndarray:
        indices = np.asarray(candidate_bit_values, dtype=np.int64).reshape(-1)
        if np.any(indices < 0) or np.any(indices >= self.codebook_size):
            raise ValueError("candidate_bit_values exceed the configured codebook size.")
        return self.hamming_cost_lookup[indices].astype(np.float64)

    def _compute_target_mass(self) -> np.ndarray:
        return self.target_mass

    def _kernel_from_hamming_cost_torch(self, cost: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        if not torch.is_floating_point(cost):
            cost_indices = cost.to(device=self.device, dtype=torch.long)
            kernel_values = self._sinkhorn_cost_kernel_values_torch.to(device=cost.device, dtype=dtype)
            return kernel_values[cost_indices.clamp(min=0, max=int(self.k_bits))]
        return torch.exp(-cost.to(device=self.device, dtype=dtype) / float(self.sinkhorn_reg))

    def _compute_transport_plan_batch_torch_scaling(
        self,
        probs: torch.Tensor,
        cost: torch.Tensor,
        target_mass: torch.Tensor,
        target_values: torch.LongTensor,
        initial_log_v: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch_size, candidate_top_k = probs.shape
        working_dtype = torch.float32
        probs_work = probs.to(dtype=working_dtype).clamp_min(1e-30)
        probs_work = probs_work / probs_work.sum(dim=1, keepdim=True).clamp_min(1e-30)
        if target_mass.ndim == 1:
            target_mass_work = target_mass.to(device=probs.device, dtype=working_dtype).unsqueeze(0).expand(batch_size, -1)
        else:
            target_mass_work = target_mass.to(device=probs.device, dtype=working_dtype)
        target_mass_work = target_mass_work.clamp_min(1e-30)
        target_mass_work = target_mass_work / target_mass_work.sum(dim=1, keepdim=True).clamp_min(1e-30)
        target_values_work = target_values.to(device=probs.device, dtype=torch.long).reshape(batch_size)
        kernel = self._kernel_from_hamming_cost_torch(cost.to(device=probs.device), working_dtype)
        u = torch.ones_like(probs_work)
        if initial_log_v is not None:
            initial_log_v_work = initial_log_v.to(device=probs.device, dtype=working_dtype)
            if initial_log_v_work.shape == target_mass_work.shape:
                v = torch.exp(initial_log_v_work.clamp(min=-30.0, max=30.0)).clamp_min(1e-30)
            else:
                v = torch.ones_like(target_mass_work)
        else:
            v = torch.ones_like(target_mass_work)
        row_error = torch.full((batch_size,), float("inf"), device=probs.device, dtype=working_dtype)
        col_error = torch.full((batch_size,), float("inf"), device=probs.device, dtype=working_dtype)
        row_mass = probs_work
        col_mass = target_mass_work
        checked_constraints = False

        for iteration in range(int(self.sinkhorn_num_iters)):
            kernel_v = torch.bmm(kernel, v.unsqueeze(2)).squeeze(2)
            u = probs_work / kernel_v.clamp_min(1e-30)
            kernel_t_u = torch.bmm(kernel.transpose(1, 2), u.unsqueeze(2)).squeeze(2)
            v = target_mass_work / kernel_t_u.clamp_min(1e-30)
            if ((iteration + 1) % 10 != 0) and (iteration + 1 != int(self.sinkhorn_num_iters)):
                continue
            row_mass = u * torch.bmm(kernel, v.unsqueeze(2)).squeeze(2)
            col_mass = v * torch.bmm(kernel.transpose(1, 2), u.unsqueeze(2)).squeeze(2)
            row_error = torch.amax(torch.abs(row_mass - probs_work), dim=1)
            col_error = torch.amax(torch.abs(col_mass - target_mass_work), dim=1)
            checked_constraints = True
            if torch.all(torch.maximum(row_error, col_error) <= float(self.sinkhorn_stop_thr)):
                break

        if not checked_constraints:
            row_mass = u * torch.bmm(kernel, v.unsqueeze(2)).squeeze(2)
            col_mass = v * torch.bmm(kernel.transpose(1, 2), u.unsqueeze(2)).squeeze(2)
            row_error = torch.amax(torch.abs(row_mass - probs_work), dim=1)
            col_error = torch.amax(torch.abs(col_mass - target_mass_work), dim=1)

        gather_index = target_values_work.view(batch_size, 1, 1).expand(-1, candidate_top_k, 1)
        target_kernel_column = torch.gather(kernel, 2, gather_index).squeeze(2)
        target_v = torch.gather(v, 1, target_values_work.view(batch_size, 1)).squeeze(1)
        target_q = torch.gather(target_mass_work, 1, target_values_work.view(batch_size, 1)).squeeze(1)
        conditional = u * target_kernel_column * target_v.unsqueeze(1) / target_q.unsqueeze(1).clamp_min(1e-30)
        conditional = torch.nan_to_num(conditional, nan=0.0, posinf=0.0, neginf=0.0).clamp_min(0.0)
        conditional_sum = conditional.sum(dim=1, keepdim=True)
        conditional = conditional / conditional_sum.clamp_min(1e-30)
        used_ot = (
            torch.isfinite(row_error)
            & torch.isfinite(col_error)
            & (row_error <= float(self.sinkhorn_stop_thr))
            & (col_error <= float(self.sinkhorn_stop_thr))
            & torch.all(torch.isfinite(conditional), dim=1)
            & (conditional_sum.squeeze(1) > 0.0)
        )
        fallback_probs = probs_work.to(dtype=conditional.dtype)
        conditional = torch.where(used_ot.unsqueeze(1), conditional, fallback_probs)
        conditional = conditional / conditional.sum(dim=1, keepdim=True).clamp_min(1e-30)
        log_v = v.clamp_min(1e-30).log()
        return used_ot, conditional.to(dtype=torch.float32), log_v.detach().to(dtype=torch.float32)

    def _compute_transport_plan_batch_torch(
        self,
        probs: torch.Tensor,
        cost: torch.Tensor,
        target_mass: torch.Tensor,
        target_values: torch.LongTensor,
        initial_log_v: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.ot_solver != "sinkhorn":
            raise NotImplementedError("batched torch transport is only implemented for the sinkhorn solver.")
        if float(self.sinkhorn_reg) <= 0.0:
            raise ValueError("sinkhorn_reg must be positive.")
        if probs.ndim != 2:
            raise ValueError("probs must have shape [batch_size, candidate_top_k].")
        if cost.ndim != 3:
            raise ValueError("cost must have shape [batch_size, candidate_top_k, codebook_size].")
        batch_size, candidate_top_k = probs.shape
        if cost.shape[0] != batch_size or cost.shape[1] != candidate_top_k:
            raise ValueError("cost shape must match probs shape on the first two dimensions.")
        if probs.device.type != "cpu":
            if str(self.sinkhorn_backend) == "triton":
                try:
                    from .sinkhorn_triton import compute_transport_plan_batch_triton

                    triton_result = compute_transport_plan_batch_triton(
                        probs,
                        cost,
                        target_mass,
                        target_values,
                        reg=float(self.sinkhorn_reg),
                        num_iters=int(self.sinkhorn_num_iters),
                        stop_thr=float(self.sinkhorn_stop_thr),
                        initial_log_v=initial_log_v,
                    )
                    if triton_result is not None:
                        return triton_result
                except Exception as exc:
                    if not bool(self._sinkhorn_triton_warning_emitted):
                        warnings.warn(
                            f"OptimalTransport Triton Sinkhorn backend failed; falling back to torch backend: {exc!r}",
                            RuntimeWarning,
                        )
                        self._sinkhorn_triton_warning_emitted = True
            return self._compute_transport_plan_batch_torch_scaling(
                probs,
                cost,
                target_mass,
                target_values,
                initial_log_v=initial_log_v,
            )
        working_dtype = torch.float64 if probs.device.type == "cpu" else torch.float32
        probs_work = probs.to(dtype=working_dtype).clamp_min(1e-30)
        probs_work = probs_work / probs_work.sum(dim=1, keepdim=True).clamp_min(1e-30)
        if target_mass.ndim == 1:
            target_mass_work = target_mass.to(device=probs.device, dtype=working_dtype).unsqueeze(0).expand(batch_size, -1)
        else:
            target_mass_work = target_mass.to(device=probs.device, dtype=working_dtype)
        target_mass_work = target_mass_work.clamp_min(1e-30)
        target_mass_work = target_mass_work / target_mass_work.sum(dim=1, keepdim=True).clamp_min(1e-30)
        cost_work = cost.to(device=probs.device, dtype=working_dtype)
        target_values_work = target_values.to(device=probs.device, dtype=torch.long).reshape(batch_size)
        log_p = probs_work.log()
        log_q = target_mass_work.log()
        log_kernel = -cost_work / float(self.sinkhorn_reg)
        log_u = torch.zeros_like(log_p)
        if initial_log_v is not None:
            initial_log_v_work = initial_log_v.to(device=probs.device, dtype=working_dtype)
            if initial_log_v_work.shape != log_q.shape:
                raise ValueError("initial_log_v must match the broadcasted target_mass shape.")
            log_v = initial_log_v_work.clone()
        else:
            log_v = torch.zeros_like(log_q)
        row_error = torch.full((batch_size,), float("inf"), device=probs.device, dtype=working_dtype)
        col_error = torch.full((batch_size,), float("inf"), device=probs.device, dtype=working_dtype)
        log_gamma = log_kernel + log_u.unsqueeze(2) + log_v.unsqueeze(1)
        checked_constraints = False

        for iteration in range(int(self.sinkhorn_num_iters)):
            log_u = log_p - torch.logsumexp(log_kernel + log_v.unsqueeze(1), dim=2)
            log_v = log_q - torch.logsumexp(log_kernel + log_u.unsqueeze(2), dim=1)
            if ((iteration + 1) % 10 != 0) and (iteration + 1 != int(self.sinkhorn_num_iters)):
                continue
            log_gamma = log_kernel + log_u.unsqueeze(2) + log_v.unsqueeze(1)
            row_mass = torch.exp(torch.logsumexp(log_gamma, dim=2))
            col_mass = torch.exp(torch.logsumexp(log_gamma, dim=1))
            row_error = torch.amax(torch.abs(row_mass - probs_work), dim=1)
            col_error = torch.amax(torch.abs(col_mass - target_mass_work), dim=1)
            checked_constraints = True
            if torch.all(torch.maximum(row_error, col_error) <= float(self.sinkhorn_stop_thr)):
                break

        if not checked_constraints:
            log_gamma = log_kernel + log_u.unsqueeze(2) + log_v.unsqueeze(1)
            row_mass = torch.exp(torch.logsumexp(log_gamma, dim=2))
            col_mass = torch.exp(torch.logsumexp(log_gamma, dim=1))
            row_error = torch.amax(torch.abs(row_mass - probs_work), dim=1)
            col_error = torch.amax(torch.abs(col_mass - target_mass_work), dim=1)

        gather_index = target_values_work.view(batch_size, 1, 1).expand(-1, candidate_top_k, 1)
        log_target_column = torch.gather(log_gamma, 2, gather_index).squeeze(2)
        log_target_mass = torch.gather(log_q, 1, target_values_work.view(batch_size, 1)).squeeze(1)
        conditional = torch.softmax(log_target_column - log_target_mass.unsqueeze(1), dim=1)
        used_ot = (
            torch.isfinite(row_error)
            & torch.isfinite(col_error)
            & (row_error <= 1e-3)
            & (col_error <= 1e-3)
            & torch.all(torch.isfinite(conditional), dim=1)
        )
        fallback_probs = probs_work.to(dtype=conditional.dtype)
        conditional = torch.where(used_ot.unsqueeze(1), conditional, fallback_probs)
        conditional = conditional / conditional.sum(dim=1, keepdim=True).clamp_min(1e-30)
        return used_ot, conditional.to(dtype=torch.float32), log_v.detach().to(dtype=torch.float32)

    def _normalize_conditional_plan(
        self,
        gamma: np.ndarray,
        probs: np.ndarray,
        cost: np.ndarray,
        target_mass: np.ndarray,
        target_value: int,
    ) -> tuple[bool, np.ndarray]:
        gamma = np.asarray(gamma, dtype=np.float64)
        if gamma.shape != cost.shape or not np.all(np.isfinite(gamma)) or float(np.sum(gamma)) <= 0.0:
            return False, probs.astype(np.float64)
        row_error = float(np.max(np.abs(np.sum(gamma, axis=1) - probs)))
        col_error = float(np.max(np.abs(np.sum(gamma, axis=0) - target_mass)))
        if (not np.isfinite(row_error)) or (not np.isfinite(col_error)) or row_error > 1e-3 or col_error > 1e-3:
            return False, probs.astype(np.float64)
        conditional = gamma[:, int(target_value)] / float(target_mass[int(target_value)])
        conditional = np.clip(conditional, 0.0, None)
        total = float(np.sum(conditional))
        if total <= 0.0 or not np.isfinite(total):
            return False, probs.astype(np.float64)
        return True, (conditional / total).astype(np.float64)

    def _compute_transport_plan(self, probs: np.ndarray, cost: np.ndarray, target_mass: np.ndarray, target_value: int) -> tuple[bool, np.ndarray]:
        pot = _lazy_import_pot()
        try:
            if self.ot_solver == "exact":
                gamma = pot.emd(
                    probs.astype(np.float64),
                    target_mass.astype(np.float64),
                    cost.astype(np.float64),
                )
            else:
                gamma = pot.sinkhorn(
                    probs.astype(np.float64),
                    target_mass.astype(np.float64),
                    cost.astype(np.float64),
                    reg=float(self.sinkhorn_reg),
                    numItermax=int(self.sinkhorn_num_iters),
                    stopThr=float(self.sinkhorn_stop_thr),
                )
        except Exception:
            return False, probs.astype(np.float64)
        return self._normalize_conditional_plan(gamma, probs, cost, target_mass, target_value)

    def _finalize_previous_sample(self, input_ids: torch.LongTensor) -> None:
        if self._pending_step_metadata is None:
            return
        metadata = self._pending_step_metadata
        sampled_token_id = int(input_ids[0, -1].item())
        sampled_bits = None
        sampled_bit_value = None
        sampled_hamming = None
        try:
            candidate_position = metadata.candidate_token_ids.index(int(sampled_token_id))
        except ValueError:
            candidate_position = -1
        if candidate_position >= 0:
            sampled_bit_value = int(metadata.candidate_bit_values[candidate_position])
            sampled_bits = [int(x) for x in metadata.candidate_bits[candidate_position]]
            sampled_hamming = int(
                np.sum(
                    np.bitwise_xor(np.asarray(sampled_bits, dtype=np.uint8), np.asarray(metadata.target_bits, dtype=np.uint8)),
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
            "target_bits": [int(x) for x in metadata.target_bits],
            "target_value": int(metadata.target_value),
            "routed_message_positions": [int(x) for x in metadata.routed_message_positions],
            "sampled_token_id": int(sampled_token_id),
            "sampled_bit_value": None if sampled_bit_value is None else int(sampled_bit_value),
            "sampled_bits": None if sampled_bits is None else [int(x) for x in sampled_bits],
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
            "prob_square": float(self.prob_sq_sums[metadata.effective_step_index])
            if 0 <= metadata.effective_step_index < len(self.prob_sq_sums)
            else None,
        }
        self.runtime_debug.append(record)
        if self.feedback_observer_fn is not None:
            self.feedback_observer_fn(dict(record))
        self._pending_step_metadata = None

    def finalize_after_generation(self, encoded_ids: torch.LongTensor) -> None:
        if self._pending_step_metadata is not None and encoded_ids.ndim == 2 and encoded_ids.shape[1] > 0:
            self._finalize_previous_sample(encoded_ids)
        self.last_generation_result = {
            "target_bits": None if self.target_bits is None else self.target_bits.astype(int).tolist(),
            "target_value": None if self.target_value is None else int(self.target_value),
            "full_message_bits": None if self.full_message_bits is None else self.full_message_bits.astype(int).tolist(),
            "message_total_bits": None if self.full_message_bits is None else int(self.full_message_bits.size),
            "step_resolver_mode": bool(self.step_bit_resolver_fn is not None),
            "token_bit_mapping": str(self.token_bit_mapping),
            "observed_bit_values": [int(x) for x in self.observed_bit_values],
            "observed_bits": [[int(v) for v in bits] for bits in self.observed_bits],
            "runtime_debug": list(self.runtime_debug),
            "token_offset": int(self.token_offset),
            "ot_original_mix_ratio": float(self.ot_original_mix_ratio),
        }

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        batch_size, vocab_size = scores.shape
        if batch_size != 1:
            raise ValueError("OptimalTransportBaseLogitsProcessor currently supports batch_size=1 only.")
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
        if self.step_bit_resolver_fn is not None:
            self.resolver_call_count += 1
        top_k = min(max(int(self.candidate_top_k), 2), int(vocab_size))
        top_k_result = torch.topk(scores, k=top_k, dim=1)
        top_k_indices = top_k_result.indices
        top_k_probs = torch.softmax(top_k_result.values[0].float(), dim=-1)
        if self._use_torch_sinkhorn_backend():
            probs_t, entropy_info = self._maybe_entropy_adapt_torch(top_k_probs)
        else:
            probs, entropy_info = self._maybe_entropy_adapt(top_k_probs)
        candidate_bit_values, candidate_bits = self._compute_candidate_bit_values(prefix_hash, top_k_indices[0])
        cost = self._compute_hamming_cost_from_values(candidate_bit_values)
        target_mass = self._compute_target_mass()
        if self._use_torch_sinkhorn_backend():
            candidate_bit_values_t = torch.as_tensor(
                candidate_bit_values,
                dtype=torch.long,
                device=self.device,
            ).view(1, -1)
            target_value_t = torch.as_tensor(
                [int(step_target_value)],
                dtype=torch.long,
                device=self.device,
            )
            cost_t = self._hamming_cost_lookup_torch[candidate_bit_values_t].to(dtype=probs_t.dtype)
            initial_log_v_t = self._prepare_sinkhorn_initial_log_v(batch_size=1)
            used_ot_batch_t, sampling_probs_batch_t, log_v_batch_t = self._compute_transport_plan_batch_torch(
                probs_t.view(1, -1),
                cost_t,
                self._target_mass_torch,
                target_value_t,
                initial_log_v=initial_log_v_t,
            )
            self._store_sinkhorn_warm_start_log_v(log_v_batch_t, used_ot=used_ot_batch_t)
            sampling_probs_t = self._mix_ot_sampling_probs_torch(sampling_probs_batch_t, probs_t.view(1, -1))[0]
            used_ot = bool(used_ot_batch_t[0].item())
            probs = probs_t.detach().cpu().numpy().astype(np.float64)
            sampling_probs = sampling_probs_t.detach().cpu().numpy().astype(np.float64)
        else:
            used_ot, sampling_probs = self._compute_transport_plan(probs, cost, target_mass, int(step_target_value))
            sampling_probs = self._mix_ot_sampling_probs(sampling_probs, probs)
        if (not used_ot) and (not self.fallback_to_original):
            raise RuntimeError("OptimalTransport OT failed to converge and fallback is disabled.")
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
            target_mass_at_message=float(target_mass[int(step_target_value)]),
            used_ot=bool(used_ot),
            ot_solver=str(self.ot_solver),
            entropy_before=float(entropy_info["entropy_before"]),
            entropy_after=float(entropy_info["entropy_after"]),
            entropy_max=float(entropy_info["entropy_max"]),
            entropy_adjusted=bool(entropy_info["entropy_adjusted"]),
            entropy_adapt_mode=str(entropy_info["entropy_adapt_mode"]),
            entropy_adapt_param=entropy_info["entropy_adapt_param"],
            ot_original_mix_ratio=float(self.ot_original_mix_ratio),
        )
        candidate_log_probs = np.log(np.clip(sampling_probs, 1e-20, None))
        updated_scores = torch.full_like(scores, -1e12)
        updated_scores.scatter_(
            1,
            top_k_indices,
            torch.as_tensor(candidate_log_probs, dtype=scores.dtype, device=self.device).view(1, -1),
        )
        return updated_scores


class ClassicOptimalTransportChannel(BaseWatermark):
    def __init__(
        self,
        algorithm_config: str | OptimalTransportBaseConfig | None,
        transformers_config: TransformersConfig | None = None,
        *args,
        **kwargs,
    ) -> None:
        if transformers_config is None:
            raise ValueError("transformers_config must be provided.")
        if isinstance(algorithm_config, OptimalTransportBaseConfig):
            self.config = algorithm_config
        else:
            self.config = OptimalTransportBaseConfig(algorithm_config, transformers_config, *args, **kwargs)
        self.utils = PrefixHashUtils(self.config.device)
        self.logits_processor = OptimalTransportBaseLogitsProcessor(self.config, self.utils)
        self.last_generation_info: dict[str, Any] | None = None
        self.text_replay_detector = TextReplayDetector(self)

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


__all__ = ["ClassicOptimalTransportChannel", "OptimalTransportBaseConfig", "OptimalTransportBaseLogitsProcessor"]
