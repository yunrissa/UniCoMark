from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from ..codecs.linear_osd import LinearOSDCodec, llr_from_flip_rate


class GeneralLinearCodeOSDCodec:
    """
    Adaptive random linear outer-code construction.

    It keeps the payload width unchanged as the outer message width and selects
    the shortest candidate codeword length that is strictly larger than the
    payload width. Encoding/decoding is then delegated to the existing random
    systematic OSD codec.
    """

    def __init__(
        self,
        carrier_bits: int,
        *,
        assumed_flip_rate: float = 0.38,
        llr_prior: float | None = None,
        osd_order: int = 2,
        max_candidate_patterns: int = 20000,
        osd_order2_basis_size: int | None = None,
        code_seed: int = 20260321,
        parity_density: float = 0.5,
        max_codeword_bits: int = 255,
        target_length_multiplier: float = 2.0,
        max_length_multiplier: float = 4.0,
    ) -> None:
        self.carrier_bits = int(carrier_bits)
        if self.carrier_bits <= 0:
            raise ValueError("carrier_bits must be positive.")
        self.assumed_flip_rate = float(assumed_flip_rate)
        if not (0.0 < self.assumed_flip_rate < 0.5):
            raise ValueError("assumed_flip_rate must be in (0, 0.5).")
        self.llr_prior = llr_from_flip_rate(self.assumed_flip_rate) if llr_prior is None else float(llr_prior)
        if self.llr_prior <= 0.0:
            raise ValueError("llr_prior must be positive.")
        self.osd_order = max(0, int(osd_order))
        self.osd_order2_basis_size = None if osd_order2_basis_size is None else int(osd_order2_basis_size)
        if self.osd_order2_basis_size is not None and self.osd_order2_basis_size <= 0:
            self.osd_order2_basis_size = None
        self.max_candidate_patterns = int(max_candidate_patterns)
        if self.max_candidate_patterns <= 0:
            raise ValueError("max_candidate_patterns must be positive.")
        self.code_seed = int(code_seed)
        self.parity_density = float(parity_density)
        self.max_codeword_bits = int(max_codeword_bits)
        if self.max_codeword_bits <= 0:
            raise ValueError("max_codeword_bits must be positive.")
        self.target_length_multiplier = float(target_length_multiplier)
        self.max_length_multiplier = float(max_length_multiplier)
        if self.target_length_multiplier <= 1.0:
            raise ValueError("target_length_multiplier must be > 1.")
        if self.max_length_multiplier < self.target_length_multiplier:
            raise ValueError("max_length_multiplier must be >= target_length_multiplier.")

        self._codec_cache: dict[int, LinearOSDCodec] = {}
        self._codeword_length_cache: dict[int, int] = {}

    def _candidate_codeword_lengths(self) -> list[int]:
        lengths = sorted(
            {
                int((1 << m) - 1)
                for m in range(2, 16)
                if int((1 << m) - 1) <= self.max_codeword_bits
            }
            | {
                int(1 << m)
                for m in range(1, 16)
                if int(1 << m) <= self.max_codeword_bits
            }
        )
        if not lengths:
            raise ValueError("max_codeword_bits is too small to define any candidate random-linear length.")
        return lengths

    def _select_codeword_bits(self, payload_num_bits: int) -> int:
        payload_width = int(payload_num_bits)
        if payload_width in self._codeword_length_cache:
            return int(self._codeword_length_cache[payload_width])
        target_bits = max(int(payload_width) + 1, int(round(float(payload_width) * float(self.target_length_multiplier))))
        max_allowed_bits = min(
            int(self.max_codeword_bits),
            max(int(payload_width) + 1, int(np.floor(float(payload_width) * float(self.max_length_multiplier)))),
        )
        selected_bits = min(max(target_bits, int(payload_width) + 1), int(max_allowed_bits))
        self._codeword_length_cache[payload_width] = int(selected_bits)
        return int(selected_bits)

    def _get_codec(self, *, payload_num_bits: int) -> tuple[LinearOSDCodec, int]:
        payload_width = int(payload_num_bits)
        codeword_width = self._select_codeword_bits(payload_width)
        if codeword_width not in self._codec_cache:
            self._codec_cache[codeword_width] = LinearOSDCodec(
                carrier_bits=self.carrier_bits,
                assumed_flip_rate=self.assumed_flip_rate,
                llr_prior=self.llr_prior,
                osd_order=self.osd_order,
                max_candidate_patterns=self.max_candidate_patterns,
                osd_order2_basis_size=self.osd_order2_basis_size,
                code_seed=self.code_seed,
                parity_density=self.parity_density,
                outer_code_family="random_systematic",
            )
        return self._codec_cache[codeword_width], codeword_width

    def encode_payload_bits(
        self,
        payload_bits: Sequence[int],
    ) -> dict[str, Any]:
        codec, codeword_width = self._get_codec(payload_num_bits=len(payload_bits))
        encoded = codec.encode_payload_bits(payload_bits, total_message_bits=int(codeword_width))
        encoded["outer_code_variant"] = "general_linear_osd"
        encoded["selected_codeword_bits"] = int(codeword_width)
        return encoded

    def decode_observation_records(
        self,
        records: Sequence[dict[str, Any]],
        *,
        payload_num_bits: int,
        total_message_bits: int | None = None,
    ) -> dict[str, Any]:
        codec, codeword_width = self._get_codec(payload_num_bits=int(payload_num_bits))
        if total_message_bits is not None and int(total_message_bits) != int(codeword_width):
            raise ValueError(
                f"adaptive random-linear outer-code selected outer length {int(codeword_width)} "
                f"for payload {int(payload_num_bits)}, but total_message_bits={int(total_message_bits)} was provided."
            )
        result = codec.decode_observation_records(
            records,
            total_message_bits=int(codeword_width),
            payload_num_bits=int(payload_num_bits),
        )
        result["outer_code_variant"] = "general_linear_osd"
        result["selected_codeword_bits"] = int(codeword_width)
        return result

    def decode_from_generation_info(
        self,
        generation_info: dict[str, Any] | None,
        *,
        payload_num_bits: int,
        total_message_bits: int | None = None,
    ) -> dict[str, Any]:
        codec, codeword_width = self._get_codec(payload_num_bits=int(payload_num_bits))
        if total_message_bits is not None and int(total_message_bits) != int(codeword_width):
            raise ValueError(
                f"adaptive random-linear outer-code selected outer length {int(codeword_width)} "
                f"for payload {int(payload_num_bits)}, but total_message_bits={int(total_message_bits)} was provided."
            )
        result = codec.decode_from_generation_info(
            generation_info,
            total_message_bits=int(codeword_width),
            payload_num_bits=int(payload_num_bits),
        )
        result["outer_code_variant"] = "general_linear_osd"
        result["selected_codeword_bits"] = int(codeword_width)
        return result

    def decode_detection_result(
        self,
        detection_result: dict[str, Any] | None,
        *,
        payload_num_bits: int,
        total_message_bits: int | None = None,
    ) -> dict[str, Any]:
        codec, codeword_width = self._get_codec(payload_num_bits=int(payload_num_bits))
        if total_message_bits is not None and int(total_message_bits) != int(codeword_width):
            raise ValueError(
                f"adaptive random-linear outer-code selected outer length {int(codeword_width)} "
                f"for payload {int(payload_num_bits)}, but total_message_bits={int(total_message_bits)} was provided."
            )
        result = codec.decode_detection_result(
            detection_result,
            total_message_bits=int(codeword_width),
            payload_num_bits=int(payload_num_bits),
        )
        result["outer_code_variant"] = "general_linear_osd"
        result["selected_codeword_bits"] = int(codeword_width)
        return result


__all__ = ["GeneralLinearCodeOSDCodec"]
