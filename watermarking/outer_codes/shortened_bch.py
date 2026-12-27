from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import tempfile
from typing import Any, Sequence

import numpy as np

from ..codecs.linear_osd import LinearOSDCodec, llr_from_flip_rate


def _lazy_import_galois():
    os.environ.setdefault("NUMBA_CACHE_DIR", str(Path(tempfile.gettempdir()) / "numba_cache_shortened_bch"))
    try:
        import galois  # type: ignore
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "Adaptive shortened BCH codecs require the `galois` package. Install it with `pip install galois`, "
            "or run them in an environment that already provides `galois`."
        ) from exc
    return galois


def _normalize_bits(bits: Sequence[int] | np.ndarray, *, name: str, expected_len: int | None = None) -> np.ndarray:
    arr = np.asarray(bits, dtype=np.int64).reshape(-1)
    if expected_len is not None and arr.size != int(expected_len):
        raise ValueError(f"{name} must have length {int(expected_len)}.")
    if arr.size <= 0:
        raise ValueError(f"{name} must be non-empty.")
    if np.any((arr != 0) & (arr != 1)):
        raise ValueError(f"{name} must contain only 0/1 values.")
    return arr.astype(np.uint8)


def _bit_array_to_int(bits: Sequence[int] | np.ndarray) -> int:
    arr = _normalize_bits(bits, name="bits")
    return int("".join(str(int(x)) for x in arr.tolist()), 2)


@dataclass
class _AdaptiveShortenedBCHSpec:
    payload_num_bits: int
    mother_codeword_bits: int
    mother_message_bits: int
    shortened_codeword_bits: int
    shortened_message_bits: int
    t: int
    d: int


class ShortenedBCHOSDCodec:
    """
    Adaptive shortened BCH outer-code codec.

    For a payload of width k', it scans mother BCH(n, k) families, shortens the
    excess information bits k - k', and then picks the shortened code whose
    resulting length stays close to 2x the payload while keeping the strongest
    distance among similarly sized options.
    """

    def __init__(
        self,
        carrier_bits: int,
        *,
        assumed_flip_rate: float = 0.38,
        llr_prior: float | None = None,
        osd_order: int = 2,
        max_candidate_patterns: int = 20000,
        max_codeword_bits: int = 255,
        target_length_multiplier: float = 2.0,
        max_length_multiplier: float = 4.0,
        fixed_mother_bch_codeword_bits: int | None = None,
        fixed_mother_bch_message_bits: int | None = None,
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
        self.max_candidate_patterns = int(max_candidate_patterns)
        self.max_codeword_bits = int(max_codeword_bits)
        if self.max_candidate_patterns <= 0:
            raise ValueError("max_candidate_patterns must be positive.")
        if self.max_codeword_bits <= 0:
            raise ValueError("max_codeword_bits must be positive.")
        self.target_length_multiplier = float(target_length_multiplier)
        self.max_length_multiplier = float(max_length_multiplier)
        if self.target_length_multiplier <= 1.0:
            raise ValueError("target_length_multiplier must be > 1.")
        if self.max_length_multiplier < self.target_length_multiplier:
            raise ValueError("max_length_multiplier must be >= target_length_multiplier.")
        self.fixed_mother_bch_codeword_bits = (
            None if fixed_mother_bch_codeword_bits is None else int(fixed_mother_bch_codeword_bits)
        )
        self.fixed_mother_bch_message_bits = (
            None if fixed_mother_bch_message_bits is None else int(fixed_mother_bch_message_bits)
        )
        if (self.fixed_mother_bch_codeword_bits is None) != (self.fixed_mother_bch_message_bits is None):
            raise ValueError("fixed_mother_bch_codeword_bits and fixed_mother_bch_message_bits must be provided together.")
        if self.fixed_mother_bch_codeword_bits is not None:
            if self.fixed_mother_bch_codeword_bits <= 0 or self.fixed_mother_bch_message_bits <= 0:
                raise ValueError("fixed mother BCH dimensions must be positive.")

        self._spec_cache: dict[int, _AdaptiveShortenedBCHSpec] = {}
        self._osd_codec_cache: dict[tuple[int, int, int], LinearOSDCodec] = {}

    def _candidate_mother_lengths(self) -> list[int]:
        lengths: list[int] = []
        m = 2
        while True:
            n = (1 << m) - 1
            if n > self.max_codeword_bits:
                break
            lengths.append(int(n))
            m += 1
        if not lengths:
            raise ValueError("max_codeword_bits is too small to define any natural BCH length.")
        return lengths

    def _select_spec(self, payload_num_bits: int) -> _AdaptiveShortenedBCHSpec:
        payload_width = int(payload_num_bits)
        if payload_width in self._spec_cache:
            return self._spec_cache[payload_width]

        galois = _lazy_import_galois()
        if self.fixed_mother_bch_codeword_bits is not None and self.fixed_mother_bch_message_bits is not None:
            bch = galois.BCH(int(self.fixed_mother_bch_codeword_bits), int(self.fixed_mother_bch_message_bits))
            if int(bch.k) < int(payload_width):
                raise ValueError(
                    f"fixed mother BCH({int(bch.n)},{int(bch.k)}) cannot carry payload {int(payload_width)}."
                )
            shortened_n = int(bch.n - (int(bch.k) - payload_width))
            if shortened_n <= payload_width or shortened_n > int(self.max_codeword_bits):
                raise ValueError(
                    f"fixed mother BCH({int(bch.n)},{int(bch.k)}) shortens to invalid length {int(shortened_n)} "
                    f"for payload {int(payload_width)}."
                )
            spec = _AdaptiveShortenedBCHSpec(
                payload_num_bits=payload_width,
                mother_codeword_bits=int(bch.n),
                mother_message_bits=int(bch.k),
                shortened_codeword_bits=int(shortened_n),
                shortened_message_bits=int(payload_width),
                t=int(bch.t),
                d=int(bch.d),
            )
            self._spec_cache[payload_width] = spec
            return spec

        target_length = float(payload_width) * float(self.target_length_multiplier)
        max_allowed_length = min(
            int(self.max_codeword_bits),
            max(int(payload_width) + 1, int(np.floor(float(payload_width) * float(self.max_length_multiplier)))),
        )

        candidate_specs: list[_AdaptiveShortenedBCHSpec] = []
        for mother_n in self._candidate_mother_lengths():
            if int(mother_n) <= int(payload_width):
                continue
            for mother_k in range(payload_width, int(mother_n)):
                try:
                    bch = galois.BCH(int(mother_n), int(mother_k))
                except ValueError:
                    continue
                shortened_n = int(mother_n - (int(bch.k) - payload_width))
                if shortened_n <= payload_width or shortened_n > max_allowed_length:
                    continue
                candidate_specs.append(
                    _AdaptiveShortenedBCHSpec(
                        payload_num_bits=payload_width,
                        mother_codeword_bits=int(bch.n),
                        mother_message_bits=int(bch.k),
                        shortened_codeword_bits=int(shortened_n),
                        shortened_message_bits=int(payload_width),
                        t=int(bch.t),
                        d=int(bch.d),
                    )
                )

        if not candidate_specs:
            for mother_n in self._candidate_mother_lengths():
                if int(mother_n) <= int(payload_width):
                    continue
                for mother_k in range(payload_width, int(mother_n)):
                    try:
                        bch = galois.BCH(int(mother_n), int(mother_k))
                    except ValueError:
                        continue
                    shortened_n = int(mother_n - (int(bch.k) - payload_width))
                    if shortened_n <= payload_width:
                        continue
                    candidate_specs.append(
                        _AdaptiveShortenedBCHSpec(
                            payload_num_bits=payload_width,
                            mother_codeword_bits=int(bch.n),
                            mother_message_bits=int(bch.k),
                            shortened_codeword_bits=int(shortened_n),
                            shortened_message_bits=int(payload_width),
                            t=int(bch.t),
                            d=int(bch.d),
                        )
                    )

        if not candidate_specs:
            raise ValueError(
                f"could not find a shortened BCH construction with mother length <= {self.max_codeword_bits} "
                f"and payload {payload_width}."
            )

        best_spec = min(
            candidate_specs,
            key=lambda spec: (
                abs(int(spec.shortened_codeword_bits) - target_length),
                -int(spec.d),
                int(spec.shortened_codeword_bits),
                int(spec.mother_codeword_bits),
                int(spec.mother_message_bits),
            ),
        )
        self._spec_cache[payload_width] = best_spec
        return best_spec

    def _get_osd_codec(self, spec: _AdaptiveShortenedBCHSpec) -> LinearOSDCodec:
        key = (
            int(spec.mother_codeword_bits),
            int(spec.mother_message_bits),
            int(spec.shortened_message_bits),
        )
        if key not in self._osd_codec_cache:
            self._osd_codec_cache[key] = LinearOSDCodec(
                carrier_bits=self.carrier_bits,
                assumed_flip_rate=self.assumed_flip_rate,
                llr_prior=self.llr_prior,
                osd_order=self.osd_order,
                max_candidate_patterns=self.max_candidate_patterns,
                outer_code_family="shortened_bch",
                mother_bch_codeword_bits=int(spec.mother_codeword_bits),
                mother_bch_message_bits=int(spec.mother_message_bits),
            )
        return self._osd_codec_cache[key]

    def encode_payload_bits(
        self,
        payload_bits: Sequence[int] | np.ndarray,
    ) -> dict[str, Any]:
        payload = _normalize_bits(payload_bits, name="payload_bits")
        spec = self._select_spec(int(payload.size))
        encoded = self._get_osd_codec(spec).encode_payload_bits(
            payload,
            total_message_bits=int(spec.shortened_codeword_bits),
        )
        encoded["selected_shortened_bch_n"] = int(spec.shortened_codeword_bits)
        encoded["selected_shortened_bch_k"] = int(spec.shortened_message_bits)
        encoded["selected_shortened_bch_t"] = int(spec.t)
        encoded["selected_shortened_bch_d"] = int(spec.d)
        encoded["selected_shortened_bch_mother_n"] = int(spec.mother_codeword_bits)
        encoded["selected_shortened_bch_mother_k"] = int(spec.mother_message_bits)
        return encoded

    def decode_observation_records(
        self,
        records: Sequence[dict[str, Any]],
        *,
        payload_num_bits: int,
        total_message_bits: int | None = None,
    ) -> dict[str, Any]:
        spec = self._select_spec(int(payload_num_bits))
        if total_message_bits is not None and int(total_message_bits) != int(spec.shortened_codeword_bits):
            raise ValueError(
                f"adaptive shortened BCH selected outer length {int(spec.shortened_codeword_bits)} for payload "
                f"{int(payload_num_bits)}, but total_message_bits={int(total_message_bits)} was provided."
            )
        result = self._get_osd_codec(spec).decode_observation_records(
            records,
            total_message_bits=int(spec.shortened_codeword_bits),
            payload_num_bits=int(payload_num_bits),
        )
        result["selected_shortened_bch_n"] = int(spec.shortened_codeword_bits)
        result["selected_shortened_bch_k"] = int(spec.shortened_message_bits)
        result["selected_shortened_bch_t"] = int(spec.t)
        result["selected_shortened_bch_d"] = int(spec.d)
        result["selected_shortened_bch_mother_n"] = int(spec.mother_codeword_bits)
        result["selected_shortened_bch_mother_k"] = int(spec.mother_message_bits)
        return result

    def decode_from_generation_info(
        self,
        generation_info: dict[str, Any] | None,
        *,
        payload_num_bits: int,
        total_message_bits: int | None = None,
    ) -> dict[str, Any]:
        if generation_info is None:
            raise ValueError("generation_info is required.")
        channel_result = generation_info.get("channel_result")
        if channel_result is None:
            raise ValueError("generation_info does not contain channel_result.")
        runtime_debug = channel_result.get("runtime_debug", [])
        return self.decode_observation_records(
            runtime_debug,
            payload_num_bits=int(payload_num_bits),
            total_message_bits=total_message_bits,
        )

    def decode_detection_result(
        self,
        detection_result: dict[str, Any] | None,
        *,
        payload_num_bits: int,
        total_message_bits: int | None = None,
    ) -> dict[str, Any]:
        if detection_result is None:
            raise ValueError("detection_result is required.")
        records = detection_result.get("observed_records")
        if records is None:
            records = detection_result.get("runtime_debug", [])
        return self.decode_observation_records(
            records,
            payload_num_bits=int(payload_num_bits),
            total_message_bits=total_message_bits,
        )


__all__ = ["ShortenedBCHOSDCodec"]
