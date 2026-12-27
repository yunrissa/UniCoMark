from __future__ import annotations

from typing import Any, Sequence

import numpy as np


def _normalize_bit_sequence(bits: Sequence[int] | np.ndarray, width: int) -> np.ndarray:
    arr = np.asarray(bits, dtype=np.int64).reshape(-1)
    if arr.size != int(width):
        raise ValueError(f"bit sequence must have length {int(width)}.")
    if np.any((arr != 0) & (arr != 1)):
        raise ValueError("bit sequence must contain only 0/1 values.")
    return arr.astype(np.uint8)


def _bit_array_to_int(bits: Sequence[int] | np.ndarray) -> int:
    arr = np.asarray(bits, dtype=np.int64).reshape(-1)
    if arr.size <= 0:
        raise ValueError("bits must be non-empty.")
    if np.any((arr != 0) & (arr != 1)):
        raise ValueError("bits must contain only 0/1 values.")
    return int("".join(str(int(x)) for x in arr.tolist()), 2)


class MajorityCodec:
    def __init__(self, carrier_bits: int) -> None:
        self.carrier_bits = int(carrier_bits)
        if self.carrier_bits <= 0:
            raise ValueError("carrier_bits must be positive.")

    def decode_runtime_debug(
        self,
        runtime_debug: Sequence[dict[str, Any]],
        *,
        total_message_bits: int,
    ) -> dict[str, Any]:
        return self.decode_observation_records(runtime_debug, total_message_bits=total_message_bits)

    def decode_observation_records(
        self,
        records: Sequence[dict[str, Any]],
        *,
        total_message_bits: int,
    ) -> dict[str, Any]:
        width = int(total_message_bits)
        if width <= 0:
            raise ValueError("total_message_bits must be positive.")

        has_routing = self._runtime_debug_has_routing(records)
        if has_routing:
            return self._decode_routed(records, total_message_bits=width)
        return self._decode_fixed(records, width=width)

    def decode_from_generation_info(
        self,
        generation_info: dict[str, Any] | None,
        *,
        total_message_bits: int,
    ) -> dict[str, Any]:
        if generation_info is None:
            raise ValueError("generation_info is required.")
        channel_result = generation_info.get("channel_result")
        if channel_result is None:
            raise ValueError("generation_info does not contain channel_result.")
        runtime_debug = channel_result.get("runtime_debug", [])
        return self.decode_observation_records(runtime_debug, total_message_bits=total_message_bits)

    def decode_detection_result(
        self,
        detection_result: dict[str, Any] | None,
        *,
        total_message_bits: int | None = None,
    ) -> dict[str, Any]:
        if detection_result is None:
            raise ValueError("detection_result is required.")
        records = detection_result.get("observed_records")
        if records is None:
            records = detection_result.get("runtime_debug", [])
        width = int(total_message_bits) if total_message_bits is not None else int(
            detection_result.get("message_total_bits", 0)
        )
        if width <= 0:
            raise ValueError("total_message_bits is required when detection_result does not provide it.")
        return self.decode_observation_records(records, total_message_bits=width)

    def _decode_fixed(self, runtime_debug: Sequence[dict[str, Any]], *, width: int) -> dict[str, Any]:
        observed = []
        for record in runtime_debug:
            sampled_bits = record.get("sampled_bits")
            if isinstance(sampled_bits, list) and len(sampled_bits) == width:
                observed.append(_normalize_bit_sequence(sampled_bits, width))

        if not observed:
            return {
                "decoded_bits": [0 for _ in range(width)],
                "decoded_value": 0,
                "ones_per_bit": [0 for _ in range(width)],
                "zeros_per_bit": [0 for _ in range(width)],
                "votes_per_bit": [0 for _ in range(width)],
                "num_observations": 0,
                "message_total_bits": int(width),
                "routing_enabled": False,
            }

        obs = np.asarray(observed, dtype=np.uint8)
        ones = np.sum(obs, axis=0, dtype=np.int64)
        zeros = obs.shape[0] - ones
        decoded_bits = (ones > zeros).astype(np.uint8)
        return {
            "decoded_bits": decoded_bits.astype(int).tolist(),
            "decoded_value": _bit_array_to_int(decoded_bits),
            "ones_per_bit": ones.astype(int).tolist(),
            "zeros_per_bit": zeros.astype(int).tolist(),
            "votes_per_bit": (ones + zeros).astype(int).tolist(),
            "num_observations": int(obs.shape[0]),
            "message_total_bits": int(width),
            "routing_enabled": False,
        }

    def _decode_routed(self, runtime_debug: Sequence[dict[str, Any]], *, total_message_bits: int) -> dict[str, Any]:
        width = int(total_message_bits)
        ones = np.zeros((width,), dtype=np.int64)
        zeros = np.zeros((width,), dtype=np.int64)
        num_observations = 0

        for record in runtime_debug:
            sampled_bits = record.get("sampled_bits")
            routed_positions = record.get("routed_message_positions")
            if not isinstance(sampled_bits, list) or not isinstance(routed_positions, list):
                continue
            if len(sampled_bits) != len(routed_positions):
                continue
            num_observations += 1
            for pos, bit in zip(routed_positions, sampled_bits):
                index = int(pos)
                if index < 0 or index >= width:
                    continue
                if int(bit) == 1:
                    ones[index] += 1
                else:
                    zeros[index] += 1

        decoded_bits = (ones > zeros).astype(np.uint8)
        return {
            "decoded_bits": decoded_bits.astype(int).tolist(),
            "decoded_value": None,
            "ones_per_bit": ones.astype(int).tolist(),
            "zeros_per_bit": zeros.astype(int).tolist(),
            "votes_per_bit": (ones + zeros).astype(int).tolist(),
            "num_observations": int(num_observations),
            "message_total_bits": int(width),
            "routing_enabled": True,
        }

    def _runtime_debug_has_routing(self, runtime_debug: Sequence[dict[str, Any]]) -> bool:
        for record in runtime_debug:
            routed_positions = record.get("routed_message_positions")
            sampled_bits = record.get("sampled_bits")
            if not isinstance(routed_positions, list) or not isinstance(sampled_bits, list):
                continue
            if len(routed_positions) == 0:
                continue
            if len(routed_positions) != len(sampled_bits):
                continue
            return True
        return False


__all__ = ["MajorityCodec"]
