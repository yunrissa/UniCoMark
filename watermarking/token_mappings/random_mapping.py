from __future__ import annotations

from pathlib import Path
import json

import numpy as np


def _int_to_bit_array(value: int, width: int) -> np.ndarray:
    width_int = int(width)
    integer = int(value)
    if width_int <= 0:
        raise ValueError("width must be positive.")
    if integer < 0 or integer >= (1 << width_int):
        raise ValueError(f"value must be in [0, {1 << width_int}).")
    return np.fromiter((int(ch) for ch in format(integer, f"0{width_int}b")), dtype=np.uint8)


def _splitmix64_scalar(value: int) -> int:
    x = int(value) & ((1 << 64) - 1)
    x = (x + 0x9E3779B97F4A7C15) & ((1 << 64) - 1)
    z = x
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & ((1 << 64) - 1)
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & ((1 << 64) - 1)
    z = z ^ (z >> 31)
    return int(z & ((1 << 64) - 1))


class TokenBitMapping:
    def __init__(
        self,
        *,
        vocab_size: int,
        k_bits: int,
        mapping_mode: str = "random",
        mapping_seed: int = 0,
        mapping_path: str = "",
    ) -> None:
        self.vocab_size = int(vocab_size)
        self.k_bits = int(k_bits)
        self.mapping_mode = str(mapping_mode).lower()
        self.mapping_seed = int(mapping_seed)
        self.mapping_path = str(mapping_path).strip()
        if self.vocab_size <= 0:
            raise ValueError("vocab_size must be positive.")
        if self.k_bits <= 0:
            raise ValueError("k_bits must be positive.")
        self.codebook_size = 1 << self.k_bits
        values = self._build_mapping_values()
        if values.shape != (self.vocab_size,):
            raise ValueError("token mapping must contain one codeword per vocab entry.")
        if np.any(values < 0) or np.any(values >= self.codebook_size):
            raise ValueError("token mapping values exceed the configured bit width.")
        self.token_bit_values = values.astype(np.int64)
        self.token_bits = np.asarray(
            [_int_to_bit_array(int(value), self.k_bits) for value in self.token_bit_values.tolist()],
            dtype=np.uint8,
        )

    def _build_mapping_values(self) -> np.ndarray:
        if self.mapping_mode == "random":
            values = np.zeros((self.vocab_size,), dtype=np.int64)
            for token_id in range(self.vocab_size):
                hashed = _splitmix64_scalar(
                    int(self.mapping_seed) ^ _splitmix64_scalar(int(token_id) + 0x517CC1B727220A95)
                )
                values[token_id] = int(hashed & (self.codebook_size - 1))
            return values
        if self.mapping_mode == "file":
            if not self.mapping_path:
                raise ValueError("token_mapping_path is required when mapping_mode='file'.")
            return self._load_mapping_values(Path(self.mapping_path))
        raise ValueError("token_mapping_mode must be 'random' or 'file'.")

    def _load_mapping_values(self, path: Path) -> np.ndarray:
        suffix = path.suffix.lower()
        if suffix == ".npy":
            values = np.load(path)
        elif suffix == ".json":
            payload = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(payload, dict):
                raw_values = payload.get("token_bit_values")
            else:
                raw_values = payload
            if raw_values is None:
                raise ValueError("mapping json must be a list or contain 'token_bit_values'.")
            values = np.asarray(raw_values, dtype=np.int64)
        else:
            raise ValueError("unsupported mapping file format; use .npy or .json.")
        values = np.asarray(values, dtype=np.int64).reshape(-1)
        if values.size != self.vocab_size:
            raise ValueError(
                f"mapping size mismatch: expected {self.vocab_size} entries, got {int(values.size)}."
            )
        return values.astype(np.int64)


__all__ = ["TokenBitMapping"]
