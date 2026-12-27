from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
import os
from pathlib import Path
import tempfile
import time
from typing import Any, Sequence

import numpy as np

from .majority import MajorityCodec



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


def llr_from_flip_rate(flip_rate: float) -> float:
    p = float(np.clip(float(flip_rate), 1e-4, 0.49))
    return float(np.log1p(-p) - np.log(p))


def _lazy_import_galois():
    os.environ.setdefault("NUMBA_CACHE_DIR", str(Path(tempfile.gettempdir()) / "numba_cache_linear_osd"))
    try:
        import galois  # type: ignore
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "BCH outer codes require the `galois` package. Install it with `pip install galois`, "
            "or run this codec in an environment that already provides `galois`."
        ) from exc
    return galois


def _gf2_row_vector_times_matrix(vector: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    vec = np.asarray(vector, dtype=np.uint8).reshape(-1)
    mat = np.asarray(matrix, dtype=np.uint8)
    if mat.ndim != 2 or mat.shape[0] != vec.size:
        raise ValueError("GF(2) vector-matrix shape mismatch.")
    return ((vec.astype(np.int64) @ mat.astype(np.int64)) & 1).astype(np.uint8)


def _stable_reliability_order_desc(llr: np.ndarray) -> np.ndarray:
    arr = np.asarray(llr, dtype=np.float64).reshape(-1)
    return np.lexsort((np.arange(arr.size, dtype=np.int64), -np.abs(arr))).astype(np.int64)


def _score_codeword_from_llr(codeword_bits: np.ndarray, llr: np.ndarray) -> float:
    signs = 1.0 - 2.0 * np.asarray(codeword_bits, dtype=np.float64)
    return float(np.dot(signs, np.asarray(llr, dtype=np.float64)))


def _candidate_pattern_count(k_bits: int, osd_order: int, osd_order2_basis_size: int | None = None) -> int:
    total = 1
    if int(osd_order) >= 1:
        total += int(k_bits)
    restricted_width = int(k_bits)
    if osd_order2_basis_size is not None and int(osd_order2_basis_size) > 0:
        restricted_width = min(int(k_bits), int(osd_order2_basis_size))
    for weight in range(2, int(osd_order) + 1):
        total += int(math_comb(int(restricted_width), int(weight)))
    return int(total)


def math_comb(n: int, r: int) -> int:
    if r < 0 or r > n:
        return 0
    r = min(r, n - r)
    if r == 0:
        return 1
    numer = 1
    denom = 1
    for i in range(1, r + 1):
        numer *= n - (r - i)
        denom *= i
    return int(numer // denom)


def _systematize_generator_matrix(generator: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    work = np.asarray(generator, dtype=np.uint8).copy()
    if work.ndim != 2:
        raise ValueError("generator must be a rank-2 matrix.")
    num_rows, num_cols = work.shape
    if num_rows <= 0 or num_cols <= num_rows:
        raise ValueError("generator must have shape (k, n) with n > k > 0.")

    col_order = np.arange(num_cols, dtype=np.int64)
    pivot_row = 0
    for target_col in range(num_rows):
        pivot_col = None
        pivot_source_row = None
        for candidate_col in range(target_col, num_cols):
            one_rows = np.flatnonzero(work[pivot_row:, candidate_col])
            if one_rows.size <= 0:
                continue
            pivot_col = int(candidate_col)
            pivot_source_row = int(pivot_row + one_rows[0])
            break
        if pivot_col is None or pivot_source_row is None:
            raise RuntimeError("failed to find a full-rank systematic form for the generator matrix.")

        if pivot_col != target_col:
            work[:, [target_col, pivot_col]] = work[:, [pivot_col, target_col]]
            col_order[[target_col, pivot_col]] = col_order[[pivot_col, target_col]]

        if pivot_source_row != pivot_row:
            work[[pivot_row, pivot_source_row], :] = work[[pivot_source_row, pivot_row], :]

        for row in range(num_rows):
            if row != pivot_row and int(work[row, target_col]) == 1:
                work[row, :] ^= work[pivot_row, :]

        pivot_row += 1

    if not np.array_equal(work[:, :num_rows], np.eye(num_rows, dtype=np.uint8)):
        raise RuntimeError("failed to reduce generator to systematic form.")

    return work.astype(np.uint8), col_order.astype(np.int64)


@dataclass
class _GeneratorMatrixLinearCode:
    codeword_bits: int
    message_bits: int

    def __post_init__(self) -> None:
        self.codeword_bits = int(self.codeword_bits)
        self.message_bits = int(self.message_bits)
        if self.message_bits <= 0:
            raise ValueError("message_bits must be positive.")
        if self.codeword_bits <= self.message_bits:
            raise ValueError("codeword_bits must be larger than message_bits for the OSD outer code.")
        self.generator = self._build_generator()

    def _build_generator(self) -> np.ndarray:
        raise NotImplementedError

    def metadata(self) -> dict[str, Any]:
        return {}

    def encode_bits(self, message_bits: Sequence[int] | np.ndarray) -> np.ndarray:
        msg = _normalize_bits(message_bits, name="message_bits", expected_len=self.message_bits)
        return _gf2_row_vector_times_matrix(msg, self.generator)

    def _systematize_by_reliability(self, llr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        order = _stable_reliability_order_desc(llr)
        work = self.generator[:, order].copy()
        transform = np.eye(self.message_bits, dtype=np.uint8)
        col_order = np.arange(self.codeword_bits, dtype=np.int64)

        pivot_row = 0
        for target_col in range(self.message_bits):
            pivot_col = None
            pivot_source_row = None
            for candidate_col in range(target_col, self.codeword_bits):
                one_rows = np.flatnonzero(work[pivot_row:, candidate_col])
                if one_rows.size <= 0:
                    continue
                pivot_col = int(candidate_col)
                pivot_source_row = int(pivot_row + one_rows[0])
                break
            if pivot_col is None or pivot_source_row is None:
                raise RuntimeError("failed to find a full-rank information set for OSD.")

            if pivot_col != target_col:
                work[:, [target_col, pivot_col]] = work[:, [pivot_col, target_col]]
                col_order[[target_col, pivot_col]] = col_order[[pivot_col, target_col]]

            if pivot_source_row != pivot_row:
                work[[pivot_row, pivot_source_row], :] = work[[pivot_source_row, pivot_row], :]
                transform[[pivot_row, pivot_source_row], :] = transform[[pivot_source_row, pivot_row], :]

            for row in range(self.message_bits):
                if row != pivot_row and int(work[row, target_col]) == 1:
                    work[row, :] ^= work[pivot_row, :]
                    transform[row, :] ^= transform[pivot_row, :]

            pivot_row += 1

        systematic_left = work[:, : self.message_bits]
        if not np.array_equal(systematic_left, np.eye(self.message_bits, dtype=np.uint8)):
            raise RuntimeError("failed to reduce the generator matrix to systematic form.")

        final_permutation = order[col_order]
        return work.astype(np.uint8), transform.astype(np.uint8), final_permutation.astype(np.int64)

    def decode_from_llr(
        self,
        llr: Sequence[float] | np.ndarray,
        *,
        osd_order: int,
        max_candidate_patterns: int,
        osd_order2_basis_size: int | None = None,
    ) -> dict[str, Any]:
        llr_arr = np.asarray(llr, dtype=np.float64).reshape(-1)
        if llr_arr.size != self.codeword_bits:
            raise ValueError(f"llr must have length {int(self.codeword_bits)}.")

        osd_order_int = max(0, int(osd_order))
        restricted_width = int(self.message_bits)
        if osd_order2_basis_size is not None and int(osd_order2_basis_size) > 0:
            restricted_width = min(int(self.message_bits), int(osd_order2_basis_size))
        candidate_count = _candidate_pattern_count(
            self.message_bits,
            osd_order_int,
            osd_order2_basis_size=restricted_width if restricted_width < int(self.message_bits) else None,
        )
        if candidate_count > int(max_candidate_patterns):
            raise ValueError(
                f"OSD candidate count {candidate_count} exceeds max_candidate_patterns={int(max_candidate_patterns)}. "
                "Lower osd_order or raise the cap."
            )

        systematic_generator, transform, permutation = self._systematize_by_reliability(llr_arr)
        permuted_llr = llr_arr[permutation]
        hard_bits = (permuted_llr < 0.0).astype(np.uint8)
        base_info = hard_bits[: self.message_bits].copy()

        best_info = base_info.copy()
        base_codeword_perm = _gf2_row_vector_times_matrix(best_info, systematic_generator)
        best_codeword_perm = base_codeword_perm.copy()
        base_score = _score_codeword_from_llr(base_codeword_perm, permuted_llr)
        best_score = float(base_score)
        best_positions: tuple[int, ...] = ()

        if osd_order_int >= 1:
            for position in range(int(self.message_bits)):
                candidate_codeword_perm = base_codeword_perm ^ systematic_generator[int(position)]
                candidate_score = _score_codeword_from_llr(candidate_codeword_perm, permuted_llr)
                if candidate_score > best_score:
                    best_score = float(candidate_score)
                    best_positions = (int(position),)

            base_sign = 1.0 - 2.0 * base_codeword_perm.astype(np.float64)
            flip_score_delta = -2.0 * base_sign * permuted_llr
            generator_float = systematic_generator.astype(np.float64)
            single_deltas = generator_float @ flip_score_delta

            if osd_order_int >= 2 and int(restricted_width) >= 2:
                basis_rows = generator_float[: int(restricted_width)]
                basis_single_deltas = single_deltas[: int(restricted_width)]
                intersection_deltas = (basis_rows * flip_score_delta.reshape(1, -1)) @ basis_rows.T
                pair_scores = (
                    float(base_score)
                    + basis_single_deltas[:, None]
                    + basis_single_deltas[None, :]
                    - 2.0 * intersection_deltas
                )
                pair_i, pair_j = np.triu_indices(int(restricted_width), k=1)
                pair_values = pair_scores[pair_i, pair_j]
                pair_max = float(np.max(pair_values))
                score_epsilon = 1e-9 * max(1.0, abs(pair_max), abs(best_score))
                if pair_max > best_score - score_epsilon:
                    near_pair_args = np.flatnonzero(pair_values >= pair_max - score_epsilon)
                    for pair_arg in near_pair_args.tolist():
                        first = int(pair_i[int(pair_arg)])
                        second = int(pair_j[int(pair_arg)])
                        candidate_codeword_perm = (
                            base_codeword_perm ^ systematic_generator[first] ^ systematic_generator[second]
                        )
                        candidate_score = _score_codeword_from_llr(candidate_codeword_perm, permuted_llr)
                        if candidate_score > best_score:
                            best_score = float(candidate_score)
                            best_positions = (first, second)

            for weight in range(3, osd_order_int + 1):
                for positions in combinations(range(int(restricted_width)), weight):
                    candidate_info = base_info.copy()
                    candidate_info[list(positions)] ^= 1
                    candidate_codeword_perm = _gf2_row_vector_times_matrix(candidate_info, systematic_generator)
                    candidate_score = _score_codeword_from_llr(candidate_codeword_perm, permuted_llr)
                    if candidate_score > best_score:
                        best_score = float(candidate_score)
                        best_positions = tuple(int(position) for position in positions)

        if best_positions:
            best_info = base_info.copy()
            best_info[list(best_positions)] ^= 1
            best_codeword_perm = base_codeword_perm.copy()
            for position in best_positions:
                best_codeword_perm ^= systematic_generator[int(position)]

        decoded_message_bits = _gf2_row_vector_times_matrix(best_info, transform)
        decoded_codeword_bits = np.zeros((self.codeword_bits,), dtype=np.uint8)
        decoded_codeword_bits[permutation] = best_codeword_perm
        hard_codeword_bits = (llr_arr < 0.0).astype(np.uint8)

        return {
            "hard_bits": hard_codeword_bits.astype(int).tolist(),
            "bit_llr": llr_arr.astype(float).tolist(),
            "decoded_message_bits": decoded_message_bits.astype(int).tolist(),
            "decoded_codeword_bits": decoded_codeword_bits.astype(int).tolist(),
            "osd_order_used": int(osd_order_int),
            "candidate_count": int(candidate_count),
            "candidate_cap": int(max_candidate_patterns),
            "osd_order2_basis_size": None if restricted_width >= int(self.message_bits) else int(restricted_width),
            "candidate_score": float(best_score),
            "reliability_order_desc": permutation.astype(int).tolist(),
            "information_set_positions": permutation[: self.message_bits].astype(int).tolist(),
        }

    def decode_from_soft_counts(
        self,
        ones: Sequence[int] | np.ndarray,
        zeros: Sequence[int] | np.ndarray,
        *,
        llr_prior: float,
        osd_order: int,
        max_candidate_patterns: int,
        osd_order2_basis_size: int | None = None,
    ) -> dict[str, Any]:
        ones_arr = np.asarray(ones, dtype=np.int64).reshape(-1)
        zeros_arr = np.asarray(zeros, dtype=np.int64).reshape(-1)
        if ones_arr.size != self.codeword_bits or zeros_arr.size != self.codeword_bits:
            raise ValueError("ones and zeros must match the codeword length.")
        llr = (zeros_arr.astype(np.float64) - ones_arr.astype(np.float64)) * float(llr_prior)
        result = self.decode_from_llr(
            llr,
            osd_order=int(osd_order),
            max_candidate_patterns=int(max_candidate_patterns),
            osd_order2_basis_size=osd_order2_basis_size,
        )
        result["ones_per_bit"] = ones_arr.astype(int).tolist()
        result["zeros_per_bit"] = zeros_arr.astype(int).tolist()
        return result


@dataclass
class _RandomSystematicLinearCode(_GeneratorMatrixLinearCode):
    seed: int
    parity_density: float

    def __post_init__(self) -> None:
        self.seed = int(self.seed)
        self.parity_density = float(self.parity_density)
        if not (0.0 < self.parity_density <= 1.0):
            raise ValueError("parity_density must be in (0, 1].")
        super().__post_init__()

    def _build_generator(self) -> np.ndarray:
        rng = np.random.default_rng(int(self.seed))
        parity_cols = int(self.codeword_bits - self.message_bits)
        parity = rng.binomial(1, self.parity_density, size=(self.message_bits, parity_cols)).astype(np.uint8)
        if parity_cols > 0:
            zero_mask = np.sum(parity, axis=0, dtype=np.int64) == 0
            while bool(np.any(zero_mask)):
                parity[:, zero_mask] = rng.binomial(
                    1,
                    self.parity_density,
                    size=(self.message_bits, int(np.sum(zero_mask))),
                ).astype(np.uint8)
                zero_mask = np.sum(parity, axis=0, dtype=np.int64) == 0
        identity = np.eye(self.message_bits, dtype=np.uint8)
        return np.concatenate((identity, parity), axis=1).astype(np.uint8)

    def metadata(self) -> dict[str, Any]:
        return {
            "outer_code_family": "random_systematic",
            "code_seed": int(self.seed),
            "parity_density": float(self.parity_density),
        }


@dataclass
class _ShortenedBCHLinearCode(_GeneratorMatrixLinearCode):
    mother_codeword_bits: int
    mother_message_bits: int

    def __post_init__(self) -> None:
        self.mother_codeword_bits = int(self.mother_codeword_bits)
        self.mother_message_bits = int(self.mother_message_bits)
        self.bch = None
        self.design_t = None
        self.design_d = None
        self.shortening_bits = None
        super().__post_init__()

    def _build_generator(self) -> np.ndarray:
        if int(self.mother_message_bits) < int(self.message_bits):
            raise ValueError("mother_message_bits must be at least the shortened message length.")
        galois = _lazy_import_galois()
        self.bch = galois.BCH(int(self.mother_codeword_bits), int(self.mother_message_bits))
        self.design_t = int(self.bch.t)
        self.design_d = int(self.bch.d)

        mother_generator = np.asarray(self.bch.G, dtype=np.uint8)
        systematic_generator, _ = _systematize_generator_matrix(mother_generator)
        shortening_bits = int(self.mother_message_bits - self.message_bits)
        expected_shortened_length = int(self.mother_codeword_bits - shortening_bits)
        if int(self.codeword_bits) != int(expected_shortened_length):
            raise ValueError(
                f"shortened BCH length mismatch: expected {int(expected_shortened_length)}, "
                f"got {int(self.codeword_bits)}."
            )
        self.shortening_bits = int(shortening_bits)
        shortened_generator = systematic_generator[shortening_bits:, shortening_bits:]
        if shortened_generator.shape != (int(self.message_bits), int(self.codeword_bits)):
            raise RuntimeError("constructed shortened BCH generator has the wrong shape.")
        return shortened_generator.astype(np.uint8)

    def metadata(self) -> dict[str, Any]:
        return {
            "outer_code_family": "shortened_bch",
            "shortened_bch_message_bits": int(self.message_bits),
            "shortened_bch_codeword_bits": int(self.codeword_bits),
            "mother_bch_n": int(self.mother_codeword_bits),
            "mother_bch_k": int(self.mother_message_bits),
            "shortening_bits": 0 if self.shortening_bits is None else int(self.shortening_bits),
            "bch_t": None if self.design_t is None else int(self.design_t),
            "bch_d": None if self.design_d is None else int(self.design_d),
        }

class LinearOSDCodec:
    """
    Single-stage outer-code codec:
    - encode the payload into a longer binary linear codeword
    - route that full codeword through the watermark channel
    - aggregate per-position votes with the majority codec
    - convert vote margins to bit LLRs
    - decode with ordered statistics decoding (OSD)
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
        outer_code_family: str = "random_systematic",
        mother_bch_codeword_bits: int | None = None,
        mother_bch_message_bits: int | None = None,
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
        self.outer_code_family = str(outer_code_family).lower()
        if self.outer_code_family not in {"random_systematic", "shortened_bch"}:
            raise ValueError("outer_code_family must be 'random_systematic' or 'shortened_bch'.")
        self.mother_bch_codeword_bits = None if mother_bch_codeword_bits is None else int(mother_bch_codeword_bits)
        self.mother_bch_message_bits = None if mother_bch_message_bits is None else int(mother_bch_message_bits)
        if self.outer_code_family == "shortened_bch":
            if self.mother_bch_codeword_bits is None or self.mother_bch_message_bits is None:
                raise ValueError(
                    "mother_bch_codeword_bits and mother_bch_message_bits are required "
                    "when outer_code_family='shortened_bch'."
                )
            if self.mother_bch_codeword_bits <= 0 or self.mother_bch_message_bits <= 0:
                raise ValueError("mother BCH dimensions must be positive.")
        self.majority_codec = MajorityCodec(carrier_bits=self.carrier_bits)
        self._code_cache: dict[tuple[int, int, str], _GeneratorMatrixLinearCode] = {}

    def _derive_code_seed(self, *, payload_num_bits: int, total_message_bits: int) -> int:
        return int(
            self.code_seed
            ^ (int(payload_num_bits) * 0x9E3779B1)
            ^ (int(total_message_bits) * 0x85EBCA77)
        )

    def _get_outer_code(self, *, payload_num_bits: int, total_message_bits: int) -> _GeneratorMatrixLinearCode:
        payload_width = int(payload_num_bits)
        codeword_width = int(total_message_bits)
        if payload_width <= 0:
            raise ValueError("payload_num_bits must be positive.")
        if codeword_width <= payload_width:
            raise ValueError("total_message_bits must be larger than payload_num_bits.")
        if self.outer_code_family == "shortened_bch":
            if self.mother_bch_codeword_bits is None or self.mother_bch_message_bits is None:
                raise ValueError("mother BCH parameters are required for shortened_bch.")
            if int(self.mother_bch_message_bits) < int(payload_width):
                raise ValueError("mother BCH message_bits must be at least payload_num_bits.")
            expected_codeword_width = int(
                self.mother_bch_codeword_bits - (self.mother_bch_message_bits - payload_width)
            )
            if int(codeword_width) != int(expected_codeword_width):
                raise ValueError(
                    f"shortened BCH expects codeword length {int(expected_codeword_width)}, got {int(codeword_width)}."
                )
            message_width = payload_width
        else:
            message_width = payload_width
        key = (message_width, codeword_width, self.outer_code_family)
        if key not in self._code_cache:
            if self.outer_code_family == "shortened_bch":
                self._code_cache[key] = _ShortenedBCHLinearCode(
                    codeword_bits=codeword_width,
                    message_bits=message_width,
                    mother_codeword_bits=int(self.mother_bch_codeword_bits),
                    mother_message_bits=int(self.mother_bch_message_bits),
                )
            else:
                self._code_cache[key] = _RandomSystematicLinearCode(
                    codeword_bits=codeword_width,
                    message_bits=message_width,
                    seed=self._derive_code_seed(payload_num_bits=message_width, total_message_bits=codeword_width),
                    parity_density=self.parity_density,
                )
        return self._code_cache[key]

    def encode_payload_bits(
        self,
        payload_bits: Sequence[int] | np.ndarray,
        *,
        total_message_bits: int,
    ) -> dict[str, Any]:
        payload = _normalize_bits(payload_bits, name="payload_bits")
        outer_code = self._get_outer_code(payload_num_bits=int(payload.size), total_message_bits=int(total_message_bits))
        padded_message_bits = np.zeros((outer_code.message_bits,), dtype=np.uint8)
        padded_message_bits[: payload.size] = payload
        codeword = outer_code.encode_bits(padded_message_bits)
        result = {
            "payload_bits": payload.astype(int).tolist(),
            "payload_num_bits": int(payload.size),
            "outer_message_bits": padded_message_bits.astype(int).tolist(),
            "outer_message_num_bits": int(padded_message_bits.size),
            "outer_codeword_bits": codeword.astype(int).tolist(),
            "outer_codeword_num_bits": int(codeword.size),
            "assumed_flip_rate": float(self.assumed_flip_rate),
            "llr_prior": float(self.llr_prior),
            "osd_order": int(self.osd_order),
            "osd_order2_basis_size": self.osd_order2_basis_size,
        }
        result.update(outer_code.metadata())
        return result

    def decode_observation_records(
        self,
        records: Sequence[dict[str, Any]],
        *,
        total_message_bits: int,
        payload_num_bits: int,
    ) -> dict[str, Any]:
        decode_start = time.perf_counter()
        majority_start = time.perf_counter()
        majority_result = self.majority_codec.decode_observation_records(
            records,
            total_message_bits=int(total_message_bits),
        )
        majority_decode_seconds = time.perf_counter() - majority_start
        ones = np.asarray(majority_result["ones_per_bit"], dtype=np.int64)
        zeros = np.asarray(majority_result["zeros_per_bit"], dtype=np.int64)
        outer_code = self._get_outer_code(
            payload_num_bits=int(payload_num_bits),
            total_message_bits=int(total_message_bits),
        )
        osd_start = time.perf_counter()
        osd_result = outer_code.decode_from_soft_counts(
            ones,
            zeros,
            llr_prior=float(self.llr_prior),
            osd_order=int(self.osd_order),
            max_candidate_patterns=int(self.max_candidate_patterns),
            osd_order2_basis_size=self.osd_order2_basis_size,
        )
        osd_decode_seconds = time.perf_counter() - osd_start
        decoded_outer_message = [int(x) for x in osd_result["decoded_message_bits"]]
        decoded_payload = decoded_outer_message[: int(payload_num_bits)]
        decoded_payload_value = _bit_array_to_int(decoded_payload)
        result = {
            "payload_num_bits": int(payload_num_bits),
            "assumed_flip_rate": float(self.assumed_flip_rate),
            "llr_prior": float(self.llr_prior),
            "osd_order": int(self.osd_order),
            "majority_result": majority_result,
            "osd_result": osd_result,
            "decoded_outer_message_bits": decoded_outer_message,
            "decoded_payload_bits": decoded_payload,
            "decoded_payload_value": int(decoded_payload_value),
            "success": True,
            "majority_decode_seconds": float(majority_decode_seconds),
            "osd_decode_seconds": float(osd_decode_seconds),
            "total_decode_seconds": float(time.perf_counter() - decode_start),
        }
        result.update(outer_code.metadata())
        return result

    def decode_from_generation_info(
        self,
        generation_info: dict[str, Any] | None,
        *,
        total_message_bits: int,
        payload_num_bits: int,
    ) -> dict[str, Any]:
        if generation_info is None:
            raise ValueError("generation_info is required.")
        channel_result = generation_info.get("channel_result")
        if channel_result is None:
            raise ValueError("generation_info does not contain channel_result.")
        runtime_debug = channel_result.get("runtime_debug", [])
        return self.decode_observation_records(
            runtime_debug,
            total_message_bits=int(total_message_bits),
            payload_num_bits=int(payload_num_bits),
        )

    def decode_detection_result(
        self,
        detection_result: dict[str, Any] | None,
        *,
        total_message_bits: int,
        payload_num_bits: int,
    ) -> dict[str, Any]:
        if detection_result is None:
            raise ValueError("detection_result is required.")
        records = detection_result.get("observed_records")
        if records is None:
            records = detection_result.get("runtime_debug", [])
        return self.decode_observation_records(
            records,
            total_message_bits=int(total_message_bits),
            payload_num_bits=int(payload_num_bits),
        )


__all__ = ["LinearOSDCodec", "llr_from_flip_rate"]
