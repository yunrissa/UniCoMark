from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl
except Exception:  # pragma: no cover - import availability is environment-specific.
    triton = None
    tl = None


def is_triton_sinkhorn_available() -> bool:
    return triton is not None and tl is not None


if tl is not None:

    @triton.jit
    def _sinkhorn_cost_matrix_kernel(
        probs_ptr,
        cost_ptr,
        target_mass_ptr,
        target_values_ptr,
        initial_log_v_ptr,
        used_ot_ptr,
        sampling_probs_ptr,
        log_v_ptr,
        candidate_top_k: tl.constexpr,
        codebook_size: tl.constexpr,
        block_k: tl.constexpr,
        block_c: tl.constexpr,
        inv_reg: tl.constexpr,
        num_iters: tl.constexpr,
        stop_thr: tl.constexpr,
        has_initial_log_v: tl.constexpr,
    ):
        row = tl.program_id(0)
        offsets_k = tl.arange(0, block_k)
        offsets_c = tl.arange(0, block_c)
        mask_k = offsets_k < candidate_top_k
        mask_c = offsets_c < codebook_size

        probs_offsets = row * candidate_top_k + offsets_k
        p = tl.load(probs_ptr + probs_offsets, mask=mask_k, other=0.0).to(tl.float32)
        p = tl.maximum(p, 1.0e-30)
        p = tl.where(mask_k, p, 0.0)
        p = p / tl.maximum(tl.sum(p, axis=0), 1.0e-30)

        q = tl.load(target_mass_ptr + offsets_c, mask=mask_c, other=0.0).to(tl.float32)
        q = tl.maximum(q, 1.0e-30)
        q = tl.where(mask_c, q, 0.0)
        q = q / tl.maximum(tl.sum(q, axis=0), 1.0e-30)

        if has_initial_log_v:
            raw_log_v = tl.load(
                initial_log_v_ptr + row * codebook_size + offsets_c,
                mask=mask_c,
                other=0.0,
            ).to(tl.float32)
            raw_log_v = tl.minimum(tl.maximum(raw_log_v, -30.0), 30.0)
            v = tl.exp(raw_log_v)
            v = tl.where(mask_c, tl.maximum(v, 1.0e-30), 0.0)
        else:
            v = tl.where(mask_c, 1.0, 0.0)

        cost_offsets = row * candidate_top_k * codebook_size + offsets_k[:, None] * codebook_size + offsets_c[None, :]
        cost = tl.load(
            cost_ptr + cost_offsets,
            mask=mask_k[:, None] & mask_c[None, :],
            other=0,
        ).to(tl.float32)
        kernel = tl.exp(-cost * inv_reg)
        kernel = tl.where(mask_k[:, None] & mask_c[None, :], kernel, 0.0)

        u = tl.where(mask_k, 1.0, 0.0)
        for _ in range(num_iters):
            kernel_v = tl.sum(kernel * v[None, :], axis=1)
            u = p / tl.maximum(kernel_v, 1.0e-30)
            u = tl.where(mask_k, u, 0.0)
            kernel_t_u = tl.sum(kernel * u[:, None], axis=0)
            v = q / tl.maximum(kernel_t_u, 1.0e-30)
            v = tl.where(mask_c, v, 0.0)

        row_mass = u * tl.sum(kernel * v[None, :], axis=1)
        col_mass = v * tl.sum(kernel * u[:, None], axis=0)
        row_error_values = tl.where(mask_k, tl.abs(row_mass - p), 0.0)
        col_error_values = tl.where(mask_c, tl.abs(col_mass - q), 0.0)
        row_error = tl.max(row_error_values, axis=0)
        col_error = tl.max(col_error_values, axis=0)

        target_value = tl.load(target_values_ptr + row).to(tl.int32)
        target_mask = offsets_c == target_value
        target_v = tl.sum(tl.where(target_mask & mask_c, v, 0.0), axis=0)
        target_q = tl.sum(tl.where(target_mask & mask_c, q, 0.0), axis=0)
        target_kernel_column = tl.sum(
            tl.where(target_mask[None, :] & mask_c[None, :], kernel, 0.0),
            axis=1,
        )
        conditional = u * target_kernel_column * target_v / tl.maximum(target_q, 1.0e-30)
        conditional = tl.maximum(conditional, 0.0)
        conditional = tl.where(mask_k, conditional, 0.0)
        conditional_sum = tl.sum(conditional, axis=0)
        used_ot = (row_error <= stop_thr) & (col_error <= stop_thr) & (conditional_sum > 0.0)
        conditional = conditional / tl.maximum(conditional_sum, 1.0e-30)
        final_probs = tl.where(used_ot, conditional, p)
        final_probs = final_probs / tl.maximum(tl.sum(final_probs, axis=0), 1.0e-30)

        tl.store(sampling_probs_ptr + probs_offsets, final_probs, mask=mask_k)
        tl.store(used_ot_ptr + row, used_ot)
        tl.store(
            log_v_ptr + row * codebook_size + offsets_c,
            tl.log(tl.maximum(v, 1.0e-30)),
            mask=mask_c,
        )


def _next_power_of_2(value: int) -> int:
    return 1 << (int(value) - 1).bit_length()


def compute_transport_plan_batch_triton(
    probs: torch.Tensor,
    cost: torch.Tensor,
    target_mass: torch.Tensor,
    target_values: torch.Tensor,
    *,
    reg: float,
    num_iters: int,
    stop_thr: float,
    initial_log_v: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    if not is_triton_sinkhorn_available():
        return None
    if probs.device.type != "cuda" or cost.device.type != "cuda":
        return None
    if probs.ndim != 2 or cost.ndim != 3:
        return None
    batch_size, candidate_top_k = [int(x) for x in probs.shape]
    if int(cost.shape[0]) != batch_size or int(cost.shape[1]) != candidate_top_k:
        return None
    codebook_size = int(cost.shape[2])
    if target_mass.ndim != 1:
        return None
    if int(target_mass.shape[0]) != codebook_size:
        return None
    if codebook_size > 64 or candidate_top_k > 256:
        return None
    if batch_size <= 0 or candidate_top_k <= 0 or codebook_size <= 0:
        return None
    if float(reg) <= 0.0 or int(num_iters) <= 0:
        return None
    if initial_log_v is not None:
        if initial_log_v.ndim != 2 or int(initial_log_v.shape[0]) != batch_size or int(initial_log_v.shape[1]) != codebook_size:
            initial_log_v = None

    probs_work = probs.to(dtype=torch.float32).contiguous()
    cost_work = cost.contiguous()
    target_mass_work = target_mass.to(device=probs.device, dtype=torch.float32).contiguous()
    target_values_work = target_values.to(device=probs.device, dtype=torch.long).contiguous().reshape(batch_size)
    if initial_log_v is None:
        initial_log_v_work = probs_work
        has_initial_log_v = False
    else:
        initial_log_v_work = initial_log_v.to(device=probs.device, dtype=torch.float32).contiguous()
        has_initial_log_v = True

    sampling_probs = torch.empty((batch_size, candidate_top_k), device=probs.device, dtype=torch.float32)
    log_v = torch.empty((batch_size, codebook_size), device=probs.device, dtype=torch.float32)
    used_ot = torch.empty((batch_size,), device=probs.device, dtype=torch.bool)
    block_k = _next_power_of_2(candidate_top_k)
    block_c = _next_power_of_2(codebook_size)

    _sinkhorn_cost_matrix_kernel[(batch_size,)](
        probs_work,
        cost_work,
        target_mass_work,
        target_values_work,
        initial_log_v_work,
        used_ot,
        sampling_probs,
        log_v,
        candidate_top_k=candidate_top_k,
        codebook_size=codebook_size,
        block_k=block_k,
        block_c=block_c,
        inv_reg=float(1.0 / float(reg)),
        num_iters=int(num_iters),
        stop_thr=float(stop_thr),
        has_initial_log_v=has_initial_log_v,
    )
    return used_ot, sampling_probs, log_v
