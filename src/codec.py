# Artifact scope: the same row-wise codec is used by every representative
# workload. The selected layer groups, not the codec implementation, vary.
"""Row-wise signed INT8 activation codec used by the ReMatBank runtime."""

from __future__ import annotations

from typing import Any

import torch

try:
    import triton
    import triton.language as tl
except ImportError:  # The eager implementation remains usable without Triton.
    triton = None
    tl = None


def eager_encode(source: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize each last-dimension row with one FP32 symmetric scale."""

    if source.ndim == 0:
        scale = (source.abs().float() / 127.0).clamp(min=1e-8)
    else:
        scale = (
            source.abs().amax(dim=-1, keepdim=True).float() / 127.0
        ).clamp(min=1e-8)
    encoded = torch.clamp(
        torch.round(source / scale.to(dtype=source.dtype)), -127, 127
    ).to(torch.int8)
    return encoded, scale


def decode(
    encoded: torch.Tensor, scale: torch.Tensor, dtype: torch.dtype
) -> torch.Tensor:
    return (encoded.float() * scale).to(dtype=dtype)


if triton is not None:

    @triton.jit
    def _grouped_rowwise_int8_kernel(
        source,
        encoded,
        scales,
        n_rows: tl.constexpr,
        n_cols: tl.constexpr,
        block_rows: tl.constexpr,
        block_cols: tl.constexpr,
    ):
        rows = tl.program_id(0) * block_rows + tl.arange(0, block_rows)
        cols = tl.arange(0, block_cols)
        offsets = rows[:, None] * n_cols + cols[None, :]
        mask = (rows[:, None] < n_rows) & (cols[None, :] < n_cols)
        values = tl.load(source + offsets, mask=mask, other=0.0).to(tl.float32)
        maximum = tl.max(tl.abs(values), axis=1)
        scale = tl.maximum(maximum / 127.0, 1.0e-8)
        normalized = values / scale[:, None]
        rounded = tl.where(
            normalized >= 0,
            tl.floor(normalized + 0.5),
            tl.ceil(normalized - 0.5),
        )
        rounded = tl.maximum(-127.0, tl.minimum(127.0, rounded))
        tl.store(encoded + offsets, rounded.to(tl.int8), mask=mask)
        tl.store(scales + rows, scale, mask=rows < n_rows)


def triton_encode(
    source: torch.Tensor, rows_per_program: int = 16
) -> tuple[torch.Tensor, torch.Tensor]:
    """Launch the grouped Triton encoder used in the physical implementation."""

    if triton is None:
        raise RuntimeError("Triton is not installed")
    if not source.is_cuda:
        raise ValueError("the Triton codec requires a CUDA tensor")
    if not source.is_contiguous():
        source = source.contiguous()
    if source.ndim == 0:
        return eager_encode(source)
    if rows_per_program not in {4, 8, 16, 32}:
        raise ValueError("rows_per_program must be 4, 8, 16, or 32")

    rows = source.numel() // source.shape[-1]
    cols = source.shape[-1]
    encoded = torch.empty_like(source, dtype=torch.int8)
    scales = torch.empty((rows, 1), device=source.device, dtype=torch.float32)
    _grouped_rowwise_int8_kernel[(triton.cdiv(rows, rows_per_program),)](
        source,
        encoded,
        scales,
        n_rows=rows,
        n_cols=cols,
        block_rows=rows_per_program,
        block_cols=triton.next_power_of_2(cols),
        num_warps=4 if rows_per_program <= 16 else 8,
    )
    return encoded, scales.reshape(*source.shape[:-1], 1)


def encode(source: torch.Tensor, *, prefer_triton: bool = True) -> tuple[Any, Any]:
    if prefer_triton and triton is not None and source.is_cuda and source.ndim > 0:
        return triton_encode(source)
    return eager_encode(source)
