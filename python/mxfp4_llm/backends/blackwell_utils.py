# Copyright (c) 2026 Moiz Yousufi
# SPDX-License-Identifier: Apache-2.0

"""
Utility functions for Blackwell MXFP4 operations.
Includes scale tensor swizzling for TMEM format.
"""

import torch

_cuda_kernels = None

def _get_kernels():
    """Lazy-load the JIT kernels (avoids circular import)."""
    global _cuda_kernels
    if _cuda_kernels is None:
        try:
            from .blackwell import _load_cuda_kernels
            _cuda_kernels = _load_cuda_kernels()
        except Exception:
            _cuda_kernels = False  # disable retry on failure
    return _cuda_kernels if _cuda_kernels else None


def ceil_div(a, b):
    """Ceiling division."""
    return (a + b - 1) // b


def to_blocked(input_matrix: torch.Tensor) -> torch.Tensor:
    """
    Rearrange scale matrix from row-major to block-scaled swizzle format for TMEM.

    This format is required by Blackwell's TMEM (Tensor Memory) hardware.
    See: https://docs.nvidia.com/cuda/cublas/index.html#d-block-scaling-factors-layout

    Uses a CUDA kernel (Phase B) when the JIT extension is loaded, falling back
    to a pure-PyTorch implementation. The CUDA path eliminates intermediate tensor
    allocations and does the swizzle in a single pass.

    Args:
        input_matrix: Input tensor of shape (H, W) where:
                     - For matrix A scales: (M, K//32)
                     - For matrix B scales: (N, K//32)

    Returns:
        Rearranged tensor flattened to 1D for CUTLASS TMEM format
    """
    # Fast path: single-pass CUDA kernel (Phase B optimization)
    if input_matrix.is_cuda and input_matrix.is_contiguous():
        kernels = _get_kernels()
        if kernels is not None and hasattr(kernels, 'to_blocked'):
            return kernels.to_blocked(input_matrix)

    # Fallback: pure-PyTorch reference implementation. It follows PyTorch's
    # reference `to_blocked` (torch/testing/_internal/common_quantized.py,
    # BSD-3-Clause, Copyright (c) Meta Platforms, Inc. and affiliates).
    rows, cols = input_matrix.shape
    n_row_blocks = ceil_div(rows, 128)
    n_col_blocks = ceil_div(cols, 4)

    padded_rows = n_row_blocks * 128
    padded_cols = n_col_blocks * 4

    if (rows, cols) != (padded_rows, padded_cols):
        padded = torch.zeros((padded_rows, padded_cols), dtype=input_matrix.dtype, device=input_matrix.device)
        padded[:rows, :cols] = input_matrix
    else:
        padded = input_matrix

    blocks = padded.view(n_row_blocks, 128, n_col_blocks, 4).permute(0, 2, 1, 3)
    rearranged = blocks.reshape(-1, 4, 32, 4).transpose(1, 2).reshape(-1, 32, 16)
    return rearranged.flatten()
