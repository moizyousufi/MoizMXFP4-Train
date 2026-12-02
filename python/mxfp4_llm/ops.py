# Copyright (c) 2026 Moiz Yousufi
# SPDX-License-Identifier: Apache-2.0

"""
Unified MXFP4 Operations API

Provides hardware-agnostic API that automatically dispatches to the
appropriate backend (Blackwell or fallback).

All operations work transparently across different hardware backends.
"""

import torch
from .backends import get_backend

# Default block size (OCP MX standard)
MXFP4_BLOCK_SIZE = 32


def quantize_mxfp4(
    input_tensor: torch.Tensor,
    block_size: int = MXFP4_BLOCK_SIZE,
    round_mode: str = "dither_scale",
    seed: int = None,
    backend: str = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Quantize tensor to MXFP4 format.

    Automatically selects optimal backend based on available hardware:
    - Blackwell: Native CUDA kernels with FP4 tensor cores
    - Fallback: Software emulation (microsoft/microxcaling)

    Args:
        input_tensor: Input tensor in BF16 or FP32 [...]
        block_size: MXFP4 block size (default: 32, OCP standard)
        round_mode: Quantization rounding mode
            - "dither_scale": the dither-scale rounding of Tseng, Yu & Park
                (2025), recommended for software-emulated training
                Scales by 3/4, applies stochastic rounding, scales back by 4/3
                Prevents clipping and enables unbiased gradient estimates
            - "stochastic": Standard stochastic rounding
                Unbiased quantization using random rounding
            - "nearest": Deterministic round-to-nearest (fastest)
        seed: Random seed for reproducibility (stochastic modes only)
        backend: Override backend selection ("blackwell", "fallback")

    Returns:
        packed_fp4: Packed FP4 tensor [... // 2] in uint8
            (In fallback mode, may be unpacked for compatibility)
        scales: E8M0 scales [num_blocks] in uint8
            (In fallback mode, may be FP32 for compatibility)

    Example:
        >>> input = torch.randn(1024, 512, device='cuda', dtype=torch.bfloat16)
        >>> packed, scales = quantize_mxfp4(input, round_mode='dither_scale')
        >>> # Uses Blackwell kernels if on B200, fallback otherwise
    """
    backend_module = get_backend(backend)
    return backend_module.quantize(
        input_tensor,
        block_size=block_size,
        round_mode=round_mode,
        seed=seed,
    )


def dequantize_mxfp4(
    packed_fp4: torch.Tensor,
    scales: torch.Tensor,
    output_shape: tuple,
    block_size: int = MXFP4_BLOCK_SIZE,
    output_dtype: torch.dtype = torch.bfloat16,
    backend: str = None,
) -> torch.Tensor:
    """
    Dequantize MXFP4 tensor back to BF16/FP32.

    Args:
        packed_fp4: Packed FP4 tensor [... // 2] in uint8
        scales: E8M0 scales [num_blocks] in uint8
        output_shape: Shape to restore
        block_size: MXFP4 block size (default: 32)
        output_dtype: Output data type (BF16 or FP32)
        backend: Override backend selection

    Returns:
        output: Dequantized tensor in specified dtype

    Example:
        >>> dequantized = dequantize_mxfp4(packed, scales, (1024, 512))
        >>> # Returns BF16 tensor matching original shape
    """
    backend_module = get_backend(backend)
    return backend_module.dequantize(
        packed_fp4,
        scales,
        output_shape,
        block_size=block_size,
        output_dtype=output_dtype,
    )


def matmul_mxfp4(
    a: torch.Tensor,
    b: torch.Tensor,
    round_mode: str = "dither_scale",
    backend: str = None,
) -> torch.Tensor:
    """
    MXFP4 matrix multiplication: C = A @ B.

    Quantizes inputs to MXFP4, performs matmul using hardware-accelerated
    kernels (if available), and returns result in BF16.

    On Blackwell: Uses native FP4 tensor cores
    On fallback: Software emulation via microsoft/microxcaling

    Args:
        a: Left matrix [M, K] in BF16/FP32
        b: Right matrix [K, N] in BF16/FP32
        round_mode: Quantization mode ("dither_scale", "stochastic", "nearest")
        backend: Override backend selection

    Returns:
        c: Result matrix [M, N] in BF16

    Example:
        >>> a = torch.randn(1024, 2048, device='cuda', dtype=torch.bfloat16)
        >>> b = torch.randn(2048, 512, device='cuda', dtype=torch.bfloat16)
        >>> c = matmul_mxfp4(a, b)  # 2-3x faster on Blackwell B200
    """
    backend_module = get_backend(backend)
    return backend_module.matmul(a, b, round_mode=round_mode)


__all__ = [
    "quantize_mxfp4",
    "dequantize_mxfp4",
    "matmul_mxfp4",
    "MXFP4_BLOCK_SIZE",
]
