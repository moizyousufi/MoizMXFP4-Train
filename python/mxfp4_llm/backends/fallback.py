# Copyright (c) 2026 Moiz Yousufi
# SPDX-License-Identifier: Apache-2.0

"""
Fallback Backend for MXFP4

Software emulation using microsoft/microxcaling library.
Works on any hardware but slower than native implementations.

Used when no Blackwell GPU is available.
"""

import torch
import warnings

# Try to import microsoft/microxcaling
try:
    import mx
    HAS_MICROXCALING = True
except ImportError:
    HAS_MICROXCALING = False
    warnings.warn(
        "microsoft/microxcaling not found. MXFP4 fallback backend unavailable. "
        "Install with: pip install git+https://github.com/microsoft/microxcaling.git"
    )


# MXFP4 configuration (OCP standard)
if HAS_MICROXCALING:
    mxfp4_spec = mx.specs.MxSpecs()
    mxfp4_spec['scale_bits'] = 8
    mxfp4_spec['w_elem_format'] = 'fp4_e2m1'
    mxfp4_spec['a_elem_format'] = 'fp4_e2m1'
    mxfp4_spec['block_size'] = 32
    mxfp4_spec['bfloat'] = 0
    mxfp4_spec['custom_cuda'] = False


def quantize(
    input_tensor: torch.Tensor,
    block_size: int = 32,
    round_mode: str = "dither_scale",
    seed: int = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Quantize to MXFP4 using software emulation.

    Uses microsoft/microxcaling library for emulation.

    Args:
        input_tensor: Input tensor in BF16/FP32
        block_size: MXFP4 block size (default: 32)
        round_mode: Rounding mode
            - "nearest": Round-to-nearest
            - "stochastic": Stochastic rounding
            - "dither_scale": the dither-scale rounding of Tseng et al. (2025)
        seed: Random seed (for stochastic modes)

    Returns:
        packed_fp4: Simulated packed FP4 (stored as BF16 for compatibility)
        scales: Simulated E8M0 scales (stored as FP32)

    Note:
        This is SOFTWARE EMULATION and will be slower than native hardware.
        The returned tensors are not actually packed, but maintain the quantized
        precision for numerical accuracy testing.
    """
    if not HAS_MICROXCALING:
        raise ImportError(
            "microsoft/microxcaling required for fallback backend. "
            "Install with: pip install git+https://github.com/microsoft/microxcaling.git"
        )

    # Configure rounding mode
    spec = mxfp4_spec.copy()
    if round_mode == "dither_scale":
        spec['round_mx_output'] = 'dither_scale'
    elif round_mode == "stochastic":
        spec['round_mx_output'] = 'dither'
    else:  # nearest
        spec['round_mx_output'] = 'even'

    # Set seed for reproducibility
    if seed is not None and round_mode in ["stochastic", "dither_scale"]:
        torch.manual_seed(seed)

    # Quantize using mx library
    # Note: mx library doesn't return packed format, but quantized values
    quantized = mx.quantize_mx_op(input_tensor, mx_specs=spec)

    # Extract scales (simulated - mx doesn't expose scales directly)
    # For testing purposes, we store quantized values directly
    # In real hardware, these would be packed into 4-bit format

    # Placeholder: return quantized tensor and dummy scales
    # Real implementation would pack into 4-bit format
    num_blocks = (input_tensor.numel() + block_size - 1) // block_size
    scales = torch.ones(num_blocks, dtype=torch.float32, device=input_tensor.device)

    warnings.warn(
        "Fallback backend does not return true packed FP4 format. "
        "Returned tensor maintains quantized precision but uses BF16 storage."
    )

    return quantized, scales


def dequantize(
    packed_fp4: torch.Tensor,
    scales: torch.Tensor,
    output_shape: tuple,
    block_size: int = 32,
    output_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """
    Dequantize MXFP4 (fallback: no-op since we don't actually pack).

    Args:
        packed_fp4: Simulated packed FP4 (actually in BF16)
        scales: Scales
        output_shape: Target shape
        block_size: Block size
        output_dtype: Output dtype

    Returns:
        Dequantized tensor
    """
    # In fallback mode, "packed_fp4" is already in readable format
    return packed_fp4.reshape(output_shape).to(output_dtype)


def matmul(
    a: torch.Tensor,
    b: torch.Tensor,
    round_mode: str = "dither_scale",
) -> torch.Tensor:
    """
    MXFP4 matmul using software emulation.

    Uses mx.matmul for software-emulated MXFP4 computation.

    Args:
        a: Left matrix [M, K]
        b: Right matrix [K, N]
        round_mode: Quantization mode

    Returns:
        Result matrix [M, N] in BF16
    """
    if not HAS_MICROXCALING:
        raise ImportError("microsoft/microxcaling required for fallback backend")

    # Configure spec
    spec = mxfp4_spec.copy()
    if round_mode == "dither_scale":
        spec['round_mx_output'] = 'dither_scale'
    elif round_mode == "stochastic":
        spec['round_mx_output'] = 'dither'
    else:
        spec['round_mx_output'] = 'even'

    # Use mx.matmul for emulated MXFP4 matmul
    result = mx.matmul(a, b, mx_specs=spec)

    return result.to(torch.bfloat16)


__all__ = ["quantize", "dequantize", "matmul"]
