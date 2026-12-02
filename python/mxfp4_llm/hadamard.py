# Copyright (c) 2026 Moiz Yousufi
# SPDX-License-Identifier: Apache-2.0

"""
Random Hadamard Transform (RHT) for MXFP4 Training

Variance reduction for MXFP4 quantization, as in Tseng et al. (2025):
1. Generate random ±1 signs (cached per dimension K)
2. Apply element-wise multiplication
3. Perform Fast Walsh-Hadamard Transform (FWHT) in O(K log K)

This decorrelates the input, reducing quantization error accumulation
during training.

Reference: A. Tseng, T. Yu, Y. Park, "Training LLMs with MXFP4", AISTATS 2025, arXiv:2502.20586
"""

import torch
from typing import Optional
from .backends.blackwell import _load_cuda_kernels


# =============================================================================
# Random Sign Generation
# =============================================================================

class RandomSignGenerator:
    """
    Generates and caches random ±1 signs for RHT.

    Signs are cached per (K, device) to avoid regeneration overhead.
    """

    def __init__(self):
        self._cache = {}  # (K, device_index) -> tensor of signs

    def get_signs(self, K: int, device: torch.device, seed: Optional[int] = None) -> torch.Tensor:
        """
        Get random ±1 signs for dimension K.

        Args:
            K: Dimension size (must be power of 2)
            device: CUDA device
            seed: Random seed (None = use cached or generate new)

        Returns:
            signs: Random signs [K] in float32, values ±1.0
        """
        cache_key = (K, device.index if device.type == 'cuda' else 0)

        # Return cached if available and no seed specified
        if seed is None and cache_key in self._cache:
            return self._cache[cache_key]

        # Validate K is power of 2
        assert K > 0 and (K & (K - 1)) == 0, f"K={K} must be power of 2"

        # Generate random signs: Rademacher distribution (±1)
        if seed is not None:
            torch.manual_seed(seed)

        signs = torch.randint(0, 2, (K,), dtype=torch.float32, device=device) * 2.0 - 1.0

        # Cache for future use
        if seed is None:
            self._cache[cache_key] = signs

        return signs

    def clear_cache(self):
        """Clear the sign cache."""
        self._cache.clear()


# Global sign generator
_sign_generator = RandomSignGenerator()


# =============================================================================
# FWHT Functions
# =============================================================================

def fast_hadamard_transform(
    input_tensor: torch.Tensor,
    inplace: bool = False,
) -> torch.Tensor:
    """
    Apply Fast Walsh-Hadamard Transform to input tensor.

    Uses butterfly algorithm for O(K log K) complexity vs O(K²) naive matmul.

    Mathematical operation:
        output[i] = (input[i] @ H) / sqrt(K)
    where H is the Hadamard matrix.

    Args:
        input_tensor: Input tensor [..., K] in BF16, K must be power of 2
        inplace: If True, modify input in-place (saves memory)

    Returns:
        output: Transformed tensor [..., K] in BF16
    """
    kernels = _load_cuda_kernels()

    # Validate input
    assert input_tensor.is_cuda, "Input must be on CUDA device"
    assert input_tensor.dtype == torch.bfloat16, \
        f"Input must be BF16, got {input_tensor.dtype}"

    # Get dimensions
    original_shape = input_tensor.shape
    K = original_shape[-1]

    # Validate K is power of 2
    assert K > 0 and (K & (K - 1)) == 0, \
        f"K={K} must be power of 2 for FWHT"

    # Reshape to [M, K] for kernel
    input_flat = input_tensor.reshape(-1, K).contiguous()
    M = input_flat.shape[0]

    # Apply FWHT
    if inplace:
        output = kernels.fast_hadamard_transform_inplace(input_flat, M, K)
    else:
        output = kernels.fast_hadamard_transform(input_flat, M, K)

    # Restore original shape
    return output.reshape(original_shape)


def random_hadamard_transform(
    input_tensor: torch.Tensor,
    inplace: bool = False,
    seed: Optional[int] = None,
) -> torch.Tensor:
    """
    Apply Random Hadamard Transform (RHT) with random signs.

    This is the key technique of Tseng et al. (2025) for MXFP4 training:
    1. Multiply by random ±1 signs (decorrelates input)
    2. Apply FWHT

    Reduces quantization variance and enables stable low-precision training.

    Args:
        input_tensor: Input tensor [..., K] in BF16, K must be power of 2
        inplace: If True, modify input in-place (saves memory)
        seed: Random seed for sign generation (None = cached signs)

    Returns:
        output: Transformed tensor [..., K] in BF16
    """
    kernels = _load_cuda_kernels()

    # Validate input
    assert input_tensor.is_cuda, "Input must be on CUDA device"
    assert input_tensor.dtype == torch.bfloat16, \
        f"Input must be BF16, got {input_tensor.dtype}"

    # Get dimensions
    original_shape = input_tensor.shape
    K = original_shape[-1]

    # Validate K is power of 2
    assert K > 0 and (K & (K - 1)) == 0, \
        f"K={K} must be power of 2 for RHT"

    # Get or generate random signs
    signs = _sign_generator.get_signs(K, input_tensor.device, seed)

    # Reshape to [M, K] for kernel
    input_flat = input_tensor.reshape(-1, K).contiguous()
    M = input_flat.shape[0]

    # Apply RHT
    if inplace:
        output = kernels.random_hadamard_transform_inplace(input_flat, signs, M, K)
    else:
        output = kernels.random_hadamard_transform(input_flat, signs, M, K)

    # Restore original shape
    return output.reshape(original_shape)


# =============================================================================
# RHT Integration with Quantization
# =============================================================================

class RandomHadamard(torch.nn.Module):
    """
    PyTorch module for Random Hadamard Transform.

    Can be used as a preprocessing layer before quantization:

        rht = RandomHadamard(K=256)
        x_transformed = rht(x)
        x_quantized, scales = quantize(x_transformed)

    Or integrated directly into quantization pipeline.
    """

    def __init__(self, K: int, seed: Optional[int] = None):
        """
        Args:
            K: Feature dimension (must be power of 2)
            seed: Random seed for sign generation (None = random)
        """
        super().__init__()

        assert K > 0 and (K & (K - 1)) == 0, f"K={K} must be power of 2"

        self.K = K
        self.seed = seed

        # Pre-generate signs if seed is specified
        if seed is not None:
            signs = _sign_generator.get_signs(K, torch.device('cpu'), seed)
            self.register_buffer('signs', signs)
        else:
            self.signs = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply RHT to input tensor.

        Args:
            x: Input tensor [..., K] in BF16

        Returns:
            output: Transformed tensor [..., K] in BF16
        """
        assert x.shape[-1] == self.K, \
            f"Expected last dim {self.K}, got {x.shape[-1]}"

        # Move signs to input device if pre-generated
        if self.signs is not None:
            signs = self.signs.to(x.device)
            # Apply signs + FWHT manually
            return random_hadamard_transform(x, seed=None)
        else:
            return random_hadamard_transform(x, seed=self.seed)

    def extra_repr(self) -> str:
        return f"K={self.K}, seed={self.seed}"


# =============================================================================
# Export
# =============================================================================

__all__ = [
    "fast_hadamard_transform",
    "random_hadamard_transform",
    "RandomHadamard",
    "RandomSignGenerator",
]
