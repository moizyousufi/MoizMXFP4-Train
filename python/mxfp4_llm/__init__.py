# Copyright (c) 2026 Moiz Yousufi
# SPDX-License-Identifier: Apache-2.0

"""
MXFP4 Training Library

Provides hardware-accelerated MXFP4 quantization for training on:
- NVIDIA Blackwell GPUs (native FP4 tensor cores)
- Fallback software emulation

Auto-detects available hardware and selects optimal backend.
"""

from .backends import detect_backend, get_backend
from .ops import (
    quantize_mxfp4,
    dequantize_mxfp4,
    matmul_mxfp4,
)
from .hadamard import (
    fast_hadamard_transform,
    random_hadamard_transform,
    RandomHadamard,
    RandomSignGenerator,
)
from . import nn  # Neural network modules

__version__ = "0.1.0"
__all__ = [
    "detect_backend",
    "get_backend",
    "quantize_mxfp4",
    "dequantize_mxfp4",
    "matmul_mxfp4",
    "fast_hadamard_transform",
    "random_hadamard_transform",
    "RandomHadamard",
    "RandomSignGenerator",
    "nn",  # Submodule for MXFP4Linear, etc.
]

# Auto-detect backend on import
_BACKEND = detect_backend()

def get_active_backend():
    """Get the currently active backend."""
    return _BACKEND

print(f"MXFP4 initialized with backend: {_BACKEND}")
