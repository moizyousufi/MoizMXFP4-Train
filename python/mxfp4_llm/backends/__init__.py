# Copyright (c) 2026 Moiz Yousufi
# SPDX-License-Identifier: Apache-2.0

"""
Backend Auto-Detection for MXFP4

Supports:
- blackwell: NVIDIA Blackwell GPUs (B200, B300, RTX 50-series; compute capability 10.x / 12.x)
- fallback: Software emulation (any hardware)
"""

import torch
import warnings

def detect_backend():
    """
    Auto-detect available hardware backend.

    Returns:
        str: Backend name ("blackwell" or "fallback")
    """
    # Check for NVIDIA Blackwell GPU
    if torch.cuda.is_available():
        try:
            device_name = torch.cuda.get_device_name(0).lower()
            compute_cap = torch.cuda.get_device_capability(0)

            # Blackwell GPUs: sm_10.x or B100/B200 in name
            if compute_cap[0] >= 10 or any(x in device_name for x in ['b100', 'b200', 'b300']):
                try:
                    from . import blackwell
                    return 'blackwell'
                except ImportError as e:
                    warnings.warn(
                        f"Blackwell GPU detected but CUDA kernels not available: {e}. "
                        "Falling back to software emulation."
                    )
        except Exception as e:
            warnings.warn(f"Error detecting CUDA device: {e}")

    # Fallback to software emulation
    return 'fallback'


def get_backend(backend_name=None):
    """
    Get backend module by name.

    Args:
        backend_name (str, optional): Backend to load. If None, auto-detect.

    Returns:
        module: Backend module with quantize/dequantize/matmul functions
    """
    if backend_name is None:
        backend_name = detect_backend()

    if backend_name == 'blackwell':
        from . import blackwell
        return blackwell
    elif backend_name == 'fallback':
        from . import fallback
        return fallback
    else:
        raise ValueError(f"Unknown backend: {backend_name}")


__all__ = ["detect_backend", "get_backend"]
