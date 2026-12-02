#!/usr/bin/env python3
# Copyright (c) 2026 Moiz Yousufi
# SPDX-License-Identifier: Apache-2.0
"""
Profile quantization kernel to understand where time is spent.

This will help us identify the bottleneck in activation quantization.
"""

import torch
import time
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "python"))

from mxfp4_llm.backends.blackwell import quantize, MXFP4_BLOCK_SIZE
from mxfp4_llm.backends.blackwell_utils import to_blocked


def benchmark_op(name, fn, warmup=20, iterations=100):
    """Benchmark an operation."""
    # Warmup
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    # Benchmark
    start = time.perf_counter()
    for _ in range(iterations):
        fn()
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start

    avg_time_ms = (elapsed / iterations) * 1000
    print(f"{name:40s}: {avg_time_ms:8.2f} ms")
    return avg_time_ms


def main():
    print("="*70)
    print("Quantization Kernel Profiler")
    print("="*70)
    print()

    if not torch.cuda.is_available():
        print("❌ CUDA not available!")
        return

    print(f"Device: {torch.cuda.get_device_name(0)}")
    print()

    device = torch.device('cuda')

    # Test different tensor sizes
    test_configs = [
        ("Weight [28672, 8192]", 28672 * 8192),
        ("Activation [65536, 8192]", 65536 * 8192),
        ("Grad [65536, 28672]", 65536 * 28672),
    ]

    for name, num_elements in test_configs:
        print(f"\n{'='*70}")
        print(f"{name} - {num_elements/1e6:.1f}M elements")
        print(f"{'='*70}")

        # Create test tensor
        tensor_1d = torch.randn(num_elements, device=device, dtype=torch.bfloat16)

        # Test components
        print("\nComponent breakdown:")

        # 1. Quantization only (nearest)
        def quantize_nearest():
            return quantize(tensor_1d, block_size=MXFP4_BLOCK_SIZE, round_mode="nearest")

        time_quantize_nearest = benchmark_op("  Quantize (nearest)", quantize_nearest)

        # 2. Quantization only (stochastic)
        def quantize_stochastic():
            return quantize(tensor_1d, block_size=MXFP4_BLOCK_SIZE, round_mode="stochastic")

        time_quantize_stochastic = benchmark_op("  Quantize (stochastic)", quantize_stochastic)

        # 3. Quantize + reshape scales
        def quantize_and_reshape():
            packed, scales_flat = quantize(tensor_1d, block_size=MXFP4_BLOCK_SIZE, round_mode="stochastic")
            # Simulate 2D reshape (e.g., [M, K] -> [M, K//32])
            M = int((num_elements / 8192) ** 0.5) * 256  # Approximate
            K = num_elements // M
            if K % MXFP4_BLOCK_SIZE == 0:
                scales_2d = scales_flat.reshape(M, K // MXFP4_BLOCK_SIZE)
            return packed, scales_2d if K % MXFP4_BLOCK_SIZE == 0 else scales_flat

        time_quantize_reshape = benchmark_op("  Quantize + reshape", quantize_and_reshape)

        # 4. Quantize + reshape + TMEM swizzle
        def quantize_reshape_swizzle():
            packed, scales_flat = quantize(tensor_1d, block_size=MXFP4_BLOCK_SIZE, round_mode="stochastic")
            # Simulate realistic reshape
            if num_elements == 28672 * 8192:
                scales_2d = scales_flat.reshape(28672, 8192 // MXFP4_BLOCK_SIZE)
            elif num_elements == 65536 * 8192:
                scales_2d = scales_flat.reshape(65536, 8192 // MXFP4_BLOCK_SIZE)
            elif num_elements == 65536 * 28672:
                scales_2d = scales_flat.reshape(65536, 28672 // MXFP4_BLOCK_SIZE)
            else:
                return packed, scales_flat

            scales_swizzled = to_blocked(scales_2d)
            return packed, scales_swizzled

        time_full = benchmark_op("  Quantize + reshape + swizzle", quantize_reshape_swizzle)

        # Analysis
        print(f"\nOverhead breakdown:")
        overhead_stochastic = time_quantize_stochastic - time_quantize_nearest
        overhead_reshape = time_quantize_reshape - time_quantize_stochastic
        overhead_swizzle = time_full - time_quantize_reshape

        print(f"  Stochastic vs nearest:    {overhead_stochastic:6.2f} ms ({overhead_stochastic/time_full*100:.1f}%)")
        print(f"  Reshape overhead:         {overhead_reshape:6.2f} ms ({overhead_reshape/time_full*100:.1f}%)")
        print(f"  TMEM swizzle overhead:    {overhead_swizzle:6.2f} ms ({overhead_swizzle/time_full*100:.1f}%)")
        print(f"  Total:                    {time_full:6.2f} ms")

        # Bandwidth analysis
        bytes_read = num_elements * 2  # BF16 input
        bytes_written = num_elements // 2  # FP4 output (packed)
        bytes_written += num_elements // MXFP4_BLOCK_SIZE  # FP8 scales
        total_bytes = bytes_read + bytes_written

        bandwidth_gbps = (total_bytes / time_full / 1e6)  # GB/s
        print(f"\nBandwidth: {bandwidth_gbps:.1f} GB/s ({bandwidth_gbps/8000*100:.1f}% of B200 peak)")

    # Summary
    print(f"\n{'='*70}")
    print("SUMMARY")
    print(f"{'='*70}")
    print()
    print("Key findings:")
    print("  1. Compare stochastic vs nearest overhead")
    print("  2. Identify if swizzle is expensive")
    print("  3. Check bandwidth utilization")
    print()
    print("Optimization opportunities:")
    print("  - If stochastic is slow: Use faster RNG (Philox already applied)")
    print("  - If swizzle is slow: Fuse into quantization kernel")
    print("  - If bandwidth is low: Improve kernel parallelization")


if __name__ == '__main__':
    main()
