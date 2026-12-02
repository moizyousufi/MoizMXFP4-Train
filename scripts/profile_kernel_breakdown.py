#!/usr/bin/env python3
# Copyright (c) 2026 Moiz Yousufi
# SPDX-License-Identifier: Apache-2.0
"""Profile different quantization modes to isolate bottlenecks."""

import torch
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "python"))

from mxfp4_llm.backends.blackwell import _load_cuda_kernels

# Load kernels
kernels = _load_cuda_kernels()

def benchmark(fn, warmup=5, iters=20):
    for _ in range(warmup):
        fn()

    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)

    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()

    return start.elapsed_time(end) / iters

# Test tensor (same as profiling scripts)
x = torch.randn(65536, 8192, dtype=torch.bfloat16, device='cuda')
x_flat = x.reshape(-1)
num_elements = x_flat.numel()
block_size = 32
num_blocks = (num_elements + block_size - 1) // block_size

# Allocate outputs
packed = torch.zeros((num_elements + 1) // 2, dtype=torch.uint8, device='cuda')
scales = torch.zeros(num_blocks, dtype=torch.uint8, device='cuda')
seed = 12345

print("="*70)
print("Kernel Breakdown Profiling")
print("="*70)
print(f"Input: {x.shape} = {num_elements:,} elements")
print(f"MXFP4 blocks: {num_blocks:,}")
print()

# 1. Scale computation only (no quantization)
print("1. Scale computation only:")
time_scales = benchmark(lambda: kernels.compute_e8m0_scales(x_flat, scales, block_size))
print(f"   Time: {time_scales:.2f} ms")

# 2. Stochastic quantization with pre-computed scales (old two-step)
scales_precomputed = scales.clone()
kernels.compute_e8m0_scales(x_flat, scales_precomputed, block_size)
time_quant_only = benchmark(
    lambda: kernels.quantize_mxfp4_stochastic(x_flat, packed, scales_precomputed, block_size, seed)
)
print(f"2. Stochastic quantization (pre-computed scales):")
print(f"   Time: {time_quant_only:.2f} ms")

# 3. Two-step total
time_two_step = benchmark(lambda: (
    kernels.compute_e8m0_scales(x_flat, scales, block_size),
    kernels.quantize_mxfp4_stochastic(x_flat, packed, scales, block_size, seed)
))
print(f"3. Two-step (scale + quantize):")
print(f"   Time: {time_two_step:.2f} ms")

# 4. Optimized fused kernel
time_fused = benchmark(
    lambda: kernels.quantize_stochastic_optimized(x_flat, packed, scales, block_size, seed)
)
print(f"4. Optimized fused kernel:")
print(f"   Time: {time_fused:.2f} ms")

print()
print("="*70)
print("Analysis:")
print("="*70)
print(f"Scale computation overhead:     {time_scales:.2f} ms")
print(f"Quantization-only overhead:     {time_quant_only:.2f} ms")
print(f"Two-step total:                 {time_two_step:.2f} ms")
print(f"Fused optimized:                {time_fused:.2f} ms")
print()
print(f"Fused speedup vs two-step:      {time_two_step / time_fused:.2f}x")
print(f"Fused speedup vs quant-only:    {time_quant_only / time_fused:.2f}x")
print()

# Calculate what time is spent where
if time_fused > time_scales:
    quant_overhead_fused = time_fused - time_scales
    print(f"In fused kernel:")
    print(f"  Scale computation: {time_scales:.2f} ms ({100*time_scales/time_fused:.1f}%)")
    print(f"  Quantization:      {quant_overhead_fused:.2f} ms ({100*quant_overhead_fused/time_fused:.1f}%)")
else:
    print(f"Fused kernel is faster than scale computation alone!")
    print(f"This suggests compute/memory overlap is working.")

print()
print("Bottleneck identification:")
if time_fused < time_quant_only:
    print("  ✅ Fused kernel is faster than quantization alone")
    print("  → Good compute/memory overlap")
else:
    ratio = time_fused / time_quant_only
    print(f"  ⚠️  Fused kernel is {ratio:.2f}x the quantization-only time")
    print("  → RNG or arithmetic overhead is the bottleneck")

bytes_total = num_elements * 2 + (num_elements + 1) // 2 + num_blocks
bandwidth = (bytes_total / (time_fused / 1000)) / 1e9
print(f"\nAchieved bandwidth: {bandwidth:.1f} GB/s ({100*bandwidth/8000:.2f}% of B200 peak)")
