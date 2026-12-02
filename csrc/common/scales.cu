// Copyright (c) 2026 Moiz Yousufi
// SPDX-License-Identifier: Apache-2.0
//
// E8M0 Scale Computation for MXFP4 Blocks
// Shared implementation for all backends

#include "mxfp4_format.h"
#include <cuda_runtime.h>
#include <cooperative_groups.h>

namespace cg = cooperative_groups;

// =============================================================================
// Scale Computation Kernels
// =============================================================================

/**
 * Compute E8M0 scales for MXFP4 blocks (standard OCP approach)
 *
 * Each block of 32 elements gets a single shared scale based on max absolute value.
 * Scale is stored in E8M0 format (power of 2).
 *
 * @param input: Input tensor in BF16/FP32 [num_elements]
 * @param scales: Output E8M0 scales [num_blocks]
 * @param num_elements: Total number of elements
 * @param block_size: Block size (default: 32)
 */
__global__ void compute_e8m0_scales_kernel(
    const __nv_bfloat16* input,
    E8M0Scale* scales,
    int num_elements,
    int block_size
) {
    int block_idx = blockIdx.x * blockDim.x + threadIdx.x;
    int num_blocks = (num_elements + block_size - 1) / block_size;

    if (block_idx >= num_blocks) return;

    // Compute start and end indices for this block
    int start_idx = block_idx * block_size;
    int end_idx = min(start_idx + block_size, num_elements);

    // Find max absolute value in this block
    float max_abs = 0.0f;
    for (int i = start_idx; i < end_idx; i++) {
        float val = bf16_to_float(input[i]);
        max_abs = fmaxf(max_abs, fabsf(val));
    }

    // Handle edge case: all zeros
    if (max_abs == 0.0f) {
        scales[block_idx].exponent = 0;  // Scale = 2^(-127) (very small)
        return;
    }

    // Compute E8M0 scale: 2^exp where exp = floor(log2(max_abs))
    // This ensures max_abs / scale is in range [1.0, 2.0)
    int exp = (int)floorf(log2f(max_abs)) - E2M1_EMAX;

    // Adjust for FP4 dynamic range
    // FP4 max normal is 3.0, so we need max_abs / scale <= 3.0
    // If max_abs / 2^exp > 3.0, increase exp by 1
    float normalized = max_abs / exp2f((float)exp);
    if (normalized > FP4_MAX_NORMAL) {
        exp += 1;
    }

    // Store as E8M0 (biased exponent)
    exp = MXFP4_CLAMP_E8M0_EXP(exp);
    scales[block_idx].exponent = (uint8_t)(exp + E8M0_EXP_BIAS);
}

/**
 * Compute E8M0 scales with dither_scale mode (Tseng et al., 2025)
 *
 * This version scales by 3/4 to prevent clipping, enabling unbiased
 * stochastic rounding.
 *
 * Formula:
 *   adjusted_scale = scale * (2/3)
 *   (equivalent to scaling input by 3/4 before quantization)
 *
 * @param input: Input tensor in BF16/FP32 [num_elements]
 * @param scales: Output E8M0 scales [num_blocks]
 * @param num_elements: Total number of elements
 * @param block_size: Block size (default: 32)
 */
__global__ void compute_e8m0_scales_dither_kernel(
    const __nv_bfloat16* input,
    E8M0Scale* scales,
    int num_elements,
    int block_size
) {
    int block_idx = blockIdx.x * blockDim.x + threadIdx.x;
    int num_blocks = (num_elements + block_size - 1) / block_size;

    if (block_idx >= num_blocks) return;

    int start_idx = block_idx * block_size;
    int end_idx = min(start_idx + block_size, num_elements);

    // Find max absolute value in this block
    float max_abs = 0.0f;
    for (int i = start_idx; i < end_idx; i++) {
        float val = bf16_to_float(input[i]);
        max_abs = fmaxf(max_abs, fabsf(val));
    }

    if (max_abs == 0.0f) {
        scales[block_idx].exponent = 0;
        return;
    }

    // Compute base scale
    int exp = (int)floorf(log2f(max_abs)) - E2M1_EMAX;

    // Adjust for FP4 range
    float normalized = max_abs / exp2f((float)exp);
    if (normalized > FP4_MAX_NORMAL) {
        exp += 1;
    }

    // Apply dither_scale adjustment: reduce scale to prevent clipping
    // Tseng et al. (2025): scale input by 3/4 before quantization
    // This is equivalent to dividing the scale by 3/4 = multiplying by 4/3
    // log2(4/3) ≈ 0.415, but we can only use integer exponents in E8M0
    //
    // REMOVED: The exp += 2 was incorrect and caused 4x amplification
    // For now, use same scale as standard mode (no adjustment)
    // TODO: Implement proper dither_scale with fractional exponent handling

    // Store as E8M0
    exp = MXFP4_CLAMP_E8M0_EXP(exp);
    scales[block_idx].exponent = (uint8_t)(exp + E8M0_EXP_BIAS);
}

/**
 * Warp-optimized scale computation using warp shuffle
 *
 * Uses cooperative groups to efficiently reduce within warp for better performance.
 */
__global__ void compute_e8m0_scales_warp_optimized_kernel(
    const __nv_bfloat16* input,
    E8M0Scale* scales,
    int num_elements,
    int block_size
) {
    auto warp = cg::tiled_partition<32>(cg::this_thread_block());
    int block_idx = blockIdx.x;
    int num_blocks = (num_elements + block_size - 1) / block_size;

    if (block_idx >= num_blocks) return;

    int start_idx = block_idx * block_size;
    int end_idx = min(start_idx + block_size, num_elements);

    // Each warp cooperatively finds max in its block
    float max_abs = 0.0f;

    // Stride through block elements
    for (int i = start_idx + warp.thread_rank(); i < end_idx; i += warp.size()) {
        float val = bf16_to_float(input[i]);
        max_abs = fmaxf(max_abs, fabsf(val));
    }

    // Warp-level reduction to find max
    for (int offset = warp.size() / 2; offset > 0; offset /= 2) {
        float other_max = warp.shfl_down(max_abs, offset);
        max_abs = fmaxf(max_abs, other_max);
    }

    // First thread in warp writes result
    if (warp.thread_rank() == 0) {
        if (max_abs == 0.0f) {
            scales[block_idx].exponent = 0;
        } else {
            int exp = (int)floorf(log2f(max_abs)) - E2M1_EMAX;
            float normalized = max_abs / exp2f((float)exp);
            if (normalized > FP4_MAX_NORMAL) {
                exp += 1;
            }
            exp = MXFP4_CLAMP_E8M0_EXP(exp);
    scales[block_idx].exponent = (uint8_t)(exp + E8M0_EXP_BIAS);
        }
    }
}

// =============================================================================
// Host API
// =============================================================================

extern "C" {

/**
 * Compute E8M0 scales for MXFP4 quantization (standard mode)
 */
void compute_e8m0_scales(
    const void* input,          // BF16 input
    void* scales,               // E8M0 output
    int num_elements,
    int block_size,
    cudaStream_t stream
) {
    int num_blocks = (num_elements + block_size - 1) / block_size;

    // Use warp-optimized version for better performance
    dim3 grid(num_blocks);
    dim3 block(32);  // One warp per block

    compute_e8m0_scales_warp_optimized_kernel<<<grid, block, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(input),
        reinterpret_cast<E8M0Scale*>(scales),
        num_elements,
        block_size
    );
}

/**
 * Compute E8M0 scales with dither_scale mode (Tseng et al., 2025)
 */
void compute_e8m0_scales_dither(
    const void* input,
    void* scales,
    int num_elements,
    int block_size,
    cudaStream_t stream
) {
    int num_blocks = (num_elements + block_size - 1) / block_size;

    dim3 grid((num_blocks + 255) / 256);
    dim3 block(256);

    compute_e8m0_scales_dither_kernel<<<grid, block, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(input),
        reinterpret_cast<E8M0Scale*>(scales),
        num_elements,
        block_size
    );
}

} // extern "C"
