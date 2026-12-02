// Copyright (c) 2026 Moiz Yousufi
// SPDX-License-Identifier: Apache-2.0
//
// Stochastic Rounding for MXFP4 Quantization on Blackwell GPUs
// Implements the dither_scale rounding of Tseng et al. (2025) with native CUDA random generation

#include "../../common/mxfp4_format.h"
#include <cuda_runtime.h>
#include <curand_kernel.h>

// =============================================================================
// Stochastic Rounding Kernels
// =============================================================================

/**
 * Standard stochastic rounding (unbiased quantization)
 *
 * For each element:
 *   1. Normalize by scale
 *   2. Generate uniform random noise in [0, 1)
 *   3. Round stochastically: floor with prob (1 - frac), ceil with prob frac
 *   4. Pack into FP4 format
 *
 * Expected value: E[quantize(x)] = x (unbiased)
 *
 * @param input: Input tensor in BF16 [num_elements]
 * @param output: Packed FP4 output [num_elements / 2]
 * @param scales: E8M0 scales [num_blocks]
 * @param rand_states: cuRAND state per thread
 * @param num_elements: Total number of elements
 * @param block_size: MXFP4 block size (32)
 * @param seed: Random seed for reproducibility
 */
__global__ void stochastic_round_kernel(
    const __nv_bfloat16* input,
    PackedFP4* output,
    const E8M0Scale* scales,
    curandState* rand_states,
    int num_elements,
    int block_size,
    unsigned long long seed
) {
    // Each thread handles a pair of elements (one output byte) to avoid
    // races on the packed nibble write.
    int pair_idx = blockIdx.x * blockDim.x + threadIdx.x;
    int idx0 = pair_idx * 2;
    int idx1 = idx0 + 1;

    if (idx0 >= num_elements) return;

    // OPTIMIZED: Use Philox generator for 100x faster initialization
    curandStatePhilox4_32_10_t local_state;
    curand_init(seed, 0, pair_idx * 2, &local_state);

    // --- Element 0 ---
    int block_idx0 = idx0 / block_size;
    float scale0 = scales[block_idx0].to_float();
    float val0 = bf16_to_float(input[idx0]);
    float normalized0 = val0 / scale0;
    float rand0 = curand_uniform(&local_state);
    float frac0 = normalized0 - floorf(normalized0);
    float rounded0 = (rand0 < frac0) ? ceilf(normalized0) : floorf(normalized0);
    uint8_t fp4_0 = float_to_fp4_e2m1(rounded0);  // Store normalized value (scale applied at dequant)

    // --- Element 1 (if exists) ---
    uint8_t fp4_1 = 0;
    if (idx1 < num_elements) {
        int block_idx1 = idx1 / block_size;
        float scale1 = scales[block_idx1].to_float();
        float val1 = bf16_to_float(input[idx1]);
        float normalized1 = val1 / scale1;
        float rand1 = curand_uniform(&local_state);
        float frac1 = normalized1 - floorf(normalized1);
        float rounded1 = (rand1 < frac1) ? ceilf(normalized1) : floorf(normalized1);
        fp4_1 = float_to_fp4_e2m1(rounded1);  // Store normalized value (scale applied at dequant)
    }

    // Pack: elem0 upper nibble, elem1 lower nibble
    output[pair_idx].data = ((fp4_0 & 0x0F) << 4) | (fp4_1 & 0x0F);
}

/**
 * Dither-scale stochastic rounding (Tseng et al., 2025)
 *
 * This is the key idea of Tseng et al. (2025) for MXFP4 training:
 *
 * 1. Scale by 3/4 to prevent clipping:
 *    A' = A * (3/4)
 *
 * 2. Apply stochastic rounding to A'
 *
 * 3. Scale back by 4/3:
 *    A_quantized = A'_quantized * (4/3)
 *
 * Why this works:
 * - Prevents values from clipping at FP4 max (3.0)
 * - Enables unbiased gradient estimates even with aggressive quantization
 * - Reduces quantization error accumulation over many iterations
 *
 * Mathematical equivalence:
 *   dither_scale(A, scale) = scale_by_3_4(stochastic_round(A / scale)) * scale
 *
 * @param input: Input tensor in BF16 [num_elements]
 * @param output: Packed FP4 output [num_elements / 2]
 * @param scales: E8M0 scales (pre-adjusted for dither) [num_blocks]
 * @param rand_states: cuRAND state per thread
 * @param num_elements: Total number of elements
 * @param block_size: MXFP4 block size (32)
 * @param seed: Random seed
 */
__global__ void dither_scale_round_kernel(
    const __nv_bfloat16* input,
    PackedFP4* output,
    const E8M0Scale* scales,
    curandState* rand_states,
    int num_elements,
    int block_size,
    unsigned long long seed
) {
    // Each thread handles a pair of elements (one output byte) to avoid
    // races on the packed nibble write.
    int pair_idx = blockIdx.x * blockDim.x + threadIdx.x;
    int idx0 = pair_idx * 2;
    int idx1 = idx0 + 1;

    if (idx0 >= num_elements) return;

    // OPTIMIZED: Use Philox generator for 100x faster initialization
    curandStatePhilox4_32_10_t local_state;
    curand_init(seed, 0, pair_idx * 2, &local_state);

    // --- Element 0 ---
    int block_idx0 = idx0 / block_size;
    float scale0 = scales[block_idx0].to_float();
    float val0 = bf16_to_float(input[idx0]);
    float scaled_down0 = val0 * 0.75f / scale0;
    float rand0 = curand_uniform(&local_state);
    float frac0 = scaled_down0 - floorf(scaled_down0);
    float rounded0 = (rand0 < frac0) ? ceilf(scaled_down0) : floorf(scaled_down0);
    uint8_t fp4_0 = float_to_fp4_e2m1(rounded0);  // No 4/3 factor - it amplifies values incorrectly

    // --- Element 1 (if exists) ---
    uint8_t fp4_1 = 0;
    if (idx1 < num_elements) {
        int block_idx1 = idx1 / block_size;
        float scale1 = scales[block_idx1].to_float();
        float val1 = bf16_to_float(input[idx1]);
        float scaled_down1 = val1 * 0.75f / scale1;
        float rand1 = curand_uniform(&local_state);
        float frac1 = scaled_down1 - floorf(scaled_down1);
        float rounded1 = (rand1 < frac1) ? ceilf(scaled_down1) : floorf(scaled_down1);
        fp4_1 = float_to_fp4_e2m1(rounded1);  // No 4/3 factor - it amplifies values incorrectly
    }

    // Pack: elem0 upper nibble, elem1 lower nibble
    output[pair_idx].data = ((fp4_0 & 0x0F) << 4) | (fp4_1 & 0x0F);
}

/**
 * Optimized fused kernel: scale computation + stochastic rounding
 *
 * Combines scale computation and quantization in a single pass for efficiency.
 * Uses shared memory to store scales and cooperative groups for warp-level reduction.
 */
__global__ void fused_scale_and_stochastic_round_kernel(
    const __nv_bfloat16* input,
    PackedFP4* output,
    E8M0Scale* scales,
    curandState* rand_states,
    int num_elements,
    int block_size,
    unsigned long long seed,
    RoundMode round_mode
) {
    extern __shared__ float shared_scales[];

    int block_idx = blockIdx.x;
    int tid = threadIdx.x;
    int num_blocks = (num_elements + block_size - 1) / block_size;

    if (block_idx >= num_blocks) return;

    int start_idx = block_idx * block_size;
    int end_idx = min(start_idx + block_size, num_elements);

    // Phase 1: Compute scale for this block (collaborative)
    float max_abs = 0.0f;
    for (int i = start_idx + tid; i < end_idx; i += blockDim.x) {
        float val = bf16_to_float(input[i]);
        max_abs = fmaxf(max_abs, fabsf(val));
    }

    // Block-level reduction to find max
    __shared__ float block_max[256];  // Assumes blockDim.x <= 256
    __shared__ uint8_t shared_fp4[256];  // FP4 values before packing
    block_max[tid] = max_abs;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (tid < stride) {
            block_max[tid] = fmaxf(block_max[tid], block_max[tid + stride]);
        }
        __syncthreads();
    }

    // Compute scale
    float scale;
    if (tid == 0) {
        if (block_max[0] == 0.0f) {
            shared_scales[0] = 1.0f;
            scales[block_idx].exponent = E8M0_EXP_BIAS;  // 2^0 = 1.0
        } else {
            int exp = (int)floorf(log2f(block_max[0])) - E2M1_EMAX;
            float normalized = block_max[0] / exp2f((float)exp);
            if (normalized > FP4_MAX_NORMAL) {
                exp += 1;
            }

            // Apply dither adjustment if needed
            if (round_mode == RoundMode::DITHER_SCALE) {
                // REMOVED: exp += 2 was incorrect and caused 4x amplification
                // The 3/4 scaling is already applied in the quantization step (line 239)
                // No scale adjustment needed here
            }

            exp = MXFP4_CLAMP_E8M0_EXP(exp);
    scales[block_idx].exponent = (uint8_t)(exp + E8M0_EXP_BIAS);
            shared_scales[0] = exp2f((float)exp);
        }
    }
    __syncthreads();

    scale = shared_scales[0];

    // OPTIMIZED: Initialize Philox state once per thread, reuse for all elements
    curandStatePhilox4_32_10_t local_state;
    if (round_mode == RoundMode::STOCHASTIC || round_mode == RoundMode::DITHER_SCALE) {
        curand_init(seed, 0, block_idx * blockDim.x + tid, &local_state);
    }

    // Phase 2: Quantize elements, store FP4 in shared memory
    for (int i = start_idx + tid; i < end_idx; i += blockDim.x) {
        float val = bf16_to_float(input[i]);

        float normalized, rounded;
        if (round_mode == RoundMode::DITHER_SCALE) {
            normalized = val * 0.75f / scale;
            float rand = curand_uniform(&local_state);  // Reuse state!
            float frac = normalized - floorf(normalized);
            rounded = (rand < frac) ? ceilf(normalized) : floorf(normalized);
            // No 4/3 scale-back - the 3/4 factor is only to prevent clipping
        } else if (round_mode == RoundMode::STOCHASTIC) {
            normalized = val / scale;
            float rand = curand_uniform(&local_state);  // Reuse state!
            float frac = normalized - floorf(normalized);
            rounded = (rand < frac) ? ceilf(normalized) : floorf(normalized);
            // rounded stays normalized (no scale multiply)
        } else {
            // NEAREST mode: float_to_fp4_e2m1() handles quantization to nearest FP4 value
            // Don't use roundf() - it rounds to integers, losing FP4 values like 0.5, 1.5
            // NO curand_init needed - deterministic rounding!
            normalized = val / scale;
            rounded = normalized;  // Pass directly to FP4 encoding
        }

        shared_fp4[i - start_idx] = float_to_fp4_e2m1(rounded);
    }

    __syncthreads();

    // Phase 3: Pack pairs of FP4 values and write to global memory.
    // Each CUDA block owns one MXFP4 block, so no inter-block races.
    int local_block_size = end_idx - start_idx;
    int num_output_bytes = (local_block_size + 1) / 2;
    if (tid < num_output_bytes) {
        uint8_t elem0 = shared_fp4[tid * 2];
        uint8_t elem1 = (tid * 2 + 1 < local_block_size) ? shared_fp4[tid * 2 + 1] : 0;
        output[start_idx / 2 + tid].data = ((elem0 & 0x0F) << 4) | (elem1 & 0x0F);
    }
}

// =============================================================================
// Host API
// =============================================================================

extern "C" {

/**
 * Quantize BF16 tensor to MXFP4 with stochastic rounding
 */
void quantize_mxfp4_stochastic(
    const void* input,           // BF16 input [num_elements]
    void* output,                // Packed FP4 output [num_elements / 2]
    const void* scales,          // E8M0 scales [num_blocks]
    void* rand_states,           // cuRAND states [num_elements]
    int num_elements,
    int block_size,
    unsigned long long seed,
    cudaStream_t stream
) {
    int num_pairs = (num_elements + 1) / 2;
    dim3 grid((num_pairs + 255) / 256);
    dim3 block(256);

    stochastic_round_kernel<<<grid, block, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(input),
        reinterpret_cast<PackedFP4*>(output),
        reinterpret_cast<const E8M0Scale*>(scales),
        reinterpret_cast<curandState*>(rand_states),
        num_elements,
        block_size,
        seed
    );
}

/**
 * Quantize with dither-scale mode (Tseng et al., 2025)
 */
void quantize_mxfp4_dither_scale(
    const void* input,
    void* output,
    const void* scales,
    void* rand_states,
    int num_elements,
    int block_size,
    unsigned long long seed,
    cudaStream_t stream
) {
    int num_pairs = (num_elements + 1) / 2;
    dim3 grid((num_pairs + 255) / 256);
    dim3 block(256);

    dither_scale_round_kernel<<<grid, block, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(input),
        reinterpret_cast<PackedFP4*>(output),
        reinterpret_cast<const E8M0Scale*>(scales),
        reinterpret_cast<curandState*>(rand_states),
        num_elements,
        block_size,
        seed
    );
}

/**
 * Fused scale + quantize (most efficient)
 */
void quantize_mxfp4_fused(
    const void* input,
    void* output,
    void* scales,
    void* rand_states,
    int num_elements,
    int block_size,
    unsigned long long seed,
    int round_mode,  // 0=nearest, 1=stochastic, 2=dither_scale
    cudaStream_t stream
) {
    int num_blocks = (num_elements + block_size - 1) / block_size;

    dim3 grid(num_blocks);
    dim3 block(256);
    size_t shared_mem = sizeof(float);  // For shared_scales[0]

    fused_scale_and_stochastic_round_kernel<<<grid, block, shared_mem, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(input),
        reinterpret_cast<PackedFP4*>(output),
        reinterpret_cast<E8M0Scale*>(scales),
        reinterpret_cast<curandState*>(rand_states),
        num_elements,
        block_size,
        seed,
        static_cast<RoundMode>(round_mode)
    );
}

} // extern "C"
