// Copyright (c) 2026 Moiz Yousufi
// SPDX-License-Identifier: Apache-2.0
//
// Fast Walsh-Hadamard Transform (FWHT) Implementation
// Butterfly algorithm: O(K log K) complexity

#include "hadamard.h"
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdio>

// =============================================================================
// Utility Functions
// =============================================================================

__device__ __forceinline__ float bf16_to_float(__nv_bfloat16 val) {
    return __bfloat162float(val);
}

__device__ __forceinline__ __nv_bfloat16 float_to_bf16(float val) {
    return __float2bfloat16(val);
}

// Check if K is power of 2
__host__ __device__ inline bool is_power_of_2(int K) {
    return (K > 0) && ((K & (K - 1)) == 0);
}

// =============================================================================
// FWHT Kernel (In-Place, Per-Row)
// =============================================================================

/**
 * Fast Walsh-Hadamard Transform using butterfly algorithm.
 *
 * Algorithm:
 *   For each row, apply log2(K) butterfly stages.
 *   Each stage doubles the stride and combines pairs.
 *
 * Complexity: O(K log K) per row, O(M*K log K) total
 *
 * Memory: Uses shared memory for coalesced access
 */
__global__ void fwht_kernel(
    const __nv_bfloat16* __restrict__ input,
    __nv_bfloat16* __restrict__ output,
    int M,
    int K
) {
    // Each block processes one row
    int row = blockIdx.x;
    if (row >= M) return;

    // Shared memory for this row (32 KB / sizeof(float) = 8192 elements max)
    extern __shared__ float shared_data[];

    // Load row into shared memory (coalesced)
    int tid = threadIdx.x;
    int num_threads = blockDim.x;

    for (int i = tid; i < K; i += num_threads) {
        shared_data[i] = bf16_to_float(input[row * K + i]);
    }
    __syncthreads();

    // Butterfly algorithm: log2(K) stages
    for (int stride = 1; stride < K; stride *= 2) {
        // Each thread handles multiple pairs
        for (int i = tid; i < K / 2; i += num_threads) {
            // Compute which pair this thread handles
            int pair_block = i / stride;       // Which block of pairs
            int pair_offset = i % stride;      // Offset within block

            int idx0 = pair_block * (stride * 2) + pair_offset;
            int idx1 = idx0 + stride;

            // Butterfly operation
            float a = shared_data[idx0];
            float b = shared_data[idx1];

            shared_data[idx0] = a + b;
            shared_data[idx1] = a - b;
        }
        __syncthreads();
    }

    // Normalize by 1/sqrt(K)
    float norm = rsqrtf((float)K);

    // Write back to global memory
    for (int i = tid; i < K; i += num_threads) {
        output[row * K + i] = float_to_bf16(shared_data[i] * norm);
    }
}

// =============================================================================
// RHT Kernel (FWHT + Random Signs)
// =============================================================================

/**
 * Random Hadamard Transform = random signs + FWHT.
 *
 * Variance reduction as in Tseng et al. (2025):
 *   1. Multiply by random ±1 signs (decorrelates input)
 *   2. Apply FWHT
 */
__global__ void rht_kernel(
    const __nv_bfloat16* __restrict__ input,
    __nv_bfloat16* __restrict__ output,
    const float* __restrict__ signs,
    int M,
    int K
) {
    int row = blockIdx.x;
    if (row >= M) return;

    extern __shared__ float shared_data[];

    int tid = threadIdx.x;
    int num_threads = blockDim.x;

    // Load row and apply random signs
    for (int i = tid; i < K; i += num_threads) {
        float val = bf16_to_float(input[row * K + i]);
        shared_data[i] = val * signs[i];  // Apply random sign
    }
    __syncthreads();

    // Butterfly algorithm (same as FWHT)
    for (int stride = 1; stride < K; stride *= 2) {
        for (int i = tid; i < K / 2; i += num_threads) {
            int pair_block = i / stride;
            int pair_offset = i % stride;

            int idx0 = pair_block * (stride * 2) + pair_offset;
            int idx1 = idx0 + stride;

            float a = shared_data[idx0];
            float b = shared_data[idx1];

            shared_data[idx0] = a + b;
            shared_data[idx1] = a - b;
        }
        __syncthreads();
    }

    // Normalize
    float norm = rsqrtf((float)K);

    for (int i = tid; i < K; i += num_threads) {
        output[row * K + i] = float_to_bf16(shared_data[i] * norm);
    }
}

// =============================================================================
// In-Place Kernels
// =============================================================================

__global__ void fwht_inplace_kernel(
    __nv_bfloat16* __restrict__ data,
    int M,
    int K
) {
    int row = blockIdx.x;
    if (row >= M) return;

    extern __shared__ float shared_data[];

    int tid = threadIdx.x;
    int num_threads = blockDim.x;

    // Load from global
    for (int i = tid; i < K; i += num_threads) {
        shared_data[i] = bf16_to_float(data[row * K + i]);
    }
    __syncthreads();

    // Butterfly
    for (int stride = 1; stride < K; stride *= 2) {
        for (int i = tid; i < K / 2; i += num_threads) {
            int pair_block = i / stride;
            int pair_offset = i % stride;

            int idx0 = pair_block * (stride * 2) + pair_offset;
            int idx1 = idx0 + stride;

            float a = shared_data[idx0];
            float b = shared_data[idx1];

            shared_data[idx0] = a + b;
            shared_data[idx1] = a - b;
        }
        __syncthreads();
    }

    // Normalize and write back
    float norm = rsqrtf((float)K);
    for (int i = tid; i < K; i += num_threads) {
        data[row * K + i] = float_to_bf16(shared_data[i] * norm);
    }
}

__global__ void rht_inplace_kernel(
    __nv_bfloat16* __restrict__ data,
    const float* __restrict__ signs,
    int M,
    int K
) {
    int row = blockIdx.x;
    if (row >= M) return;

    extern __shared__ float shared_data[];

    int tid = threadIdx.x;
    int num_threads = blockDim.x;

    // Load and apply signs
    for (int i = tid; i < K; i += num_threads) {
        float val = bf16_to_float(data[row * K + i]);
        shared_data[i] = val * signs[i];
    }
    __syncthreads();

    // Butterfly
    for (int stride = 1; stride < K; stride *= 2) {
        for (int i = tid; i < K / 2; i += num_threads) {
            int pair_block = i / stride;
            int pair_offset = i % stride;

            int idx0 = pair_block * (stride * 2) + pair_offset;
            int idx1 = idx0 + stride;

            float a = shared_data[idx0];
            float b = shared_data[idx1];

            shared_data[idx0] = a + b;
            shared_data[idx1] = a - b;
        }
        __syncthreads();
    }

    // Normalize and write back
    float norm = rsqrtf((float)K);
    for (int i = tid; i < K; i += num_threads) {
        data[row * K + i] = float_to_bf16(shared_data[i] * norm);
    }
}

// =============================================================================
// Host API
// =============================================================================

void fast_hadamard_transform(
    const __nv_bfloat16* input,
    __nv_bfloat16* output,
    int M,
    int K,
    cudaStream_t stream
) {
    // Validate K is power of 2
    if (!is_power_of_2(K)) {
        printf("ERROR: K=%d must be power of 2 for FWHT\n", K);
        return;
    }

    // Launch configuration
    dim3 grid(M);  // One block per row
    dim3 block(256);  // 256 threads per block
    size_t shared_mem = K * sizeof(float);

    // Check shared memory limit (48 KB on most GPUs)
    if (shared_mem > 48 * 1024) {
        printf("WARNING: K=%d requires %zu KB shared memory (may fail on some GPUs)\n",
               K, shared_mem / 1024);
    }

    fwht_kernel<<<grid, block, shared_mem, stream>>>(input, output, M, K);
}

void random_hadamard_transform(
    const __nv_bfloat16* input,
    __nv_bfloat16* output,
    const float* signs,
    int M,
    int K,
    cudaStream_t stream
) {
    if (!is_power_of_2(K)) {
        printf("ERROR: K=%d must be power of 2 for RHT\n", K);
        return;
    }

    dim3 grid(M);
    dim3 block(256);
    size_t shared_mem = K * sizeof(float);

    if (shared_mem > 48 * 1024) {
        printf("WARNING: K=%d requires %zu KB shared memory\n", K, shared_mem / 1024);
    }

    rht_kernel<<<grid, block, shared_mem, stream>>>(input, output, signs, M, K);
}

void fast_hadamard_transform_inplace(
    __nv_bfloat16* data,
    int M,
    int K,
    cudaStream_t stream
) {
    if (!is_power_of_2(K)) {
        printf("ERROR: K=%d must be power of 2 for FWHT\n", K);
        return;
    }

    dim3 grid(M);
    dim3 block(256);
    size_t shared_mem = K * sizeof(float);

    fwht_inplace_kernel<<<grid, block, shared_mem, stream>>>(data, M, K);
}

void random_hadamard_transform_inplace(
    __nv_bfloat16* data,
    const float* signs,
    int M,
    int K,
    cudaStream_t stream
) {
    if (!is_power_of_2(K)) {
        printf("ERROR: K=%d must be power of 2 for RHT\n", K);
        return;
    }

    dim3 grid(M);
    dim3 block(256);
    size_t shared_mem = K * sizeof(float);

    rht_inplace_kernel<<<grid, block, shared_mem, stream>>>(data, signs, M, K);
}
