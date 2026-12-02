// Copyright (c) 2026 Moiz Yousufi
// SPDX-License-Identifier: Apache-2.0
//
// Fast Walsh-Hadamard Transform (FWHT) for Blackwell GPUs
// Implements the Random Hadamard Transform (RHT) of Tseng et al. (2025)
//
// Complexity: O(K log K) vs O(K²) for naive Hadamard matmul
// Performance: 6-18x faster depending on K size

#ifndef HADAMARD_H
#define HADAMARD_H

#include <cuda_runtime.h>
#include <cuda_bf16.h>

// =============================================================================
// Fast Walsh-Hadamard Transform (FWHT)
// =============================================================================

/**
 * Apply Fast Walsh-Hadamard Transform to a matrix.
 *
 * Uses butterfly algorithm for O(K log K) complexity.
 *
 * Mathematical operation:
 *   output[i] = (input[i] @ H) / sqrt(K)
 * where H is the Hadamard matrix.
 *
 * @param input: Input matrix [M, K] in BF16
 * @param output: Output matrix [M, K] in BF16
 * @param M: Number of rows
 * @param K: Number of columns (must be power of 2)
 * @param stream: CUDA stream for async execution
 */
void fast_hadamard_transform(
    const __nv_bfloat16* input,
    __nv_bfloat16* output,
    int M,
    int K,
    cudaStream_t stream
);

/**
 * Apply Random Hadamard Transform (RHT) with random signs.
 *
 * This is how Tseng et al. (2025) reduce quantization variance:
 *   1. Generate random signs (±1)
 *   2. Multiply input by signs (element-wise)
 *   3. Apply FWHT
 *
 * Mathematical operation:
 *   output[i] = (input[i] · signs @ H) / sqrt(K)
 *
 * @param input: Input matrix [M, K] in BF16
 * @param output: Output matrix [M, K] in BF16
 * @param signs: Random signs [K] in float32 (values ±1)
 * @param M: Number of rows
 * @param K: Number of columns (must be power of 2)
 * @param stream: CUDA stream
 */
void random_hadamard_transform(
    const __nv_bfloat16* input,
    __nv_bfloat16* output,
    const float* signs,
    int M,
    int K,
    cudaStream_t stream
);

/**
 * In-place version of FWHT (saves memory).
 *
 * @param data: Input/output matrix [M, K] in BF16 (modified in-place)
 * @param M: Number of rows
 * @param K: Number of columns (must be power of 2)
 * @param stream: CUDA stream
 */
void fast_hadamard_transform_inplace(
    __nv_bfloat16* data,
    int M,
    int K,
    cudaStream_t stream
);

/**
 * In-place RHT (memory-efficient version).
 *
 * @param data: Input/output matrix [M, K] in BF16 (modified in-place)
 * @param signs: Random signs [K] in float32
 * @param M: Number of rows
 * @param K: Number of columns (must be power of 2)
 * @param stream: CUDA stream
 */
void random_hadamard_transform_inplace(
    __nv_bfloat16* data,
    const float* signs,
    int M,
    int K,
    cudaStream_t stream
);

#endif // HADAMARD_H
