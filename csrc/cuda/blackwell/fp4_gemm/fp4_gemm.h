// Copyright (c) 2026 Moiz Yousufi
// SPDX-License-Identifier: Apache-2.0
//
// Native FP4×FP4 Matrix Multiplication using Blackwell Tensor Cores
//
// Uses CUTLASS 3.x for high-performance GEMM with FP4 (E2M1) inputs.
// Applies E8M0 scales in epilogue for correct MXFP4 block scaling.
//
// Performance: 2-3x faster than dequantize → BF16 matmul pipeline

#ifndef FP4_GEMM_H
#define FP4_GEMM_H

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>

// =============================================================================
// Native FP4×FP4 GEMM API
// =============================================================================

/**
 * Native FP4×FP4 matrix multiplication using Blackwell tensor cores.
 *
 * Computes: C[M, N] = (A[M, K] @ B[K, N]) with FP4 inputs
 *
 * Mathematical operation:
 *   C[i,j] = sum_k(A[i,k] * B[k,j]) * scale_A[i/32] * scale_B[j/32]
 *
 * This eliminates the dequantization bottleneck by using native FP4 tensor cores.
 *
 * @param A_fp4: Packed FP4 matrix [M, K/2] in uint8 (2 elements per byte)
 * @param B_fp4: Packed FP4 matrix [K, N/2] in uint8
 * @param scales_A: E8M0 scales for A [M/32] in uint8 (power-of-2)
 * @param scales_B: E8M0 scales for B [N/32] in uint8
 * @param C_bf16: Output matrix [M, N] in BF16 (allocated by caller)
 * @param M: Number of rows in A and C
 * @param K: Number of columns in A, rows in B
 * @param N: Number of columns in B and C
 * @param stream: CUDA stream for async execution
 *
 * Constraints:
 *   - M, K, N must be multiples of 32 (MXFP4 block size)
 *   - K must be power of 2 for optimal performance (not required)
 *   - All pointers must be on the same GPU device
 *
 * Performance:
 *   - 2-3x faster than quantize → dequantize → BF16 matmul
 *   - Memory bandwidth: 4x reduction vs BF16
 *   - Uses Blackwell FP4 tensor cores (4096 FP4 ops/cycle per SM)
 */
void fp4_gemm(
    const void* A_fp4,
    const void* B_fp4,
    const void* scales_A,
    const void* scales_B,
    void* C_bf16,
    int M,
    int K,
    int N,
    cudaStream_t stream
);

/**
 * Which build of the GEMM kernel fp4_gemm / fp4_gemm_axpy run: 0 "default",
 * 1 "nosrc", 2 "lean4", 3 "lean8", 4 "direct", 5 "lean8s", 6 "lean6s",
 * 7 "directs", 8 "nosrcd" (see fp4_gemm.cu). The variants differ in the kernel's
 * shared-memory and register footprint and in its tile scheduler, not in the
 * result. Data-center Blackwell only; consumer Blackwell accepts 0.
 * MXFP4_GEMM_VARIANT=<name> sets the initial one.
 */
void fp4_gemm_set_variant(int variant);
int fp4_gemm_variant();
int fp4_gemm_variant_from_name(const char* name);   /* -1 if unknown */
const char* fp4_gemm_variant_name(int variant);

/**
 * In-place accumulate: C = A @ B + beta * C, with C an existing BF16 [M, N]
 * buffer. The epilogue adds the FP32 accumulator to the buffer's contents and
 * rounds to BF16 once. beta = 0 is exactly fp4_gemm (the buffer is not read).
 */
void fp4_gemm_axpy(
    const void* A_fp4,
    const void* B_fp4,
    const void* scales_A,
    const void* scales_B,
    void* C_bf16,
    int M,
    int K,
    int N,
    float beta,
    cudaStream_t stream
);

/**
 * Batched FP4×FP4 GEMM for multiple independent matrix multiplications.
 *
 * Computes: C[b, M, N] = A[b, M, K] @ B[b, K, N] for b in [0, batch_count)
 *
 * @param A_fp4: Batched packed FP4 [batch_count, M, K/2]
 * @param B_fp4: Batched packed FP4 [batch_count, K, N/2]
 * @param scales_A: Batched E8M0 scales [batch_count, M/32]
 * @param scales_B: Batched E8M0 scales [batch_count, N/32]
 * @param C_bf16: Batched output [batch_count, M, N] in BF16
 * @param batch_count: Number of matrices to multiply
 * @param M, K, N: Matrix dimensions (same for all batches)
 * @param stream: CUDA stream
 */
void fp4_gemm_batched(
    const void* A_fp4,
    const void* B_fp4,
    const void* scales_A,
    const void* scales_B,
    void* C_bf16,
    int batch_count,
    int M,
    int K,
    int N,
    cudaStream_t stream
);

/**
 * Query optimal GEMM configuration for given matrix sizes.
 *
 * Returns recommended tile sizes and launch configuration.
 * Useful for performance tuning and debugging.
 *
 * @param M, K, N: Matrix dimensions
 * @param tile_m: Output - tile size for M dimension
 * @param tile_n: Output - tile size for N dimension
 * @param tile_k: Output - tile size for K dimension
 * @param stages: Output - number of pipeline stages
 */
void fp4_gemm_get_config(
    int M, int K, int N,
    int* tile_m, int* tile_n, int* tile_k,
    int* stages
);

/**
 * Fused GEMM + GELU activation + FP4 quantization in a single CUTLASS kernel.
 *
 * Eliminates BF16 HBM round-trips between GEMM, GELU, and the next layer's
 * quantization step. Designed for Transformer MLP blocks where GEMM output
 * feeds directly into GELU then into the next linear layer.
 *
 * Mathematical operation:
 *   D_fp4[i,j] = quantize_fp4(GELU(sum_k A[i,k] * B[k,j] * sA[i/32] * sB[j/32] + bias[j]))
 *   scales_D   = per-block E8M0 scales for D_fp4 (TMEM swizzle layout)
 *
 * Output layout:
 *   D_fp4: packed FP4 [M*N/2] bytes (2 FP4 elements per byte, E2M1 format)
 *   scales_D: E8M0 output scales in TMEM row-major swizzle layout
 *     Buffer size = n_row_blocks * n_col_blocks * 512 bytes where:
 *       n_row_blocks = (M + 127) / 128
 *       n_col_blocks = (N / 32 + 3) / 4
 *     The scales_D layout is directly compatible with the next GEMM's SFA input.
 *
 * @param A_fp4:    MXFP4 activations [M, K/2 packed] uint8
 * @param B_fp4:    MXFP4 weights [N, K/2 packed] uint8 (column-major B stored as [N, K])
 * @param scales_A: E8M0 scales for A in TMEM swizzle layout
 * @param scales_B: E8M0 scales for B in TMEM swizzle layout
 * @param D_fp4:    Output FP4 buffer [M*N/2] uint8 (allocated by caller)
 * @param scales_D: Output E8M0 scale buffer (TMEM layout, allocated by caller)
 * @param bias:     float32 per-column bias [N], or nullptr for no bias
 * @param M, K, N:  Matrix dimensions (must be multiples of 32)
 * @param stream:   CUDA stream for async execution
 */
void fp4_gemm_gelu_fp4_out(
    const void* A_fp4,
    const void* B_fp4,
    const void* scales_A,
    const void* scales_B,
    void* D_fp4,
    void* scales_D,
    const void* bias,
    int M,
    int K,
    int N,
    cudaStream_t stream
);

/**
 * Fused FP4×FP4 GEMM + FP4 quantization (no activation) — C.6 optimization.
 *
 * Eliminates BF16 HBM round-trips at layer boundaries where no activation is
 * applied between two linear layers (e.g., attention output projection, second
 * MLP linear). Saves ~2 HBM accesses vs the separate GEMM + quantize pipeline.
 *
 * Same interface as fp4_gemm_gelu_fp4_out without the GELU activation.
 */
void fp4_gemm_fp4_out(
    const void* A_fp4,
    const void* B_fp4,
    const void* scales_A,
    const void* scales_B,
    void* D_fp4,
    void* scales_D,
    const void* bias,
    int M,
    int K,
    int N,
    cudaStream_t stream
);

#endif // FP4_GEMM_H
