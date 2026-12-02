// Copyright (c) 2026 Moiz Yousufi
// SPDX-License-Identifier: Apache-2.0
//
// MXFP4 Dequantization for Blackwell GPUs
// Converts packed FP4 + E8M0 scales back to BF16.
//
// Matmul pipeline:
//   BF16 → quantize_mxfp4 → PackedFP4 + E8M0Scale → dequantize_mxfp4 → BF16 → cuBLAS GEMM
//
// The quantize → dequantize round-trip introduces controlled MXFP4 quantization
// noise. Stochastic rounding makes the estimate unbiased (the training recipe of Tseng et al., 2025).
//
// Future: Replace the cuBLAS GEMM step with a native FP4 CUTLASS kernel to use
// Blackwell FP4 tensor cores directly, eliminating the dequantize step entirely.

#include "../../common/mxfp4_format.h"
#include <cuda_runtime.h>

// =============================================================================
// Dequantization Kernel
// =============================================================================

/**
 * Dequantize packed MXFP4 back to BF16.
 *
 * Each thread handles a pair of elements (one packed byte) for coalesced
 * memory access, consistent with the quantize kernels.
 *
 * @param input: Packed FP4 [num_elements / 2]
 * @param scales: E8M0 scales [num_blocks]
 * @param output: BF16 output [num_elements]
 * @param num_elements: Total number of elements
 * @param block_size: MXFP4 block size (32)
 */
__global__ void dequantize_mxfp4_kernel(
    const PackedFP4* input,
    const E8M0Scale* scales,
    __nv_bfloat16* output,
    int num_elements,
    int block_size
) {
    int pair_idx = blockIdx.x * blockDim.x + threadIdx.x;
    int idx0 = pair_idx * 2;
    int idx1 = idx0 + 1;

    if (idx0 >= num_elements) return;

    // Load one packed byte
    uint8_t packed = input[pair_idx].data;
    uint8_t fp4_0 = (packed >> 4) & 0x0F;  // elem0 (upper nibble)
    uint8_t fp4_1 = packed & 0x0F;          // elem1 (lower nibble)

    // Decode FP4 to float and apply E8M0 block scale
    // NOTE: No 4/3 scale-back here - that's applied separately in matmul() for dither_scale mode
    // This keeps dequantization mode-agnostic
    int block_idx0 = idx0 / block_size;
    float scale0 = scales[block_idx0].to_float();
    output[idx0] = float_to_bf16(fp4_e2m1_to_float(fp4_0) * scale0);

    // Element 1 (may not exist if num_elements is odd)
    if (idx1 < num_elements) {
        int block_idx1 = idx1 / block_size;
        float scale1 = scales[block_idx1].to_float();
        output[idx1] = float_to_bf16(fp4_e2m1_to_float(fp4_1) * scale1);
    }
}

// =============================================================================
// Host API
// =============================================================================

extern "C" {

/**
 * Dequantize packed MXFP4 tensor back to BF16.
 */
void dequantize_mxfp4(
    const void* packed_fp4,     // PackedFP4 [num_elements / 2]
    const void* scales,         // E8M0Scale [num_blocks]
    void* output,               // BF16 output [num_elements]
    int num_elements,
    int block_size,
    cudaStream_t stream
) {
    int num_pairs = (num_elements + 1) / 2;

    dim3 grid((num_pairs + 255) / 256);
    dim3 block(256);

    dequantize_mxfp4_kernel<<<grid, block, 0, stream>>>(
        reinterpret_cast<const PackedFP4*>(packed_fp4),
        reinterpret_cast<const E8M0Scale*>(scales),
        reinterpret_cast<__nv_bfloat16*>(output),
        num_elements,
        block_size
    );
}

} // extern "C"
