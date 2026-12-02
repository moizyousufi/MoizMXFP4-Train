// Copyright (c) 2026 Moiz Yousufi
// SPDX-License-Identifier: Apache-2.0
//
// Native FP4 Quantization using Blackwell Hardware Instructions

#pragma once

#include <cstdint>
#include <cuda_runtime.h>

// Native FP4 quantization using Blackwell's cvt.rn.satfinite.e2m1x2.f32
//
// scale_cols > 0: write E8M0 scales directly in TMEM block-scaled swizzle layout
//   (eliminates separate to_blocked() call + HBM round-trip).
//   n_col_blocks = (scale_cols + 3) / 4.
//   Caller must allocate scales buffer at n_row_blocks * n_col_blocks * 512 bytes
//   where n_row_blocks = ceil(num_elements / 32 / scale_cols / 128).
//   For LLM dims (scale_cols divisible by 4), this equals num_elements / 32.
// scale_cols == 0: flat 1D layout, one byte per 32-element block (original).
void quantize_native_fp4_cuda(
    const void*        input,           // BF16 tensor
    void*              output,          // PackedFP4 tensor (packed 2 per byte)
    void*              scales,          // E8M0Scale tensor (flat or swizzled)
    int64_t            num_elements,    // Total number of BF16 elements
    bool               stochastic,      // Use stochastic rounding
    unsigned long long seed,            // RNG seed for stochastic mode
    uintptr_t          stream     = 0,  // CUDA stream
    int                scale_cols = 0,  // 0 = flat; >0 = swizzled TMEM layout
    int                n_col_blocks = 0 // = (scale_cols+3)/4; 0 when scale_cols==0
);

// Fused LayerNorm + MXFP4 quantization (eliminates BF16 HBM round-trip).
// ln_mean and ln_rstd [M] are saved for the LayerNorm backward pass.
//
// scale_cols > 0: write E8M0 scales directly in TMEM block-scaled swizzle layout
//   (eliminates separate to_blocked() call + HBM round-trip).
//   For the LN kernel, scale_cols = H / 32.
//   n_col_blocks = (scale_cols + 3) / 4.
//   Caller must allocate scales buffer at n_row_blocks * n_col_blocks * 512 bytes
//   where n_row_blocks = (M + 127) / 128.
// scale_cols == 0: flat row-major [M, H/32] layout (original; caller applies to_blocked).
void layernorm_quantize_fp4_cuda(
    const void*        input,            // BF16 [M, H]
    const void*        ln_weight,        // float32 [H]
    const void*        ln_bias,          // float32 [H], nullptr if no bias
    void*              fp4_out,          // PackedFP4 [M * H / 2]
    void*              scales,           // E8M0Scale (flat or swizzled)
    void*              ln_mean,          // float32 [M]
    void*              ln_rstd,          // float32 [M]
    int                M,
    int                H,
    float              eps,
    bool               stochastic,
    unsigned long long seed,
    uintptr_t          stream_ptr  = 0,
    int                scale_cols  = 0,  // 0 = flat; H/32 = swizzled TMEM layout
    int                n_col_blocks = 0  // (scale_cols+3)/4; 0 when scale_cols==0
);
