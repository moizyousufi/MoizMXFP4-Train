// Copyright (c) 2026 Moiz Yousufi
// SPDX-License-Identifier: Apache-2.0
//
// PyBind11 bindings for native FP4 quantization and fused LayerNorm+quantize.
// All functions use raw uintptr_t pointer arguments so Python can pass
// tensor.data_ptr() integers directly without the torch::Tensor overhead.

#include <cstdint>
#include <torch/extension.h>
#include "quantize_native_fp4.h"

// ---------------------------------------------------------------------------
// quantize_native_fp4_cuda
// ---------------------------------------------------------------------------

void quantize_native_fp4_cuda_wrapper(
    uintptr_t          input_ptr,
    uintptr_t          output_ptr,
    uintptr_t          scales_ptr,
    int64_t            num_elements,
    bool               stochastic,
    unsigned long long seed,
    uintptr_t          stream_ptr,
    int                scale_cols   = 0,  // 0 = flat; >0 = swizzled TMEM layout
    int                n_col_blocks = 0   // = (scale_cols+3)/4
) {
    quantize_native_fp4_cuda(
        reinterpret_cast<const void*>(input_ptr),
        reinterpret_cast<void*>(output_ptr),
        reinterpret_cast<void*>(scales_ptr),
        num_elements,
        stochastic,
        seed,
        stream_ptr,
        scale_cols,
        n_col_blocks
    );
}

// ---------------------------------------------------------------------------
// layernorm_quantize_fp4_cuda
//
// ln_bias_ptr == 0 means no bias (bias=False LayerNorm).
// scale_cols > 0: write E8M0 scales in TMEM swizzle layout (fused to_blocked).
//   scale_cols = H/32 for the LN kernel; n_col_blocks = (scale_cols+3)/4.
// scale_cols == 0: flat row-major [M, H/32]; caller must apply to_blocked().
// ---------------------------------------------------------------------------

void layernorm_quantize_fp4_cuda_wrapper(
    uintptr_t          input_ptr,
    uintptr_t          ln_weight_ptr,
    uintptr_t          ln_bias_ptr,    // 0 if bias=False
    uintptr_t          fp4_out_ptr,
    uintptr_t          scales_ptr,
    uintptr_t          ln_mean_ptr,
    uintptr_t          ln_rstd_ptr,
    int                M,
    int                H,
    float              eps,
    bool               stochastic,
    unsigned long long seed,
    uintptr_t          stream_ptr,
    int                scale_cols   = 0,   // 0 = flat; H/32 = swizzled TMEM
    int                n_col_blocks = 0    // (scale_cols+3)/4
) {
    layernorm_quantize_fp4_cuda(
        reinterpret_cast<const void*>(input_ptr),
        reinterpret_cast<const void*>(ln_weight_ptr),
        ln_bias_ptr ? reinterpret_cast<const void*>(ln_bias_ptr) : nullptr,
        reinterpret_cast<void*>(fp4_out_ptr),
        reinterpret_cast<void*>(scales_ptr),
        reinterpret_cast<void*>(ln_mean_ptr),
        reinterpret_cast<void*>(ln_rstd_ptr),
        M, H, eps,
        stochastic, seed, stream_ptr, scale_cols, n_col_blocks
    );
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "Native FP4 quantization and fused LayerNorm+quantize for Blackwell";

    m.def(
        "quantize_native_fp4_cuda",
        &quantize_native_fp4_cuda_wrapper,
        "Quantize to MXFP4 using native cvt.rn.satfinite.e2m1x2.f32 instruction. "
        "scale_cols > 0 writes scales in TMEM swizzle layout (fused to_blocked).",
        py::arg("input"),
        py::arg("output"),
        py::arg("scales"),
        py::arg("num_elements"),
        py::arg("stochastic"),
        py::arg("seed"),
        py::arg("stream")       = 0,
        py::arg("scale_cols")   = 0,
        py::arg("n_col_blocks") = 0
    );

    m.def(
        "layernorm_quantize_fp4_cuda",
        &layernorm_quantize_fp4_cuda_wrapper,
        "Fused LayerNorm + MXFP4 quantization: eliminates BF16 HBM round-trip. "
        "scale_cols=H/32 writes scales in TMEM swizzle layout (fused to_blocked). "
        "Returns via output pointers: fp4_out [M*H/2], scales, ln_mean [M], ln_rstd [M].",
        py::arg("input"),
        py::arg("ln_weight"),
        py::arg("ln_bias"),         // 0 if no bias
        py::arg("fp4_out"),
        py::arg("scales"),
        py::arg("ln_mean"),
        py::arg("ln_rstd"),
        py::arg("M"),
        py::arg("H"),
        py::arg("eps"),
        py::arg("stochastic"),
        py::arg("seed"),
        py::arg("stream")       = 0,
        py::arg("scale_cols")   = 0,   // 0 = flat; H/32 = swizzled
        py::arg("n_col_blocks") = 0    // (scale_cols+3)/4
    );
}
