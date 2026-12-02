// Copyright (c) 2026 Moiz Yousufi
// SPDX-License-Identifier: Apache-2.0
//
// Python bindings for Blackwell MXFP4 CUDA kernels
// Wraps CUDA functions to accept torch::Tensor and handle internal allocations

#include <torch/extension.h>
#include <ATen/CPUGeneratorImpl.h>
#include <limits>
#include <mutex>
#include <c10/cuda/CUDAStream.h>
#include <curand_kernel.h>

// =============================================================================
// Forward declarations of CUDA functions (defined in scales.cu, stochastic_round.cu)
// =============================================================================

extern "C" {

void compute_e8m0_scales(
    const void* input, void* scales,
    int num_elements, int block_size, cudaStream_t stream);

void compute_e8m0_scales_dither(
    const void* input, void* scales,
    int num_elements, int block_size, cudaStream_t stream);

void quantize_mxfp4_stochastic(
    const void* input, void* output, const void* scales, void* rand_states,
    int num_elements, int block_size, unsigned long long seed, cudaStream_t stream);

void quantize_mxfp4_dither_scale(
    const void* input, void* output, const void* scales, void* rand_states,
    int num_elements, int block_size, unsigned long long seed, cudaStream_t stream);

void quantize_mxfp4_fused(
    const void* input, void* output, void* scales, void* rand_states,
    int num_elements, int block_size, unsigned long long seed,
    int round_mode, cudaStream_t stream);

void dequantize_mxfp4(
    const void* packed_fp4, const void* scales, void* output,
    int num_elements, int block_size, cudaStream_t stream);

// Ultra-optimized stochastic quantization (Phase 2 optimization - 16x faster!)
void launch_quantize_stochastic_optimized(
    const void* input,
    void* output,
    void* scales,
    int64_t num_elements,
    int block_size,
    unsigned long long seed,
    cudaStream_t stream
);

} // extern "C"

// =============================================================================
// Forward declarations of FWHT functions (defined in hadamard/fwht.cu)
// =============================================================================

#include <cuda_bf16.h>

void fast_hadamard_transform(
    const __nv_bfloat16* input,
    __nv_bfloat16* output,
    int M,
    int K,
    cudaStream_t stream
);

void random_hadamard_transform(
    const __nv_bfloat16* input,
    __nv_bfloat16* output,
    const float* signs,
    int M,
    int K,
    cudaStream_t stream
);

void fast_hadamard_transform_inplace(
    __nv_bfloat16* data,
    int M,
    int K,
    cudaStream_t stream
);

void random_hadamard_transform_inplace(
    __nv_bfloat16* data,
    const float* signs,
    int M,
    int K,
    cudaStream_t stream
);

// =============================================================================
// Forward declarations of FP4 GEMM functions (defined in fp4_gemm/fp4_gemm.cu)
// =============================================================================

extern "C" {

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

void fp4_gemm_set_variant(int variant);
int fp4_gemm_variant();
int fp4_gemm_variant_from_name(const char* name);
const char* fp4_gemm_variant_name(int variant);
void fp4_gemm_set_schedule(int raster, int swizzle);
void fp4_gemm_schedule(int* raster, int* swizzle);
int fp4_gemm_raster_from_name(const char* name);
const char* fp4_gemm_raster_name(int raster);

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

// Optimized quantization (Phase 2)
void quantize_mxfp4_optimized(
    const void* input,
    void* output,
    void* scales,
    int64_t num_elements,
    int block_size,
    cudaStream_t stream
);

// Dual-output quantization (backward grad_weight optimization)
void quantize_dual_output_fp4_cuda(
    const void* input,
    void* output_A,
    void* scales_A,
    void* output_B,
    void* scales_B,
    int M,
    int N,
    int n_col_blk_A,
    int n_col_blk_B,
    bool stoch_A,
    bool stoch_B,
    unsigned long long seed,
    bool use_generator,
    uintptr_t stream_ptr,
    bool rht,
    bool gelu,
    const void* pre_act
);

// Dual-output kernel selection (quantize_dual_output_v4.cu)
void mxfp4_dual_set_kernel(int version);
void mxfp4_dual_set_sr(int mode);
void mxfp4_dual_set_gelu(int mode);
void mxfp4_dual_set_gelu_stage(int mode);
int  mxfp4_dual_gelu_stage();
void mxfp4_dual_act_reference(const void* input, const void* pre_act, void* output,
                              long long n, uintptr_t stream_ptr);
int  mxfp4_dual_config();

// TMEM scale swizzle (Phase B)
void launch_to_blocked(
    const void* input,
    void* output,
    int rows,
    int cols,
    cudaStream_t stream
);

} // extern "C"

// =============================================================================
// Reusable curandState buffer
//
// curandState is 48 bytes per element — too large to allocate from Python
// as a uint8 tensor. We manage a single reusable device buffer here that
// grows as needed.
// =============================================================================

static curandState* g_rand_states = nullptr;
static int g_rand_states_capacity = 0;

static curandState* ensure_rand_states(int num_elements) {
    if (num_elements <= g_rand_states_capacity) {
        return g_rand_states;
    }
    if (g_rand_states) {
        cudaFree(g_rand_states);
    }
    cudaError_t err = cudaMalloc(
        reinterpret_cast<void**>(&g_rand_states),
        static_cast<size_t>(num_elements) * sizeof(curandState)
    );
    TORCH_CHECK(err == cudaSuccess,
        "cudaMalloc failed for curandState buffer: ", cudaGetErrorString(err));
    g_rand_states_capacity = num_elements;
    return g_rand_states;
}

// =============================================================================
// Python-facing wrappers
// =============================================================================

torch::Tensor py_compute_e8m0_scales(
    torch::Tensor input,
    torch::Tensor scales,
    int block_size
) {
    TORCH_CHECK(input.is_cuda(), "input must be a CUDA tensor");
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(input.device().index()).stream();

    compute_e8m0_scales(
        input.data_ptr(), scales.data_ptr(),
        static_cast<int>(input.numel()), block_size, stream);

    return scales;
}

torch::Tensor py_compute_e8m0_scales_dither(
    torch::Tensor input,
    torch::Tensor scales,
    int block_size
) {
    TORCH_CHECK(input.is_cuda(), "input must be a CUDA tensor");
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(input.device().index()).stream();

    compute_e8m0_scales_dither(
        input.data_ptr(), scales.data_ptr(),
        static_cast<int>(input.numel()), block_size, stream);

    return scales;
}

torch::Tensor py_quantize_mxfp4_stochastic(
    torch::Tensor input,
    torch::Tensor output,
    torch::Tensor scales,
    int block_size,
    unsigned long long seed
) {
    TORCH_CHECK(input.is_cuda(), "input must be a CUDA tensor");

    int num_elements = static_cast<int>(input.numel());
    curandState* rand_states = ensure_rand_states(num_elements);
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(input.device().index()).stream();

    quantize_mxfp4_stochastic(
        input.data_ptr(), output.data_ptr(), scales.data_ptr(),
        rand_states, num_elements, block_size, seed, stream);

    return output;
}

torch::Tensor py_quantize_mxfp4_dither_scale(
    torch::Tensor input,
    torch::Tensor output,
    torch::Tensor scales,
    int block_size,
    unsigned long long seed
) {
    TORCH_CHECK(input.is_cuda(), "input must be a CUDA tensor");

    int num_elements = static_cast<int>(input.numel());
    curandState* rand_states = ensure_rand_states(num_elements);
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(input.device().index()).stream();

    quantize_mxfp4_dither_scale(
        input.data_ptr(), output.data_ptr(), scales.data_ptr(),
        rand_states, num_elements, block_size, seed, stream);

    return output;
}

torch::Tensor py_quantize_mxfp4_fused(
    torch::Tensor input,
    torch::Tensor output,
    torch::Tensor scales,
    int block_size,
    unsigned long long seed,
    int round_mode
) {
    TORCH_CHECK(input.is_cuda(), "input must be a CUDA tensor");

    int num_elements = static_cast<int>(input.numel());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(input.device().index()).stream();

    // Fused kernel uses a local curandState per thread — does not read rand_states.
    quantize_mxfp4_fused(
        input.data_ptr(), output.data_ptr(), scales.data_ptr(),
        nullptr, num_elements, block_size, seed, round_mode, stream);

    return output;
}

torch::Tensor py_dequantize_mxfp4(
    torch::Tensor packed_fp4,
    torch::Tensor scales,
    int num_elements,
    int block_size
) {
    TORCH_CHECK(packed_fp4.is_cuda(), "packed_fp4 must be a CUDA tensor");

    torch::Tensor output = torch::zeros(
        {num_elements},
        torch::dtype(torch::kBFloat16).device(packed_fp4.device())
    );

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(packed_fp4.device().index()).stream();

    dequantize_mxfp4(
        packed_fp4.data_ptr(), scales.data_ptr(), output.data_ptr(),
        num_elements, block_size, stream);

    return output;
}

/**
 * Optimized quantization (Phase 2): 5-10x faster.
 */
std::tuple<torch::Tensor, torch::Tensor> py_quantize_mxfp4_optimized(
    torch::Tensor input,
    int block_size
) {
    TORCH_CHECK(input.is_cuda(), "input must be a CUDA tensor");
    TORCH_CHECK(input.dtype() == torch::kBFloat16, "input must be BF16");

    // numel() is int64; truncating to int wraps negative past 2^31 elements and
    // surfaces as "zeros: Dimension size must be non-negative" from torch::zeros.
    int64_t num_elements = input.numel();
    int64_t num_blocks = (num_elements + block_size - 1) / block_size;

    torch::Tensor packed_fp4 = torch::zeros(
        {(num_elements + 1) / 2},
        torch::dtype(torch::kUInt8).device(input.device())
    );
    torch::Tensor scales = torch::zeros(
        {num_blocks},
        torch::dtype(torch::kUInt8).device(input.device())
    );

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(input.device().index()).stream();

    quantize_mxfp4_optimized(
        input.data_ptr(),
        packed_fp4.data_ptr(),
        scales.data_ptr(),
        num_elements,
        block_size,
        stream
    );

    return std::make_tuple(packed_fp4, scales);
}

// Ultra-optimized stochastic quantization (single-pass fused, 16x faster)
void py_quantize_stochastic_optimized(
    torch::Tensor input,
    torch::Tensor output,
    torch::Tensor scales,
    int block_size,
    unsigned long long seed
) {
    TORCH_CHECK(input.is_cuda(), "input must be a CUDA tensor");
    TORCH_CHECK(input.dtype() == torch::kBFloat16, "input must be BF16");
    TORCH_CHECK(output.dtype() == torch::kUInt8, "output must be uint8");
    TORCH_CHECK(scales.dtype() == torch::kUInt8, "scales must be uint8");

    int64_t num_elements = input.numel();
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(input.device().index()).stream();

    launch_quantize_stochastic_optimized(
        input.data_ptr(),
        output.data_ptr(),
        scales.data_ptr(),
        num_elements,
        block_size,
        seed,
        stream
    );
}

// =============================================================================
// to_blocked: TMEM scale swizzle (Phase B)
// =============================================================================

torch::Tensor py_to_blocked(torch::Tensor input) {
    TORCH_CHECK(input.is_cuda(), "input must be a CUDA tensor");
    TORCH_CHECK(input.dtype() == torch::kUInt8, "input must be uint8");
    TORCH_CHECK(input.dim() == 2, "input must be 2D [rows, cols]");
    TORCH_CHECK(input.is_contiguous(), "input must be contiguous");

    const int rows = static_cast<int>(input.size(0));
    const int cols = static_cast<int>(input.size(1));

    const int n_row_blocks = (rows + 127) / 128;
    const int n_col_blocks = (cols + 3) / 4;
    const int out_size = n_row_blocks * n_col_blocks * 512;

    torch::Tensor output = torch::empty(
        {out_size},
        torch::dtype(torch::kUInt8).device(input.device())
    );

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(input.device().index()).stream();

    launch_to_blocked(
        input.data_ptr(),
        output.data_ptr(),
        rows, cols,
        stream
    );

    return output;
}

// =============================================================================
// FWHT wrappers
// =============================================================================

torch::Tensor py_fast_hadamard_transform(
    torch::Tensor input,
    int M,
    int K
) {
    TORCH_CHECK(input.is_cuda(), "input must be a CUDA tensor");
    TORCH_CHECK(input.dtype() == torch::kBFloat16, "input must be BF16");
    TORCH_CHECK(input.numel() == M * K, "input size mismatch");

    torch::Tensor output = torch::empty_like(input);
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(input.device().index()).stream();

    fast_hadamard_transform(
        reinterpret_cast<const __nv_bfloat16*>(input.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(output.data_ptr()),
        M, K, stream
    );

    return output;
}

torch::Tensor py_random_hadamard_transform(
    torch::Tensor input,
    torch::Tensor signs,
    int M,
    int K
) {
    TORCH_CHECK(input.is_cuda(), "input must be a CUDA tensor");
    TORCH_CHECK(input.dtype() == torch::kBFloat16, "input must be BF16");
    TORCH_CHECK(signs.is_cuda(), "signs must be a CUDA tensor");
    TORCH_CHECK(signs.dtype() == torch::kFloat32, "signs must be float32");
    TORCH_CHECK(signs.numel() == K, "signs size must match K");

    torch::Tensor output = torch::empty_like(input);
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(input.device().index()).stream();

    random_hadamard_transform(
        reinterpret_cast<const __nv_bfloat16*>(input.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(output.data_ptr()),
        signs.data_ptr<float>(),
        M, K, stream
    );

    return output;
}

torch::Tensor py_fast_hadamard_transform_inplace(
    torch::Tensor data,
    int M,
    int K
) {
    TORCH_CHECK(data.is_cuda(), "data must be a CUDA tensor");
    TORCH_CHECK(data.dtype() == torch::kBFloat16, "data must be BF16");
    TORCH_CHECK(data.numel() == M * K, "data size mismatch");

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(data.device().index()).stream();

    fast_hadamard_transform_inplace(
        reinterpret_cast<__nv_bfloat16*>(data.data_ptr()),
        M, K, stream
    );

    return data;
}

torch::Tensor py_random_hadamard_transform_inplace(
    torch::Tensor data,
    torch::Tensor signs,
    int M,
    int K
) {
    TORCH_CHECK(data.is_cuda(), "data must be a CUDA tensor");
    TORCH_CHECK(data.dtype() == torch::kBFloat16, "data must be BF16");
    TORCH_CHECK(signs.is_cuda(), "signs must be a CUDA tensor");
    TORCH_CHECK(signs.dtype() == torch::kFloat32, "signs must be float32");
    TORCH_CHECK(signs.numel() == K, "signs size must match K");

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(data.device().index()).stream();

    random_hadamard_transform_inplace(
        reinterpret_cast<__nv_bfloat16*>(data.data_ptr()),
        signs.data_ptr<float>(),
        M, K, stream
    );

    return data;
}

// =============================================================================
// FP4 GEMM wrappers
// =============================================================================

torch::Tensor py_dual_act_reference(torch::Tensor input, c10::optional<torch::Tensor> pre_act) {
    TORCH_CHECK(input.is_cuda() && input.dtype() == torch::kBFloat16 && input.is_contiguous(),
                "input must be a contiguous CUDA BF16 tensor");
    if (pre_act.has_value()) {
        TORCH_CHECK(pre_act->is_cuda() && pre_act->dtype() == torch::kBFloat16
                    && pre_act->is_contiguous() && pre_act->numel() == input.numel(),
                    "pre_act must be a contiguous CUDA BF16 tensor of input's size");
    }
    torch::Tensor out = torch::empty_like(input);
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(input.device().index()).stream();
    mxfp4_dual_act_reference(input.data_ptr(), pre_act.has_value() ? pre_act->data_ptr() : nullptr,
                             out.data_ptr(), static_cast<long long>(input.numel()),
                             reinterpret_cast<uintptr_t>(stream));
    return out;
}

// out: an existing BF16 [M, N] tensor to write into instead of allocating.
// beta != 0 (needs out) adds the product to beta * out in the GEMM epilogue.
torch::Tensor py_fp4_gemm(
    torch::Tensor A_fp4,
    torch::Tensor B_fp4,
    torch::Tensor scales_A,
    torch::Tensor scales_B,
    int M,
    int K,
    int N,
    c10::optional<torch::Tensor> out,
    float beta
) {
    TORCH_CHECK(A_fp4.is_cuda(), "A_fp4 must be a CUDA tensor");
    TORCH_CHECK(B_fp4.is_cuda(), "B_fp4 must be a CUDA tensor");
    TORCH_CHECK(scales_A.is_cuda(), "scales_A must be a CUDA tensor");
    TORCH_CHECK(scales_B.is_cuda(), "scales_B must be a CUDA tensor");

    TORCH_CHECK(A_fp4.dtype() == torch::kUInt8, "A_fp4 must be uint8 (packed FP4)");
    TORCH_CHECK(B_fp4.dtype() == torch::kUInt8, "B_fp4 must be uint8 (packed FP4)");
    TORCH_CHECK(scales_A.dtype() == torch::kUInt8, "scales_A must be uint8 (E8M0)");
    TORCH_CHECK(scales_B.dtype() == torch::kUInt8, "scales_B must be uint8 (E8M0)");

    torch::Tensor C;
    if (out.has_value()) {
        C = *out;
        TORCH_CHECK(C.is_cuda() && C.device() == A_fp4.device(), "out must be on A's device");
        TORCH_CHECK(C.dtype() == torch::kBFloat16, "out must be BF16");
        TORCH_CHECK(C.dim() == 2 && C.size(0) == M && C.size(1) == N && C.is_contiguous(),
                    "out must be a contiguous [M, N] tensor");
    } else {
        TORCH_CHECK(beta == 0.0f, "beta != 0 accumulates into `out`, which is missing");
        C = torch::empty(
            {M, N},
            torch::dtype(torch::kBFloat16).device(A_fp4.device())
        );
    }

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(A_fp4.device().index()).stream();

    fp4_gemm_axpy(
        A_fp4.data_ptr(),
        B_fp4.data_ptr(),
        scales_A.data_ptr(),
        scales_B.data_ptr(),
        C.data_ptr(),
        M, K, N,
        beta,
        stream
    );

    return C;
}

torch::Tensor py_fp4_gemm_batched(
    torch::Tensor A_fp4,
    torch::Tensor B_fp4,
    torch::Tensor scales_A,
    torch::Tensor scales_B,
    int batch_count,
    int M,
    int K,
    int N
) {
    TORCH_CHECK(A_fp4.is_cuda(), "A_fp4 must be a CUDA tensor");
    TORCH_CHECK(B_fp4.is_cuda(), "B_fp4 must be a CUDA tensor");

    // Allocate output
    torch::Tensor C = torch::empty(
        {batch_count, M, N},
        torch::dtype(torch::kBFloat16).device(A_fp4.device())
    );

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(A_fp4.device().index()).stream();

    fp4_gemm_batched(
        A_fp4.data_ptr(),
        B_fp4.data_ptr(),
        scales_A.data_ptr(),
        scales_B.data_ptr(),
        C.data_ptr(),
        batch_count,
        M, K, N,
        stream
    );

    return C;
}

// =============================================================================
// fp4_gemm_gelu_fp4_out wrapper
//
// Fused GEMM + GELU + FP4 quantization. Returns (D_fp4, scales_D) where:
//   D_fp4:    uint8 [M*N/2] — packed FP4 output (2 elements per byte)
//   scales_D: uint8 [n_row_blocks * n_col_blocks * 512] — E8M0 TMEM scales
//
// Callers should pre-allocate these tensors based on:
//   n_row_blocks = (M + 127) // 128
//   n_col_blocks = (N // 32 + 3) // 4
// =============================================================================

void py_fp4_gemm_gelu_fp4_out(
    torch::Tensor A_fp4,
    torch::Tensor B_fp4,
    torch::Tensor scales_A,
    torch::Tensor scales_B,
    torch::Tensor D_fp4,
    torch::Tensor scales_D,
    uintptr_t     bias_ptr,  // data_ptr() of float32 [N] bias, or 0 for no bias
    int M,
    int K,
    int N
) {
    TORCH_CHECK(A_fp4.is_cuda(),    "A_fp4 must be a CUDA tensor");
    TORCH_CHECK(B_fp4.is_cuda(),    "B_fp4 must be a CUDA tensor");
    TORCH_CHECK(scales_A.is_cuda(), "scales_A must be a CUDA tensor");
    TORCH_CHECK(scales_B.is_cuda(), "scales_B must be a CUDA tensor");
    TORCH_CHECK(D_fp4.is_cuda(),    "D_fp4 must be a CUDA tensor");
    TORCH_CHECK(scales_D.is_cuda(), "scales_D must be a CUDA tensor");

    TORCH_CHECK(A_fp4.dtype()    == torch::kUInt8, "A_fp4 must be uint8 (packed FP4)");
    TORCH_CHECK(B_fp4.dtype()    == torch::kUInt8, "B_fp4 must be uint8 (packed FP4)");
    TORCH_CHECK(scales_A.dtype() == torch::kUInt8, "scales_A must be uint8 (E8M0)");
    TORCH_CHECK(scales_B.dtype() == torch::kUInt8, "scales_B must be uint8 (E8M0)");
    TORCH_CHECK(D_fp4.dtype()    == torch::kUInt8, "D_fp4 must be uint8 (packed FP4)");
    TORCH_CHECK(scales_D.dtype() == torch::kUInt8, "scales_D must be uint8 (E8M0)");

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(A_fp4.device().index()).stream();

    fp4_gemm_gelu_fp4_out(
        A_fp4.data_ptr(),
        B_fp4.data_ptr(),
        scales_A.data_ptr(),
        scales_B.data_ptr(),
        D_fp4.data_ptr(),
        scales_D.data_ptr(),
        reinterpret_cast<const void*>(bias_ptr),  // nullptr when bias_ptr == 0
        M, K, N,
        stream
    );
}

// =============================================================================
// fp4_gemm_fp4_out wrapper (C.6)
//
// Fused GEMM + FP4 quantization (no activation). Same interface as
// py_fp4_gemm_gelu_fp4_out but without the GELU activation.
// =============================================================================

void py_fp4_gemm_fp4_out(
    torch::Tensor A_fp4,
    torch::Tensor B_fp4,
    torch::Tensor scales_A,
    torch::Tensor scales_B,
    torch::Tensor D_fp4,
    torch::Tensor scales_D,
    uintptr_t     bias_ptr,
    int M,
    int K,
    int N
) {
    TORCH_CHECK(A_fp4.is_cuda(),    "A_fp4 must be a CUDA tensor");
    TORCH_CHECK(B_fp4.is_cuda(),    "B_fp4 must be a CUDA tensor");
    TORCH_CHECK(scales_A.is_cuda(), "scales_A must be a CUDA tensor");
    TORCH_CHECK(scales_B.is_cuda(), "scales_B must be a CUDA tensor");
    TORCH_CHECK(D_fp4.is_cuda(),    "D_fp4 must be a CUDA tensor");
    TORCH_CHECK(scales_D.is_cuda(), "scales_D must be a CUDA tensor");

    TORCH_CHECK(A_fp4.dtype()    == torch::kUInt8, "A_fp4 must be uint8 (packed FP4)");
    TORCH_CHECK(B_fp4.dtype()    == torch::kUInt8, "B_fp4 must be uint8 (packed FP4)");
    TORCH_CHECK(scales_A.dtype() == torch::kUInt8, "scales_A must be uint8 (E8M0)");
    TORCH_CHECK(scales_B.dtype() == torch::kUInt8, "scales_B must be uint8 (E8M0)");
    TORCH_CHECK(D_fp4.dtype()    == torch::kUInt8, "D_fp4 must be uint8 (packed FP4)");
    TORCH_CHECK(scales_D.dtype() == torch::kUInt8, "scales_D must be uint8 (E8M0)");

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(A_fp4.device().index()).stream();

    fp4_gemm_fp4_out(
        A_fp4.data_ptr(),
        B_fp4.data_ptr(),
        scales_A.data_ptr(),
        scales_B.data_ptr(),
        D_fp4.data_ptr(),
        scales_D.data_ptr(),
        reinterpret_cast<const void*>(bias_ptr),
        M, K, N,
        stream
    );
}

// =============================================================================
// quantize_dual_output_fp4 wrapper
//
// Takes input[M, N] BF16 and produces two MXFP4 outputs in a single kernel:
//   output_A: row-major FP4 [M*N/2], scales_A: TMEM swizzle for [M, N/32]
//   output_B: col-major FP4 [N*M/2], scales_B: TMEM swizzle for [N, M/32]
//
// Used in the backward pass to quantize grad_output as both row-major (for
// grad_input) and col-major (for grad_weight) without a .t().contiguous() copy.
// M and N must be multiples of 32.
// =============================================================================

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
py_quantize_dual_output_fp4(
    torch::Tensor      input,
    int                M,
    int                N,
    bool               stoch_A,
    bool               stoch_B,
    unsigned long long seed,
    bool               rht,
    bool               gelu,
    c10::optional<torch::Tensor> pre_act,
    c10::optional<std::vector<torch::Tensor>> out
) {
    TORCH_CHECK(input.is_cuda(), "input must be a CUDA tensor");
    if (pre_act.has_value()) {
        TORCH_CHECK(pre_act->is_cuda(), "pre_act must be a CUDA tensor");
        TORCH_CHECK(pre_act->dtype() == torch::kBFloat16, "pre_act must be BF16");
        TORCH_CHECK(pre_act->numel() == input.numel(),
                    "pre_act must have the same shape as input");
        TORCH_CHECK(pre_act->is_contiguous(), "pre_act must be contiguous");
    }
    TORCH_CHECK(input.dtype() == torch::kBFloat16, "input must be BF16");
    TORCH_CHECK(M % 32 == 0 && N % 32 == 0, "M and N must be multiples of 32");
    // Widen: M*N in int overflows past 2^31, which a 30B FFN reaches at
    // 131072 tokens (131072 x 17920 = 2.35e9).
    const int64_t MN = (int64_t)M * N;
    TORCH_CHECK(input.numel() == MN, "input numel must equal M*N");

    const int n_col_blk_A = (N / 32 + 3) / 4;  // = N/128 when N%128==0
    const int n_col_blk_B = (M / 32 + 3) / 4;  // = M/128 when M%128==0

    if (out.has_value()) {
        TORCH_CHECK(out->size() == 4, "out must contain four tensors");
        const int64_t sizes[] = {MN / 2, ((int64_t(M) + 127) / 128) * n_col_blk_A * 512,
                                MN / 2, ((int64_t(N) + 127) / 128) * n_col_blk_B * 512};
        for (int i = 0; i < 4; ++i) {
            const auto& t = (*out)[i];
            TORCH_CHECK(t.device() == input.device() && t.scalar_type() == torch::kUInt8
                        && t.dim() == 1 && t.numel() == sizes[i] && t.is_contiguous(),
                        "out tensors must be contiguous uint8 vectors of the expected size on input.device");
            TORCH_CHECK(!t.is_alias_of(input), "out must not alias input");
            TORCH_CHECK(!pre_act.has_value() || !t.is_alias_of(*pre_act),
                        "out must not alias pre_act");
            for (int j = 0; j < i; ++j) {
                TORCH_CHECK(!t.is_alias_of((*out)[j]), "out tensors must not alias each other");
            }
        }
    }

    // scales_A: TMEM swizzle for logical [M, N/32]
    //
    // zeros, not empty. The swizzle buffer is sized in whole 128-row blocks, so
    // when M is not a multiple of 128 the tail of the last block is never
    // written by the kernel. CUTLASS still reads scales for the padded rows of
    // its tile, and an uninitialised byte of 255 is *NaN* in E8M0 -- which
    // propagates into the accumulator and returns whole rows of NaN.
    //
    // Found at 64 tokens, where a 128-row block is half written; 256 tokens and
    // up covers the buffer exactly and looks fine, which is why this survived
    // every fixed-shape test. Byte 0 is 2^-127, finite and harmless. The
    // single-output path at the top of this file already does this.
    const int64_t n_row_blk_A = (M + 127) / 128;
    // Zero only when the kernel will leave bytes unwritten. A partial last row
    // block (M % 128) or partial column group ((N/32) % 4 -- interleaved inside
    // every 512-byte swizzle chunk, so it cannot be zeroed as a tail) both need
    // it; the training shapes here (M=8192, N in {768, 256, 3072, 50304}) have
    // neither, and the fill was 486 launches per step for nothing. The predicate
    // is exactly the old behaviour whenever padding exists.
    const bool pad_A = (M % 128 != 0) || ((N / 32) % 4 != 0);
    const auto u8 = torch::dtype(torch::kUInt8).device(input.device());
    torch::Tensor scales_A = out.has_value() ? (*out)[1] : pad_A
        ? torch::zeros({n_row_blk_A * n_col_blk_A * 512}, u8)
        : torch::empty({n_row_blk_A * n_col_blk_A * 512}, u8);
    torch::Tensor output_A = out.has_value() ? (*out)[0] : torch::empty(
        {MN / 2},
        torch::dtype(torch::kUInt8).device(input.device())
    );

    // scales_B: TMEM swizzle for logical [N, M/32]. Zeroed for the same reason
    // as scales_A above.
    const int64_t n_row_blk_B = (N + 127) / 128;
    const bool pad_B = (N % 128 != 0) || ((M / 32) % 4 != 0);
    torch::Tensor scales_B = out.has_value() ? (*out)[3] : pad_B
        ? torch::zeros({n_row_blk_B * n_col_blk_B * 512}, u8)
        : torch::empty({n_row_blk_B * n_col_blk_B * 512}, u8);
    torch::Tensor output_B = out.has_value() ? (*out)[2] : torch::empty(
        {MN / 2},
        torch::dtype(torch::kUInt8).device(input.device())
    );

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(input.device().index()).stream();

    if (out.has_value()) {
        if (pad_A) scales_A.zero_();
        if (pad_B) scales_B.zero_();
        // Raw CUDA writes are invisible to autograd without version bumps.
        for (auto& t : *out) t.unsafeGetTensorImpl()->bump_version();
    }

    // seed == UINT64_MAX: no explicit seed. v4 then reads the default CUDA
    // generator's (graph-safe) Philox state; v3 needs a host seed, drawn here
    // from the default CPU generator as the Python wrapper used to.
    const bool use_generator = seed == std::numeric_limits<unsigned long long>::max();
    if (use_generator) {
        auto gen = at::detail::getDefaultCPUGenerator();
        std::lock_guard<std::mutex> lock(gen.mutex());
        seed = at::check_generator<at::CPUGeneratorImpl>(gen)->random64() >> 33;
    }

    quantize_dual_output_fp4_cuda(
        input.data_ptr(),
        output_A.data_ptr(),
        scales_A.data_ptr(),
        output_B.data_ptr(),
        scales_B.data_ptr(),
        M, N,
        n_col_blk_A,
        n_col_blk_B,
        stoch_A,
        stoch_B,
        seed,
        use_generator,
        reinterpret_cast<uintptr_t>(stream),
        rht,
        gelu,
        pre_act.has_value() ? pre_act->data_ptr() : nullptr
    );

    return std::make_tuple(output_A, scales_A, output_B, scales_B);
}

// =============================================================================
// Module definition
// =============================================================================

// TORCH_EXTENSION_NAME is the name the JIT loader builds under: mxfp4_blackwell,
// or mxfp4_blackwell_sm103a for B300 (backends/blackwell.py).
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "Blackwell MXFP4 CUDA kernels";

    m.def("compute_e8m0_scales", &py_compute_e8m0_scales,
        py::arg("input"), py::arg("scales"), py::arg("block_size"),
        "Compute E8M0 scales for MXFP4 blocks (standard mode)");

    m.def("compute_e8m0_scales_dither", &py_compute_e8m0_scales_dither,
        py::arg("input"), py::arg("scales"), py::arg("block_size"),
        "Compute E8M0 scales with dither-scale adjustment");

    m.def("quantize_mxfp4_stochastic", &py_quantize_mxfp4_stochastic,
        py::arg("input"), py::arg("output"), py::arg("scales"),
        py::arg("block_size"), py::arg("seed"),
        "Quantize to MXFP4 with standard stochastic rounding");

    m.def("quantize_mxfp4_dither_scale", &py_quantize_mxfp4_dither_scale,
        py::arg("input"), py::arg("output"), py::arg("scales"),
        py::arg("block_size"), py::arg("seed"),
        "Quantize to MXFP4 with the dither-scale rounding of Tseng et al. (2025)");

    m.def("quantize_mxfp4_fused", &py_quantize_mxfp4_fused,
        py::arg("input"), py::arg("output"), py::arg("scales"),
        py::arg("block_size"), py::arg("seed"), py::arg("round_mode"),
        "Fused scale computation + quantization (most efficient)");

    m.def("dequantize_mxfp4", &py_dequantize_mxfp4,
        py::arg("packed_fp4"), py::arg("scales"),
        py::arg("num_elements"), py::arg("block_size"),
        "Dequantize packed MXFP4 back to BF16");

    m.def("quantize_mxfp4_optimized", &py_quantize_mxfp4_optimized,
        py::arg("input"), py::arg("block_size"),
        "Optimized quantization (Phase 2): 5-10x faster, nearest mode only");

    m.def("quantize_stochastic_optimized", &py_quantize_stochastic_optimized,
        py::arg("input"), py::arg("output"), py::arg("scales"),
        py::arg("block_size"), py::arg("seed"),
        "Ultra-optimized stochastic quantization (single-pass fused, 16x faster)");

    m.def("to_blocked", &py_to_blocked,
        py::arg("input"),
        "Swizzle [rows, cols] uint8 scale tensor to TMEM block-scaled layout (Phase B)");

    // FWHT functions
    m.def("fast_hadamard_transform", &py_fast_hadamard_transform,
        py::arg("input"), py::arg("M"), py::arg("K"),
        "Fast Walsh-Hadamard Transform using butterfly algorithm (O(K log K))");

    m.def("random_hadamard_transform", &py_random_hadamard_transform,
        py::arg("input"), py::arg("signs"), py::arg("M"), py::arg("K"),
        "Random Hadamard Transform with random signs (Tseng et al., 2025)");

    m.def("fast_hadamard_transform_inplace", &py_fast_hadamard_transform_inplace,
        py::arg("data"), py::arg("M"), py::arg("K"),
        "Fast Walsh-Hadamard Transform (in-place, saves memory)");

    m.def("random_hadamard_transform_inplace", &py_random_hadamard_transform_inplace,
        py::arg("data"), py::arg("signs"), py::arg("M"), py::arg("K"),
        "Random Hadamard Transform (in-place, saves memory)");

    // FP4 GEMM functions
    m.def("fp4_gemm", &py_fp4_gemm,
        py::arg("A_fp4"), py::arg("B_fp4"),
        py::arg("scales_A"), py::arg("scales_B"),
        py::arg("M"), py::arg("K"), py::arg("N"),
        py::arg("out") = c10::nullopt, py::arg("beta") = 0.0f,
        "Native FP4×FP4 matrix multiplication using Blackwell tensor cores. "
        "out: write into an existing BF16 [M, N] tensor; beta: out = A@B + beta*out.");

    m.def("fp4_gemm_set_variant", [](const std::string& name) {
            const int v = fp4_gemm_variant_from_name(name.c_str());
            TORCH_CHECK(v >= 0, "fp4_gemm_set_variant: unknown variant '", name,
                        "' (default, nosrc, lean4, lean8, direct, lean8s, lean6s, directs, nosrcd, "
                        "ultra, ultratma)");
            fp4_gemm_set_variant(v);
        }, py::arg("name"),
        "Select the build of the FP4 GEMM kernel: 'default', or on data-center "
        "Blackwell 'nosrc', 'lean4', 'lean8', 'direct', 'lean8s', 'lean6s', "
        "'directs', 'nosrcd' (same result; different shared-memory and register footprint "
        "on the SM and, the ...s ones, a static tile scheduler), and on B300 (sm_103a) "
        "'ultra' and 'ultratma', its own FP4 main loop (identical outputs at every shape measured). "
        "Initial value: MXFP4_GEMM_VARIANT.");
    m.def("fp4_gemm_variant", []() {
            return std::string(fp4_gemm_variant_name(fp4_gemm_variant()));
        }, "The FP4 GEMM kernel variant in use.");
    m.def("fp4_gemm_set_schedule", [](const std::string& raster, int swizzle) {
            const int r = fp4_gemm_raster_from_name(raster.c_str());
            TORCH_CHECK(r >= 0, "fp4_gemm_set_schedule: unknown raster order '", raster,
                        "' (heuristic, m, n)");
            fp4_gemm_set_schedule(r, swizzle);
        }, py::arg("raster"), py::arg("swizzle"),
        "Order in which fp4_gemm's persistent scheduler visits output tiles: raster "
        "'heuristic' (CUTLASS's choice), 'm' or 'n', and a swizzle of 1, 2, 4, 8 or 16 "
        "rows or columns walked together. Same result in every order. Initial value: "
        "MXFP4_GEMM_RASTER and MXFP4_GEMM_SWIZZLE (heuristic, 1).");
    m.def("fp4_gemm_schedule", []() {
            int r = 0, sw = 1;
            fp4_gemm_schedule(&r, &sw);
            return py::make_tuple(std::string(fp4_gemm_raster_name(r)), sw);
        }, "The (raster, swizzle) fp4_gemm runs with.");

    m.def("fp4_gemm_batched", &py_fp4_gemm_batched,
        py::arg("A_fp4"), py::arg("B_fp4"),
        py::arg("scales_A"), py::arg("scales_B"),
        py::arg("batch_count"), py::arg("M"), py::arg("K"), py::arg("N"),
        "Batched FP4×FP4 GEMM for multiple independent matrix multiplications");

    m.def("fp4_gemm_gelu_fp4_out", &py_fp4_gemm_gelu_fp4_out,
        py::arg("A_fp4"), py::arg("B_fp4"),
        py::arg("scales_A"), py::arg("scales_B"),
        py::arg("D_fp4"), py::arg("scales_D"),
        py::arg("bias_ptr"),
        py::arg("M"), py::arg("K"), py::arg("N"),
        "Fused FP4×FP4 GEMM + GELU activation + FP4 quantization. "
        "Eliminates BF16 HBM round-trips between GEMM, GELU, and next quantize step. "
        "bias_ptr: data_ptr() of float32 [N] bias tensor, or 0 for no bias.");

    m.def("quantize_dual_output_fp4", &py_quantize_dual_output_fp4,
        py::arg("input"),
        py::arg("M"),
        py::arg("N"),
        py::arg("stoch_A"),
        py::arg("stoch_B"),
        py::arg("seed"),
        py::arg("rht") = false, py::arg("gelu") = false,
        py::arg("pre_act") = c10::nullopt,
        py::arg("out") = c10::nullopt,
        "Dual-output MXFP4 quantization: reads [M,N] BF16 once, writes row-major FP4 "
        "(output_A, scales_A) and col-major FP4 (output_B, scales_B) in one kernel pass. "
        "Both scale buffers are in TMEM block-scaled swizzle layout. M and N must be "
        "multiples of 32. Returns (output_A, scales_A, output_B, scales_B).");

    m.def("dual_set_kernel", &mxfp4_dual_set_kernel, py::arg("version"),
        "Force the dual-output quantize kernel for this process: 0 restores the "
        "MXFP4_DUAL_KERNEL default, 3 or 4 select a version.");
    m.def("dual_set_sr", &mxfp4_dual_set_sr, py::arg("mode"),
        "v4 stochastic rounding: -1 restores MXFP4_SR_IMPL, 0 software, 1 hardware cvt.rs.");
    m.def("dual_set_gelu", &mxfp4_dual_set_gelu, py::arg("mode"),
        "v4 fused GELU: -1 restores MXFP4_GELU (default fast), 0 exact (v3-identical), 1 tanh.approx.");
    m.def("dual_set_gelu_stage", &mxfp4_dual_set_gelu_stage, py::arg("mode"),
        "Staging of the fused-GELU dual quantizers: -1 restores MXFP4_GELU_STAGE "
        "(default f32), 0 f32 (activation values kept in f32, 64x128 tiles), 1 bf16 "
        "(BF16(f(x)) written back into the tile, then the plain kernel's packed phases).");
    m.def("dual_gelu_stage", &mxfp4_dual_gelu_stage,
        "1 when the fused-GELU dual quantizers restage in BF16, else 0.");
    m.def("dual_act_reference", &py_dual_act_reference,
        py::arg("input"), py::arg("pre_act") = c10::nullopt,
        "BF16(f(x)) of the fused activation in effect (GELU, or its backward when "
        "pre_act is given): the tensor the bf16-staged kernel quantizes. For tests.");
    m.def("dual_config", &mxfp4_dual_config,
        "Kernel version * 10 + SR mode (0 software, 1/2 hardware) currently in effect.");

    m.def("fp4_gemm_fp4_out", &py_fp4_gemm_fp4_out,
        py::arg("A_fp4"), py::arg("B_fp4"),
        py::arg("scales_A"), py::arg("scales_B"),
        py::arg("D_fp4"), py::arg("scales_D"),
        py::arg("bias_ptr"),
        py::arg("M"), py::arg("K"), py::arg("N"),
        "Fused FP4×FP4 GEMM + FP4 quantization (no activation, C.6). "
        "Eliminates BF16 HBM round-trips at layer boundaries with no activation. "
        "bias_ptr: data_ptr() of float32 [N] bias tensor, or 0 for no bias.");
}
