// Copyright (c) 2026 Moiz Yousufi
// SPDX-License-Identifier: Apache-2.0
//
// Fused LayerNorm + MXFP4 Quantization Kernel
//
// Eliminates the BF16 HBM write+read between LayerNorm output and the
// standalone MXFP4 quantization step. Data is normalized in shared memory
// and quantized directly to FP4 without a round-trip through HBM.
//
// Pattern replaced:
//   LayerNorm → [write BF16 to HBM] → quantize() → [write FP4 to HBM] → GEMM
// Pattern achieved:
//   fused_kernel(LN + quantize) → [write FP4 to HBM] → GEMM
//
// Kernel grid:
//   gridDim.x  = M (one CTA per input row)
//   blockDim.x = THREADS_PER_CTA (256 = 8 warps)
//   dynamic smem = H * sizeof(float) bytes (normalized values, on-chip)
//
// Two passes (both within the same kernel launch):
//   Pass 1: Load BF16 → accumulate sum/sum_sq → reduce mean/var → write smem
//   Pass 2: Read smem → warpReduceMax per 32-elem block → scale → FP4 pack → write
//
// scale_cols > 0 → write E8M0 scales directly in TMEM swizzle layout, eliminating
//   the separate to_blocked() kernel + HBM round-trip after every LN+quantize call.
//   For LLM dims (H%128==0): uses packed uint32_t scale stores (4 bytes at once)
//   instead of per-byte stores, eliminating the 3.1% cache-sector utilization issue.
//
// Saved outputs (for backward through LayerNorm):
//   ln_mean [M], ln_rstd [M]

#include "../../common/mxfp4_format.h"
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdexcept>
#include <string>

namespace {

constexpr int THREADS_PER_CTA = 256;   // 8 warps
constexpr int MAX_WARPS        = 8;    // THREADS_PER_CTA / 32
// Pipeline depth for quantization phase (mirrors quantize_native_fp4.cu v3)
constexpr int BPW              = 4;    // blocks per warp per iteration

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

__device__ __forceinline__ float warpReduceSum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        val += __shfl_down_sync(0xffffffff, val, offset);
    return val;
}

__device__ __forceinline__ float warpReduceMax(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        val = fmaxf(val, __shfl_down_sync(0xffffffff, val, offset));
    return val;
}

__device__ __forceinline__ uint32_t splitmix32(uint32_t x) {
    x += 0x9e3779b9u;
    x = (x ^ (x >> 16)) * 0x85ebca6bu;
    x = (x ^ (x >> 13)) * 0xc2b2ae35u;
    return x ^ (x >> 16);
}

__device__ __forceinline__ float random_uniform01(unsigned long long seed, int index) {
    uint32_t s    = static_cast<uint32_t>(seed) ^ static_cast<uint32_t>(index * 0x9e3779b9u);
    uint32_t bits = splitmix32(s);
    return static_cast<float>(bits) * (1.0f / 4294967296.0f);
}

__device__ __forceinline__ uint8_t pack_two_fp4_native(float even_val, float odd_val) {
    uint32_t result;
    asm volatile(
        "{\n"
        ".reg .b8 b0, b1, b2, b3;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n"
        "mov.b32 %0, {b0, b1, b2, b3};\n"
        "}\n"
        : "=r"(result)
        : "f"(odd_val), "f"(even_val)
    );
    return static_cast<uint8_t>(result & 0xFF);
}

// Compute E8M0 scale without writing to global memory.
// Sets *exp_out and returns the float scale.
__device__ __forceinline__ float compute_scale_value_ln(float max_abs, uint8_t* exp_out) {
    if (max_abs == 0.0f || !isfinite(max_abs)) {
        *exp_out = E8M0_EXP_BIAS;
        return 1.0f;
    } else {
        int exp = static_cast<int>(floorf(log2f(max_abs))) - E2M1_EMAX;
        if ((max_abs / exp2f(static_cast<float>(exp))) > FP4_MAX_NORMAL) exp++;
        exp = MXFP4_CLAMP_E8M0_EXP(exp);
    *exp_out = static_cast<uint8_t>(exp + E8M0_EXP_BIAS);
        return exp2f(static_cast<float>(exp));
    }
}

// ---------------------------------------------------------------------------
// Shared quantization body (inlined into both deterministic and stochastic
// kernels to avoid code duplication with a template parameter).
// ---------------------------------------------------------------------------

// Process the normalized values already in smem[] and write packed FP4 output.
// `stochastic`: compile-time constant for code generation.
// `row`, `H`, `seed`: runtime values.
//
// Scale layout:
//   scale_cols > 0: `scales` is a global ptr; writes directly in TMEM swizzle
//     layout (same formula as write_scales in quantize_native_fp4.cu, but row
//     and b are known directly from the CTA's blockIdx.x and the loop index).
//     For LLM dims (H%128==0 → scale_cols%4==0, b always %4==0):
//       4 scale bytes written as one uint32_t = eliminates 3.1% sector waste.
//   scale_cols == 0: `scales` is a global ptr; writes flat row-major at offset
//     row * mxfp4_blocks + b.  No separate to_blocked() needed.
template <bool stochastic>
__device__ __forceinline__ void quantize_from_smem(
    const float* __restrict__ smem,    // [H] normalized values (on-chip)
    PackedFP4*   __restrict__ fp4_out, // [H/2] row output (= fp4_global + row*(H/2))
    E8M0Scale*   __restrict__ scales,  // global scales ptr (NOT row-offset)
    int row, int H,
    unsigned long long seed,
    int lane_id, int warp_id,
    int scale_cols,    // 0 = flat; H/32 = swizzled (for this kernel, always H/32 or 0)
    int n_col_blocks   // (scale_cols+3)/4; ignored when scale_cols==0
) {
    const int mxfp4_blocks  = H / 32;  // also the flat stride per row
    const int blks_per_warp = (mxfp4_blocks + MAX_WARPS - 1) / MAX_WARPS;
    const int base_block    = warp_id * blks_per_warp;
    const int end_block     = min(base_block + blks_per_warp, mxfp4_blocks);

    for (int b = base_block; b < end_block; b += BPW) {
        const int num_this_iter = min(BPW, end_block - b);

        // Phase A: load BPW blocks from smem into registers upfront.
        float vals[BPW];
        #pragma unroll
        for (int k = 0; k < BPW; k++) {
            const int elem = (b + k) * 32 + lane_id;
            vals[k] = (k < num_this_iter) ? smem[elem] : 0.0f;
        }

        // Phase B: warp-wide max reduction for each block.
        float max_abs[BPW];
        #pragma unroll
        for (int k = 0; k < BPW; k++)
            max_abs[k] = warpReduceMax(fabsf(vals[k]));

        // Phase C: scale computation + broadcast, collect bytes for bulk write.
        float   block_scale[BPW];
        uint8_t scale_byte [BPW];
        #pragma unroll
        for (int k = 0; k < BPW; k++) {
            block_scale[k] = 1.0f;
            scale_byte [k] = E8M0_EXP_BIAS;
            if (k < num_this_iter) {
                if (lane_id == 0)
                    block_scale[k] = compute_scale_value_ln(max_abs[k], &scale_byte[k]);
                block_scale[k] = __shfl_sync(0xffffffff, block_scale[k], 0);
            }
        }

        // Phase D: normalize, (optional noise), pack, write FP4 output.
        #pragma unroll
        for (int k = 0; k < BPW; k++) {
            if (k >= num_this_iter) break;

            const int blk_start = (b + k) * 32;
            const int my_elem   = blk_start + lane_id;  // local to row

            float normalized = vals[k] / block_scale[k];

            if (stochastic) {
                const int global_elem = row * H + my_elem;
                const float noise = (random_uniform01(seed, global_elem) - 0.5f) * 0.5f;
                normalized += noise;
            }

            float normalized_next = __shfl_down_sync(0xffffffff, normalized, 1);

            if ((lane_id & 1) == 0)
                fp4_out[blk_start / 2 + lane_id / 2].data =
                    pack_two_fp4_native(normalized, normalized_next);
        }

        // Phase E: write scale bytes (lane 0 only) — swizzled or flat.
        //
        // For scale_cols > 0 (swizzled, LLM dims):
        //   b is always a multiple of BPW=4 (since base_block = warp_id*blks_per_warp
        //   where blks_per_warp is a multiple of 4 for H%128==0).
        //   Fast path: all 4 bytes share the same TMEM group → packed uint32_t write.
        //
        // For scale_cols == 0 (flat):
        //   Write to scales[row * mxfp4_blocks + b + k] sequentially.
        if (lane_id == 0) {
            if (scale_cols > 0) {
                if (scale_cols >= BPW && (b % BPW) == 0 && num_this_iter == BPW) {
                    // Fast path: packed uint32_t write (4 bytes, 1 store).
                    const int block_out = (row / 128) * n_col_blocks + (b / 4);
                    const int within    = (row % 32) * 16 + ((row % 128) / 32) * 4;  // i1=0
                    const uint32_t packed = (uint32_t)scale_byte[0]
                                          | ((uint32_t)scale_byte[1] <<  8)
                                          | ((uint32_t)scale_byte[2] << 16)
                                          | ((uint32_t)scale_byte[3] << 24);
                    *reinterpret_cast<uint32_t*>((uint8_t*)scales
                                                 + block_out * 512 + within) = packed;
                } else {
                    // Slow path: per-byte writes for tail or misaligned b.
                    for (int k = 0; k < num_this_iter; k++) {
                        const int bi        = b + k;
                        const int block_out = (row / 128) * n_col_blocks + (bi / 4);
                        const int within    = (row % 32) * 16
                                           + ((row % 128) / 32) * 4 + (bi % 4);
                        ((uint8_t*)scales)[block_out * 512 + within] = scale_byte[k];
                    }
                }
            } else {
                // Flat: row-major [M, H/32] layout.
                for (int k = 0; k < num_this_iter; k++)
                    scales[static_cast<long long>(row) * mxfp4_blocks + b + k].exponent
                        = scale_byte[k];
            }
        }
    }
}

// =============================================================================
// Fused Kernel — deterministic (nearest rounding)
// =============================================================================

__launch_bounds__(THREADS_PER_CTA, 4)
__global__ void layernorm_quantize_fp4_nearest(
    const __nv_bfloat16* __restrict__ input,     // [M, H] BF16
    const float*          __restrict__ ln_weight, // [H] float
    const float*          __restrict__ ln_bias,   // [H] float, may be null
    PackedFP4*  __restrict__           fp4_out,   // [M, H/2]
    E8M0Scale*  __restrict__           scales,    // flat [M*H/32] or swizzled global
    float*      __restrict__           ln_mean,   // [M] float (saved for bwd)
    float*      __restrict__           ln_rstd,   // [M] float (saved for bwd)
    int M, int H, float eps,
    int scale_cols,    // 0 = flat row-major; H/32 = TMEM swizzle (fused to_blocked)
    int n_col_blocks   // (scale_cols+3)/4; ignored when scale_cols==0
) {
    extern __shared__ float smem[];  // H floats for normalized values

    // Warp stats live in static shared memory; compiler places them before smem.
    __shared__ float ws[MAX_WARPS];
    __shared__ float wsq[MAX_WARPS];
    __shared__ float s_mean, s_rstd;

    const int row      = blockIdx.x;
    if (row >= M) return;

    const int tid      = threadIdx.x;
    const int lane_id  = tid & 31;
    const int warp_id  = tid >> 5;
    const int n_warps  = THREADS_PER_CTA >> 5;  // 8

    const __nv_bfloat16* row_in  = input   + static_cast<long long>(row) * H;
    PackedFP4*           row_out = fp4_out + static_cast<long long>(row) * (H / 2);

    // -------------------------------------------------------------------------
    // Pass 1a: Load BF16 → accumulate partial sum and sum-of-squares.
    //
    // Each thread handles H / THREADS_PER_CTA elements.
    // For H=4096, THREADS=256: each thread processes 16 elements.
    // -------------------------------------------------------------------------
    float local_sum = 0.0f, local_sq_sum = 0.0f;
    for (int i = tid; i < H; i += THREADS_PER_CTA) {
        const float v = __bfloat162float(row_in[i]);
        local_sum    += v;
        local_sq_sum += v * v;
    }

    // Warp-level reduction
    const float warp_sum    = warpReduceSum(local_sum);
    const float warp_sq_sum = warpReduceSum(local_sq_sum);

    if (lane_id == 0) {
        ws[warp_id]  = warp_sum;
        wsq[warp_id] = warp_sq_sum;
    }
    __syncthreads();

    // Cross-warp reduction by the first warp
    if (warp_id == 0) {
        const float ts  = (lane_id < n_warps) ? ws[lane_id]  : 0.0f;
        const float tsq = (lane_id < n_warps) ? wsq[lane_id] : 0.0f;
        const float total_sum    = warpReduceSum(ts);
        const float total_sq_sum = warpReduceSum(tsq);
        if (lane_id == 0) {
            const float mean = total_sum / H;
            const float var  = total_sq_sum / H - mean * mean;
            const float rstd = rsqrtf(var + eps);
            s_mean = mean;
            s_rstd = rstd;
            if (ln_mean) ln_mean[row] = mean;
            if (ln_rstd) ln_rstd[row] = rstd;
        }
    }
    __syncthreads();

    const float mean = s_mean;
    const float rstd = s_rstd;

    // -------------------------------------------------------------------------
    // Pass 1b: Normalize and apply gamma/beta → write to shared memory.
    //
    // Data stays on-chip. No HBM write of the BF16 LayerNorm output.
    // -------------------------------------------------------------------------
    for (int i = tid; i < H; i += THREADS_PER_CTA) {
        const float v      = __bfloat162float(row_in[i]);
        const float normed = (v - mean) * rstd * ln_weight[i] +
                             (ln_bias ? ln_bias[i] : 0.0f);
        smem[i] = normed;
    }
    __syncthreads();

    // -------------------------------------------------------------------------
    // Pass 2: Warp-based MXFP4 quantization from smem → FP4 output.
    //
    // Uses BPW=4 pipelined blocks per warp (same as quantize_native_fp4.cu v3).
    // scales is the global ptr; row offset computed inside quantize_from_smem.
    // -------------------------------------------------------------------------
    quantize_from_smem<false>(smem, row_out, scales, row, H, 0, lane_id, warp_id,
                              scale_cols, n_col_blocks);
}

// =============================================================================
// Fused Kernel — stochastic rounding
// =============================================================================

__launch_bounds__(THREADS_PER_CTA, 4)
__global__ void layernorm_quantize_fp4_stochastic(
    const __nv_bfloat16* __restrict__ input,
    const float*          __restrict__ ln_weight,
    const float*          __restrict__ ln_bias,
    PackedFP4*  __restrict__           fp4_out,
    E8M0Scale*  __restrict__           scales,
    float*      __restrict__           ln_mean,
    float*      __restrict__           ln_rstd,
    int M, int H, float eps,
    unsigned long long seed,
    int scale_cols,
    int n_col_blocks
) {
    extern __shared__ float smem[];

    __shared__ float ws[MAX_WARPS];
    __shared__ float wsq[MAX_WARPS];
    __shared__ float s_mean, s_rstd;

    const int row      = blockIdx.x;
    if (row >= M) return;

    const int tid      = threadIdx.x;
    const int lane_id  = tid & 31;
    const int warp_id  = tid >> 5;
    const int n_warps  = THREADS_PER_CTA >> 5;

    const __nv_bfloat16* row_in  = input   + static_cast<long long>(row) * H;
    PackedFP4*           row_out = fp4_out + static_cast<long long>(row) * (H / 2);

    float local_sum = 0.0f, local_sq_sum = 0.0f;
    for (int i = tid; i < H; i += THREADS_PER_CTA) {
        const float v = __bfloat162float(row_in[i]);
        local_sum    += v;
        local_sq_sum += v * v;
    }

    const float warp_sum    = warpReduceSum(local_sum);
    const float warp_sq_sum = warpReduceSum(local_sq_sum);

    if (lane_id == 0) {
        ws[warp_id]  = warp_sum;
        wsq[warp_id] = warp_sq_sum;
    }
    __syncthreads();

    if (warp_id == 0) {
        const float ts  = (lane_id < n_warps) ? ws[lane_id]  : 0.0f;
        const float tsq = (lane_id < n_warps) ? wsq[lane_id] : 0.0f;
        const float total_sum    = warpReduceSum(ts);
        const float total_sq_sum = warpReduceSum(tsq);
        if (lane_id == 0) {
            const float mean = total_sum / H;
            const float var  = total_sq_sum / H - mean * mean;
            const float rstd = rsqrtf(var + eps);
            s_mean = mean;
            s_rstd = rstd;
            if (ln_mean) ln_mean[row] = mean;
            if (ln_rstd) ln_rstd[row] = rstd;
        }
    }
    __syncthreads();

    const float mean = s_mean;
    const float rstd = s_rstd;

    for (int i = tid; i < H; i += THREADS_PER_CTA) {
        const float v      = __bfloat162float(row_in[i]);
        const float normed = (v - mean) * rstd * ln_weight[i] +
                             (ln_bias ? ln_bias[i] : 0.0f);
        smem[i] = normed;
    }
    __syncthreads();

    quantize_from_smem<true>(smem, row_out, scales, row, H, seed, lane_id, warp_id,
                             scale_cols, n_col_blocks);
}

} // namespace

// =============================================================================
// C++ API
// =============================================================================

void layernorm_quantize_fp4_cuda(
    const void*        input,         // BF16 [M, H]
    const void*        ln_weight,     // float [H]
    const void*        ln_bias,       // float [H], may be null
    void*              fp4_out,       // PackedFP4 [M * H / 2]
    void*              scales,        // E8M0Scale: flat [M*H/32] or swizzled
    void*              ln_mean,       // float [M]
    void*              ln_rstd,       // float [M]
    int                M,
    int                H,
    float              eps,
    bool               stochastic,
    unsigned long long seed,
    uintptr_t          stream_ptr,
    int                scale_cols,    // 0 = flat; H/32 = TMEM swizzle
    int                n_col_blocks   // (scale_cols+3)/4; 0 when scale_cols==0
) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);

    // One CTA per row; dynamic shared memory = H floats for normalized values.
    const int smem_bytes = H * static_cast<int>(sizeof(float));

    if (stochastic) {
        layernorm_quantize_fp4_stochastic<<<M, THREADS_PER_CTA, smem_bytes, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(input),
            reinterpret_cast<const float*>(ln_weight),
            reinterpret_cast<const float*>(ln_bias),
            reinterpret_cast<PackedFP4*>(fp4_out),
            reinterpret_cast<E8M0Scale*>(scales),
            reinterpret_cast<float*>(ln_mean),
            reinterpret_cast<float*>(ln_rstd),
            M, H, eps, seed, scale_cols, n_col_blocks
        );
    } else {
        layernorm_quantize_fp4_nearest<<<M, THREADS_PER_CTA, smem_bytes, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(input),
            reinterpret_cast<const float*>(ln_weight),
            reinterpret_cast<const float*>(ln_bias),
            reinterpret_cast<PackedFP4*>(fp4_out),
            reinterpret_cast<E8M0Scale*>(scales),
            reinterpret_cast<float*>(ln_mean),
            reinterpret_cast<float*>(ln_rstd),
            M, H, eps, scale_cols, n_col_blocks
        );
    }

    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        throw std::runtime_error(
            std::string("CUDA error in layernorm_quantize_fp4_cuda: ") +
            cudaGetErrorString(err));
    }
}
