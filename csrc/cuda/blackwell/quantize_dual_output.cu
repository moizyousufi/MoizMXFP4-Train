// Copyright (c) 2026 Moiz Yousufi
// SPDX-License-Identifier: Apache-2.0
//
// Dual-output MXFP4 quantization.
//
// Takes input[M, N] BF16 and produces two FP4 outputs in a single pass:
//   output_A[M*N/2]:  row-major FP4,  blocks span N  (scale_cols_A = N/32)
//   output_B[N*M/2]:  col-major FP4,  blocks span M  (scale_cols_B = M/32)
//
// Both scale buffers are in TMEM block-scaled swizzle layout, ready for CUTLASS.
//
// Motivation: in the backward pass for FP4 grad_weight, grad_output is quantized
// twice — once row-major (for grad_input) and once col-major after .t().contiguous()
// (for grad_weight).  This kernel eliminates the second pass and the copy, saving
// ~4 ms per layer at 70B on B200.
//
// Constraints: M and N must both be multiples of 32.
//
// See quantize_dual_output_v3 below for the current thread layout and the
// reasoning behind the tile shape.

#include "../../common/mxfp4_format.h"
#include "quantize_native_fp4.h"
#include <cuda_runtime.h>
#include <stdexcept>
#include <cstdlib>
#include <string>

namespace {

__device__ __forceinline__ uint32_t splitmix32_dual(uint32_t x) {
    x += 0x9e3779b9u;
    x = (x ^ (x >> 16)) * 0x85ebca6bu;
    x = (x ^ (x >> 13)) * 0xc2b2ae35u;
    return x ^ (x >> 16);
}

// Stochastic-rounding noise for a run of 8 consecutive element indices.
//
// The per-element form above costs a full splitmix32 each (~16 ops x 8), which
// is why the stochastic kernel is compute-bound rather than bandwidth-bound
// (564 vs 746 GB/s on identical traffic). E2M1 carries one mantissa bit, so the
// rounding decision does not need 32 random bits: 8 bits resolves the decision
// boundary to 0.4% of a quantization step. Two hashes therefore cover all eight
// elements, one byte each.
//
// The quantizer is mid-tread (the +0.5 below), not mid-riser. Mapping a byte b
// directly as b*step - 0.25 has mean -step/2, a systematic -0.2%-of-a-step pull
// toward zero on every rounding decision -- which is exactly the bias stochastic
// rounding exists to avoid. Centering makes the mean 0 by construction.
//
// Not bit-compatible with rand01_dual; stochastic output changes (unbiasedness
// is what matters here, not reproducing the old stream).
__device__ __forceinline__ void noise_run8_dual(
    unsigned long long seed, int64_t base_idx, float* __restrict__ out
) {
    constexpr float STEP = 0.5f / 256.0f;     // noise spans [-0.25, 0.25)
    constexpr float BIAS = 0.5f * STEP - 0.25f;

    // XOR in the high word so indices past 2^32 do not alias onto the same
    // stream; below 2^32 it is zero and the stream is unchanged.
    const uint32_t h0 = splitmix32_dual(
        static_cast<uint32_t>(seed)
        ^ static_cast<uint32_t>(static_cast<uint64_t>(base_idx) * 0x9e3779b9ull)
        ^ static_cast<uint32_t>(static_cast<uint64_t>(base_idx) >> 32));
    const uint32_t h1 = splitmix32_dual(h0 ^ 0x632be59bu);

    #pragma unroll
    for (int e = 0; e < 8; e++) {
        const uint32_t w = (e < 4) ? h0 : h1;
        const uint32_t b = (w >> ((e & 3) * 8)) & 0xFFu;
        out[e] = fmaf(__int2float_rn(static_cast<int>(b)), STEP, BIAS);
    }
}

__device__ __forceinline__ float compute_scale_dual(
    float max_abs, uint8_t* exp_out, bool bit_scale
) {
    if (max_abs == 0.0f || !isfinite(max_abs)) {
        *exp_out = E8M0_EXP_BIAS;
        return 1.0f;
    }
    int exp;
    const uint32_t bits = __float_as_uint(max_abs);
    if (bit_scale && (bits & 0x7f800000u) >= 0x01800000u) {
        // max_abs = 2^e * (1 + mantissa/2^23). Starting at e-2,
        // max_abs/scale exceeds 6 exactly when the mantissa exceeds 1/2.
        // Keep the legacy path when the initial scale is subnormal (including
        // fast-math flush-to-zero behavior), and the guard above for 0/NaN/Inf.
        static_assert(E2M1_EMAX == 2 && FP4_MAX_NORMAL == 6.0f,
                      "bit scale selection assumes E2M1");
        exp = static_cast<int>(bits >> 23) - 127 - E2M1_EMAX;
        exp += (bits & 0x007fffffu) > 0x00400000u;
    } else {
        exp = static_cast<int>(floorf(log2f(max_abs))) - E2M1_EMAX;
        if ((max_abs / exp2f(static_cast<float>(exp))) > FP4_MAX_NORMAL) exp++;
    }
    exp = MXFP4_CLAMP_E8M0_EXP(exp);
    *exp_out = static_cast<uint8_t>(exp + E8M0_EXP_BIAS);
    return exp2f(static_cast<float>(exp));
}

// GELU, tanh form -- torch's approximate="tanh", the variant GPT-2 and the
// LLaMA family train with, not an approximation invented here.
//
// The erf form is what torch defaults to and was tried first, but it costs
// ~20 ops per element: on B200 it absorbed 1.104 ms into the quantize kernel
// against 2.072 ms standalone, only half the launch it removes. This output
// feeds a 4-bit quantizer whose own noise is ~3e-1 relative, and the tanh form
// differs from erf by 1.97e-4 -- 1519x below that floor. Spending 20 ops to
// place a value more precisely than the format can represent is wasted work.
//
// tanh(y) as 1 - 2/(e^2y + 1) with the fast intrinsic. Both saturations fall
// out correctly with no special cases: e^2y overflows to inf for large y giving
// t = 1, and underflows to 0 for very negative y giving t = -1.
__device__ __forceinline__ float gelu_exact(float x) {
    const float y = 0.7978845608028654f * fmaf(0.044715f, x * x * x, x);
    const float t = 1.0f - 2.0f / (__expf(2.0f * y) + 1.0f);
    return 0.5f * x * (1.0f + t);
}

// d/dx of the tanh-form GELU, times an incoming gradient.
//
// The mirror of gelu_exact for the backward pass. It must be the derivative of
// the *same* variant the forward fusion applies, or forward and backward
// describe different functions and the gradient is quietly wrong -- no error,
// just a worse model.
__device__ __forceinline__ float gelu_bwd(float g, float x) {
    constexpr float C = 0.7978845608028654f;
    const float x2 = x * x;
    const float u  = C * fmaf(0.044715f, x2 * x, x);
    const float t  = 1.0f - 2.0f / (__expf(2.0f * u) + 1.0f);
    const float du = C * fmaf(3.0f * 0.044715f, x2, 1.0f);
    return g * fmaf(0.5f * x * (1.0f - t * t), du, 0.5f * (1.0f + t));
}

// Write one E8M0 scale byte into a TMEM block-scaled swizzle buffer.
//   scales[M_dim, scale_cols] logically, written in block-swizzle order.
//   r         = row in the logical scale matrix (0 .. M_dim-1)
//   c         = col in the logical scale matrix (0 .. scale_cols-1)
//   n_col_blk = (scale_cols + 3) / 4
__device__ __forceinline__ void write_scale_swizzle(
    E8M0Scale* __restrict__ scales,
    uint8_t                 exp_byte,
    int                     r,
    int                     c,
    int                     n_col_blk
) {
    const int64_t block_out = (int64_t)(r / 128) * n_col_blk + (c / 4);
    const int     within    = (r % 32) * 16 + ((r % 128) / 32) * 4 + (c % 4);
    ((uint8_t*)scales)[block_out * 512 + within] = exp_byte;
}

// pack_two_fp4_native: identical to quantize_native_fp4.cu's helper.
//   Output byte: upper nibble = fp4(even_val), lower nibble = fp4(odd_val).
__device__ __forceinline__ uint8_t pack_two_fp4_dual(float even_val, float odd_val) {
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

// -------------------------------------------------------------------------
// quantize_dual_output_v3
//
// 64x64 tile per CTA, 512 threads, each holding 8 consecutive BF16 of a row
// loaded as one uint4 (16 B).
//
// v2 used a 32x32 tile. That capped *both* phases' contiguous store runs at
// 16 bytes, which is half a 32-byte sector, so every FP4 write moved twice the
// traffic it needed to:
//   Phase A: the 4 lanes covering one row write 16 contiguous bytes, then the
//            address jumps by N/2 to the next row.
//   Phase B: the 4 lanes covering one column write 16 contiguous bytes, then
//            the address jumps by M/2 to the next column.
// (An earlier comment claimed Phase A managed 128 contiguous bytes per warp.
// That was wrong -- a warp spans 8 different rows, so it is 8 runs of 16.)
//
// The two phases pull in opposite directions: Phase A wants wide tiles, Phase B
// wants tall ones. A square tile serves both, and 64x64 doubles each run to a
// full 32-byte sector:
//   Phase A: 8 threads x 4 B = 32 contiguous bytes per row
//   Phase B: 8 threads x 4 B = 32 contiguous bytes per column
//
// Each row and each column now spans two MXFP4 blocks rather than one, so the
// 4-lane subgroup that shares a block is selected by the high bit of the
// thread's group index.
//
// Nearest-mode output is bit-identical to every earlier version of this kernel.
// Stochastic mode is not: the noise generator is batched (see noise_run8_dual),
// which changes the random stream by design. Phase A and Phase B still derive
// their noise from different global offsets (row*N+col vs col*M+row), so the two
// outputs get independent noise.
// -------------------------------------------------------------------------

constexpr int DUAL_TM      = 64;   // tile rows
constexpr int DUAL_TN      = 64;   // tile cols
constexpr int DUAL_EPT     = 8;    // elements per thread (uint4 = 8 BF16)
constexpr int DUAL_THREADS = (DUAL_TM * DUAL_TN) / DUAL_EPT;   // 512
constexpr int DUAL_GPR     = DUAL_TN / DUAL_EPT;               // 8 groups per row
constexpr int DUAL_GPC     = DUAL_TM / DUAL_EPT;               // 8 groups per col

// ---------------------------------------------------------------------------
// Fused Random Hadamard Transform (RHT)
//
// Applied along each GEMM's contraction dimension, where it cancels exactly:
// with the same orthogonal R on both operands, (Rg)^T(Rx) = g^T R^T R x = g^T x.
// So no inverse pass is needed — the rotation only has to be *consistent*
// between the two operands, never undone.
//
// Consistency without plumbing any state: signs are derived from a fixed seed
// and the element's coordinate along the contraction dimension, mixed with that
// dimension's length. Every GEMM then pairs operands that agree:
//
//   forward      A = input   Phase A (along in)    B = weight  Phase A (along in)
//   grad_input   A = grad    Phase A (along out)   B = weight  Phase B (along out)
//   grad_weight  A = grad    Phase B (along batch) B = input   Phase B (along batch)
//
// Phase A always rotates along N indexed by the column coordinate, Phase B along
// M indexed by the row coordinate, so the pairings above line up by construction.
//
// HBS is 32 — exactly one MXFP4 block, so the rotation mixes precisely the
// elements that share a scale. That is the point: flattening the within-block
// distribution lowers the block absmax and raises effective precision for every
// other element in the block.
//
// Cost: 3 butterfly stages in registers over the 8 elements a thread holds, plus
// 2 cross-lane stages over the 4 threads sharing the block. No extra HBM traffic.
// ---------------------------------------------------------------------------

#define RHT_FIXED_SEED 0x5eed1234u

// Rademacher sign for coordinate k along a contraction dimension of length dim.
// Mixing dim in keeps forward (K=in_features) and grad_input (K=out_features)
// statistically independent while both operands of either still agree.
__device__ __forceinline__ float rht_sign(int dim, int64_t k) {
    uint32_t h = splitmix32_dual(RHT_FIXED_SEED ^ static_cast<uint32_t>(dim));
    h = splitmix32_dual(h ^ static_cast<uint32_t>(k)
                          ^ static_cast<uint32_t>(static_cast<uint64_t>(k) >> 32));
    return (h & 1u) ? -1.0f : 1.0f;
}

// In-place normalized 32-point RHT over one MXFP4 block: sign flip, then FWHT.
// v[] holds 8 contiguous elements; 4 lanes (lane_in_block 0..3) cover the block.
__device__ __forceinline__ void rht32_inplace(
    float* __restrict__ v, int dim, int64_t base_coord,
    unsigned sg_mask, int lane_in_block
) {
    #pragma unroll
    for (int e = 0; e < 8; e++) v[e] *= rht_sign(dim, base_coord + e);

    // Strides 1,2,4 are inside this thread's 8 contiguous elements.
    #pragma unroll
    for (int st = 1; st < 8; st <<= 1) {
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            if ((i & st) == 0) {
                const float a = v[i], b = v[i + st];
                v[i] = a + b; v[i + st] = a - b;
            }
        }
    }

    // Strides 8 and 16 cross lanes. The 4 lanes sharing a block are 4-aligned in
    // the warp, so an XOR on the warp lane id gives the right partner.
    #pragma unroll
    for (int lb = 1; lb <= 2; lb <<= 1) {
        const bool is_low = ((lane_in_block & lb) == 0);
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            const float o = __shfl_xor_sync(sg_mask, v[i], lb);
            v[i] = is_low ? (v[i] + o) : (o - v[i]);
        }
    }

    constexpr float NORM = 0.17677669529663687f;   // 1/sqrt(32)
    #pragma unroll
    for (int e = 0; e < 8; e++) v[e] *= NORM;
}

// Max over the 4 lanes sharing one 32-element MXFP4 block.
__device__ __forceinline__ float subgroupReduceMax4Dual(float val, unsigned mask) {
    #pragma unroll
    for (int off = 2; off > 0; off >>= 1)
        val = fmaxf(val, __shfl_down_sync(mask, val, off));
    return val;
}

// Tile width multiplier. TN_MULT=1 is the original 64x64 tile; TN_MULT=2 makes
// it 64x128, which addresses two separately measured problems with one knob.
//
//   Scale writes. write_scale_swizzle's only contiguous dimension is c%4, so a
//   tile spanning W columns emits its E8M0 bytes in runs of min(W/32, 4). At
//   TN=64 that is 2-byte runs; at TN=128, 4-byte runs. Measured on B200, the
//   swizzled scale write costs 20% against flat unswizzled scales -- 2.688 vs
//   2.247 ms on [65536, 28672].
//
//   Load parallelism. In the default preload path threads stay at DUAL_THREADS,
//   so each thread carries TN_MULT uint4 loads, all issued before any is
//   consumed: 32 B in flight per thread instead of 16. That is the change that
//   took the single-output kernel from 2211 to 2426 GB/s (BENCHMARKS.md, v6 ->
//   v7). STREAM_LOADS tests whether retaining 64x128 stores and scale grouping
//   while consuming one load at a time avoids the B200 48/80-byte local frame.
//
// Output is bit-identical across TN_MULT. The same elements fall in the same
// 32-element blocks, and stochastic noise is seeded by global element index
// rather than by thread, so the tiling never reaches the values. That is worth
// preserving deliberately -- a wrong answer here is a silently wrong gradient,
// not a crash -- and it is what tests/test_dual_output_tiling.py asserts.
//
// Phase B still emits 2-byte scale runs: its contiguous axis is the row-block
// index, which spans DUAL_TM, not TN. Fixing that needs TM=128 and is a
// separate change.
template <bool STOCH_A, bool STOCH_B, bool RHT, int TN_MULT, bool GELU,
          bool GELU_BWD, bool BIT_SCALE, bool STREAM_LOADS>
__global__ __launch_bounds__(DUAL_THREADS) void quantize_dual_output_v3(
    const __nv_bfloat16* __restrict__ input,       // [M, N]
    const __nv_bfloat16* __restrict__ pre_act,     // [M, N] pre-activation, GELU_BWD only
    PackedFP4*           __restrict__ output_A,    // [M*N/2]  row-major
    E8M0Scale*           __restrict__ scales_A,    // TMEM swizzle, [M, N/32]
    PackedFP4*           __restrict__ output_B,    // [N*M/2]  col-major
    E8M0Scale*           __restrict__ scales_B,    // TMEM swizzle, [N, M/32]
    int                               M,
    int                               N,
    int                               n_col_blk_A,
    int                               n_col_blk_B,
    unsigned long long                seed
) {
    constexpr bool bit_scale = BIT_SCALE;
    constexpr int TN    = DUAL_TN * TN_MULT;                    // tile columns
    constexpr int GPR   = TN / DUAL_EPT;                        // col groups per row
    constexpr int GPC   = DUAL_TM / DUAL_EPT;                   // row groups per col
    constexpr int ILP   = (DUAL_TM * GPR) / DUAL_THREADS;       // uint4 per thread
    constexpr int ILP_B = (TN * GPC) / DUAL_THREADS;            // Phase B passes
    static_assert(DUAL_TM * GPR == DUAL_THREADS * ILP, "tile must divide evenly");
    static_assert(TN * GPC == DUAL_THREADS * ILP_B, "tile must divide evenly");

    // +1 float per row keeps Phase B's strided column reads to 2-way conflicts.
    __shared__ float smem[DUAL_TM][TN + 1];

    const int t    = threadIdx.x;
    const int lane = t & 31;
    // 4 consecutive lanes share a block in both phases.
    const unsigned sg_mask = 0xFu << (lane & ~3);
    const bool     leader  = (lane & 3) == 0;

    const int tile_row = blockIdx.x * DUAL_TM;
    const int tile_col = blockIdx.y * TN;

    // Preload retains ILP independent HBM requests, at the expense of a
    // thread-local stack frame on B200's 64x128 specialization. The streaming
    // variant keeps one register-sized input (and optional pre-activation) at a
    // time, while the shared-memory tile and final output layout stay identical.
    constexpr int LIVE_LOADS = STREAM_LOADS ? 1 : ILP;
    uint4 raw[LIVE_LOADS];
    uint4 rawp[GELU_BWD ? LIVE_LOADS : 1];
    bool  fast[LIVE_LOADS];
    if constexpr (!STREAM_LOADS) {
        #pragma unroll
        for (int i = 0; i < ILP; i++) {
            const int g   = t + i * DUAL_THREADS;
            const int row = tile_row + g / GPR;
            const int col = tile_col + (g % GPR) * DUAL_EPT;
            fast[i] = (row < M && col + DUAL_EPT - 1 < N);
            if (fast[i]) {
                raw[i] = *reinterpret_cast<const uint4*>(input + (size_t)row * N + col);
                if constexpr (GELU_BWD)
                    rawp[i] = *reinterpret_cast<const uint4*>(pre_act + (size_t)row * N + col);
            }
        }
    }

    // ====== Phase A: row-major, blocks span N ======
    // Not unrolled: one iteration's working set stays live at a time, so the
    // extra bytes in flight cost registers only for the uint4s themselves.
    #pragma unroll 1
    for (int i = 0; i < ILP; i++) {
        const int g   = t + i * DUAL_THREADS;
        const int r   = g / GPR;
        const int cg  = g % GPR;
        const int row = tile_row + r;
        const int col = tile_col + cg * DUAL_EPT;
        const int load_index = STREAM_LOADS ? 0 : i;
        if constexpr (STREAM_LOADS) {
            fast[0] = (row < M && col + DUAL_EPT - 1 < N);
            if (fast[0]) {
                raw[0] = *reinterpret_cast<const uint4*>(input + (size_t)row * N + col);
                if constexpr (GELU_BWD)
                    rawp[0] = *reinterpret_cast<const uint4*>(pre_act + (size_t)row * N + col);
            }
        }

        float v[DUAL_EPT];
        if (fast[load_index]) {
            const __nv_bfloat16* p = reinterpret_cast<const __nv_bfloat16*>(&raw[load_index]);
            #pragma unroll
            for (int e = 0; e < DUAL_EPT; e++) v[e] = __bfloat162float(p[e]);
        } else {
            #pragma unroll
            for (int e = 0; e < DUAL_EPT; e++)
                v[e] = (row < M && col + e < N)
                       ? __bfloat162float(input[(size_t)row * N + col + e]) : 0.0f;
        }

        // GELU before anything else consumes v[]: Phase A quantizes it, Phase B
        // stages it, and both must see the activated value. Folding it here is
        // what removes the separate F.gelu launch and its full read+write of the
        // hidden tensor -- 2.075 ms at 70B, measured.
        if constexpr (GELU) {
            #pragma unroll
            for (int e = 0; e < DUAL_EPT; e++) v[e] = gelu_exact(v[e]);
        }

        // Backward mirror: v[] holds the incoming gradient, rawp the
        // pre-activation. Chaining here removes a full read+write of the
        // gradient tensor between gelu_backward and this quantize.
        if constexpr (GELU_BWD) {
            float pv[DUAL_EPT];
            if (fast[load_index]) {
                const __nv_bfloat16* pp = reinterpret_cast<const __nv_bfloat16*>(&rawp[load_index]);
                #pragma unroll
                for (int e = 0; e < DUAL_EPT; e++) pv[e] = __bfloat162float(pp[e]);
            } else {
                #pragma unroll
                for (int e = 0; e < DUAL_EPT; e++)
                    pv[e] = (row < M && col + e < N)
                            ? __bfloat162float(pre_act[(size_t)row * N + col + e]) : 0.0f;
            }
            #pragma unroll
            for (int e = 0; e < DUAL_EPT; e++) v[e] = gelu_bwd(v[e], pv[e]);
        }

        // Stage the unrotated values for Phase B, which rotates along M instead.
        #pragma unroll
        for (int e = 0; e < DUAL_EPT; e++) smem[r][cg * DUAL_EPT + e] = v[e];

        float vA[DUAL_EPT];
        #pragma unroll
        for (int e = 0; e < DUAL_EPT; e++) vA[e] = v[e];
        if constexpr (RHT) rht32_inplace(vA, N, (int64_t)col, sg_mask, lane & 3);

        float local = 0.0f;
        #pragma unroll
        for (int e = 0; e < DUAL_EPT; e++) local = fmaxf(local, fabsf(vA[e]));
        float max_val = subgroupReduceMax4Dual(local, sg_mask);
        max_val = __shfl_sync(sg_mask, max_val, (lane & ~3));

        float   scale_val = 1.0f;
        uint8_t exp_byte  = E8M0_EXP_BIAS;
        if (leader && row < M) scale_val = compute_scale_dual(max_val, &exp_byte, bit_scale);
        scale_val = __shfl_sync(sg_mask, scale_val, (lane & ~3));

        float noise[DUAL_EPT];
        if (STOCH_A) noise_run8_dual(seed, (int64_t)row * N + col, noise);

        float n[DUAL_EPT];
        #pragma unroll
        for (int e = 0; e < DUAL_EPT; e++) {
            n[e] = (row < M && col + e < N) ? vA[e] / scale_val : 0.0f;
            if (STOCH_A && row < M && col + e < N) n[e] += noise[e];
        }

        if (row < M && col + DUAL_EPT - 1 < N) {
            uint32_t packed = (uint32_t)pack_two_fp4_dual(n[0], n[1])
                            | ((uint32_t)pack_two_fp4_dual(n[2], n[3]) <<  8)
                            | ((uint32_t)pack_two_fp4_dual(n[4], n[5]) << 16)
                            | ((uint32_t)pack_two_fp4_dual(n[6], n[7]) << 24);
            *reinterpret_cast<uint32_t*>(&output_A[(size_t)row * (N >> 1) + (col >> 1)])
                = packed;
        } else {
            #pragma unroll
            for (int e = 0; e < DUAL_EPT; e += 2)
                if (row < M && col + e < N)
                    output_A[(size_t)row * (N >> 1) + ((col + e) >> 1)].data =
                        pack_two_fp4_dual(n[e], n[e + 1]);
        }

        // Each row spans TN/32 blocks; this thread's block is cg / 4.
        if (leader && row < M)
            write_scale_swizzle(scales_A, exp_byte, row,
                                (tile_col >> 5) + (cg >> 2), n_col_blk_A);
    }

    __syncthreads();

    // ====== Phase B: col-major, blocks span M ======
    #pragma unroll 1
    for (int i = 0; i < ILP_B; i++) {
        const int s   = t + i * DUAL_THREADS;
        const int cs  = s / GPC;                        // column within tile
        const int cB  = tile_col + cs;                  // column in the input
        const int rg  = s % GPC;                        // row group within tile
        const int rB0 = tile_row + rg * DUAL_EPT;       // first row this lane owns

        float w[DUAL_EPT];
        #pragma unroll
        for (int e = 0; e < DUAL_EPT; e++)
            w[e] = smem[rg * DUAL_EPT + e][cs];

        if constexpr (RHT) rht32_inplace(w, M, (int64_t)rB0, sg_mask, lane & 3);

        float local = 0.0f;
        #pragma unroll
        for (int e = 0; e < DUAL_EPT; e++) local = fmaxf(local, fabsf(w[e]));
        float max_B = subgroupReduceMax4Dual(local, sg_mask);
        max_B = __shfl_sync(sg_mask, max_B, (lane & ~3));

        float   scale_B = 1.0f;
        uint8_t exp_B   = E8M0_EXP_BIAS;
        if (leader && cB < N) scale_B = compute_scale_dual(max_B, &exp_B, bit_scale);
        scale_B = __shfl_sync(sg_mask, scale_B, (lane & ~3));

        float noise[DUAL_EPT];
        if (STOCH_B) noise_run8_dual(seed, (int64_t)cB * M + rB0, noise);

        float n[DUAL_EPT];
        #pragma unroll
        for (int e = 0; e < DUAL_EPT; e++) {
            n[e] = (rB0 + e < M && cB < N) ? w[e] / scale_B : 0.0f;
            if (STOCH_B && rB0 + e < M && cB < N) n[e] += noise[e];
        }

        if (cB < N && rB0 + DUAL_EPT - 1 < M) {
            uint32_t packed = (uint32_t)pack_two_fp4_dual(n[0], n[1])
                            | ((uint32_t)pack_two_fp4_dual(n[2], n[3]) <<  8)
                            | ((uint32_t)pack_two_fp4_dual(n[4], n[5]) << 16)
                            | ((uint32_t)pack_two_fp4_dual(n[6], n[7]) << 24);
            *reinterpret_cast<uint32_t*>(&output_B[(size_t)cB * (M >> 1) + (rB0 >> 1)])
                = packed;
        } else {
            #pragma unroll
            for (int e = 0; e < DUAL_EPT; e += 2)
                if (cB < N && rB0 + e < M)
                    output_B[(size_t)cB * (M >> 1) + ((rB0 + e) >> 1)].data =
                        pack_two_fp4_dual(n[e], n[e + 1]);
        }

        // Each column spans DUAL_TM/32 blocks; this thread's block is rg / 4.
        if (leader && cB < N)
            write_scale_swizzle(scales_B, exp_B, cB,
                                (tile_row >> 5) + (rg >> 2), n_col_blk_B);
    }
}

}  // namespace

bool quantize_dual_output_v4_try(
    const void* input, const void* pre_act,
    void* output_A, void* scales_A, void* output_B, void* scales_B,
    int M, int N, int n_col_blk_A, int n_col_blk_B,
    bool stoch_A, bool stoch_B, unsigned long long seed, bool use_generator,
    uintptr_t stream_ptr, bool rht, bool gelu);

// =============================================================================
// C++ API (extern "C" so bindings.cpp can declare it without mangling)
// =============================================================================

// Launch the dual-output quantization kernel.
//   input    [M, N] BF16 (must be contiguous, M%32==0, N%32==0)
//   output_A [M*N/2] uint8  — row-major packed FP4
//   scales_A [swizzled]     — TMEM scales for output_A
//   output_B [N*M/2] uint8  — col-major packed FP4
//   scales_B [swizzled]     — TMEM scales for output_B
//   stoch_A / stoch_B: rounding mode for each output
extern "C" void quantize_dual_output_fp4_cuda(
    const void*        input,
    void*              output_A,
    void*              scales_A,
    void*              output_B,
    void*              scales_B,
    int                M,
    int                N,
    int                n_col_blk_A,  // (N/32 + 3)/4
    int                n_col_blk_B,  // (M/32 + 3)/4
    bool               stoch_A,
    bool               stoch_B,
    unsigned long long seed,
    bool               use_generator,
    uintptr_t          stream_ptr,
    bool               rht,
    bool               gelu,
    const void*        pre_act
) {
    // v4 (quantize_dual_output_v4.cu) unless MXFP4_DUAL_KERNEL=v3 or
    // dual_set_kernel(3). It handles whole-tile shapes without RHT. Invalid
    // flag combinations stay here, so the errors below are unchanged.
    const bool v4_valid = !(gelu && pre_act) && !(pre_act && stoch_A != stoch_B)
                          && !(gelu && (stoch_A || stoch_B));
    if (v4_valid && quantize_dual_output_v4_try(input, pre_act, output_A, scales_A,
                                                output_B, scales_B, M, N, n_col_blk_A,
                                                n_col_blk_B, stoch_A, stoch_B, seed,
                                                use_generator, stream_ptr, rht, gelu))
        return;

    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    // v3 takes its stochastic seed as a kernel argument, so a captured CUDA
    // graph would replay the same rounding noise every step. Refuse rather
    // than silently correlate the gradient noise across steps.
    if (stoch_A || stoch_B) {
        cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &capture) == cudaSuccess
                && capture != cudaStreamCaptureStatusNone)
            throw std::runtime_error(
                "quantize_dual_output: v3 stochastic rounding is not CUDA-graph safe "
                "(its seed would be captured). Use MXFP4_DUAL_KERNEL=v4, which reads "
                "the CUDA generator's graph-safe Philox state, with whole-tile shapes.");
    }

    // 512 threads per 64x64 tile: each thread carries 8 BF16 (one uint4), which
    // puts enough bytes in flight to saturate B200's HBM, and the square tile
    // gives both phases a full 32-byte sector of contiguous stores.
    // ceil-div so tiles running past the edge are handled by the in-kernel bounds
    // guards (M and N are multiples of 32, not necessarily of 64).
    // TN_MULT=2 (64x128 tile) turns the 2-byte scale-write runs into 4-byte runs
    // and puts 32 B in flight per thread instead of 16, but doubles shared memory
    // to 32.25 KB per block. The configured B200 carveout allows at most 3 wide
    // CTAs per SM versus 7 narrow (Nsight Compute, 2026-09-23); register count
    // may constrain occupancy further. Consumer Blackwell defaults to narrow.
    // MXFP4_DUAL_TN_MULT overrides for A/B measurement.
    // Explicit tile override is a measurement control and always wins.
    static const int tile_override = [] {
        if (const char* e = std::getenv("MXFP4_DUAL_TN_MULT")) {
            const int v = std::atoi(e);
            if (v == 1 || v == 2) return v;
        }
        return 0;
    }();
    static const bool profiled_tile = [] {
        const char* e = std::getenv("MXFP4_DUAL_TILE_POLICY");
        if (e && *e && std::string(e) != "profiled")
            throw std::runtime_error("MXFP4_DUAL_TILE_POLICY must be 'profiled' or unset");
        return e && *e;
    }();
    static const int default_tile = [] {
#if defined(MXFP4_SM_ARCH) && (MXFP4_SM_ARCH >= 1200)
        return 1;
#else
        return 2;
#endif
    }();
    int tn_mult = tile_override ? tile_override : default_tile;
    // B200 2026-09-23 counter archive: the narrower tile is 4.6-10.4% faster
    // for these precise modes/shapes and avoids local-stack traffic; GELU
    // forward is 5.1% faster with the wide tile. Do not extrapolate to other
    // shapes (the older 70B workload preferred the wide tile). The paired B200
    // whole-model run confirms a 1.56% step-time reduction when opting in.
    if (!tile_override && profiled_tile && !rht && M == 8192 &&
        ((N == 2048 && !gelu && !pre_act && stoch_A == stoch_B) ||
         (N == 8192 && pre_act && stoch_A && stoch_B && !gelu) ||
         (N == 50304 && !pre_act && stoch_A && stoch_B && !gelu))) {
        tn_mult = 1;
    }

    // Experimental, process-local A/B control. Keep the current default until
    // whole-step measurements on B200 establish a benefit.
    static const bool bit_scale = [] {
        const char* e = std::getenv("MXFP4_DUAL_BIT_SCALE");
        return e && std::string(e) == "1";
    }();
    static const bool stream_wide = [] {
        const char* e = std::getenv("MXFP4_DUAL_WIDE_LOADS");
        if (!e || !*e || std::string(e) == "preload") return false;
        if (std::string(e) == "stream") return true;
        throw std::runtime_error("MXFP4_DUAL_WIDE_LOADS must be 'preload' or 'stream'");
    }();

    const int tile_n = DUAL_TN * tn_mult;
    dim3 grid((M + DUAL_TM - 1) / DUAL_TM, (N + tile_n - 1) / tile_n);
    dim3 block(DUAL_THREADS);

    auto* inp  = reinterpret_cast<const __nv_bfloat16*>(input);
    auto* pre  = reinterpret_cast<const __nv_bfloat16*>(pre_act);
    auto* outA = reinterpret_cast<PackedFP4*>(output_A);
    auto* sclA = reinterpret_cast<E8M0Scale*>(scales_A);
    auto* outB = reinterpret_cast<PackedFP4*>(output_B);
    auto* sclB = reinterpret_cast<E8M0Scale*>(scales_B);

#define DUAL_LAUNCH_BITS(SA, SB, R, TM, G, GB, BS, STREAM)                   \
    quantize_dual_output_v3<SA, SB, R, TM, G, GB, BS, STREAM><<<grid, block, 0, stream>>>( \
        inp, pre, outA, sclA, outB, sclB, M, N, n_col_blk_A, n_col_blk_B, seed)
// Dispatch by the literal tile size so no unused 64x64-stream kernels inflate
// the JIT binary. The 64x128 path retains separate compile-time specializations.
#define DUAL_LAUNCH_TB_1(SA, SB, R, G, GB)                                   \
    do { if (bit_scale) DUAL_LAUNCH_BITS(SA, SB, R, 1, G, GB, true, false);    \
         else           DUAL_LAUNCH_BITS(SA, SB, R, 1, G, GB, false, false);   \
    } while (0)
#define DUAL_LAUNCH_TB_2(SA, SB, R, G, GB)                                   \
    do { if (bit_scale) {                                                       \
             if (stream_wide) DUAL_LAUNCH_BITS(SA, SB, R, 2, G, GB, true, true); \
             else             DUAL_LAUNCH_BITS(SA, SB, R, 2, G, GB, true, false); \
         } else {                                                               \
             if (stream_wide) DUAL_LAUNCH_BITS(SA, SB, R, 2, G, GB, false, true); \
             else             DUAL_LAUNCH_BITS(SA, SB, R, 2, G, GB, false, false); \
         } } while (0)
#define DUAL_LAUNCH_TB_BY_SIZE(TM, SA, SB, R, G, GB) DUAL_LAUNCH_TB_##TM(SA, SB, R, G, GB)
#define DUAL_LAUNCH_TB(SA, SB, R, TM, G, GB)                                 \
    DUAL_LAUNCH_TB_BY_SIZE(TM, SA, SB, R, G, GB)
#define DUAL_LAUNCH_T(SA, SB, R, TM, G) DUAL_LAUNCH_TB(SA, SB, R, TM, G, false)

    // GELU-backward chaining, the mirror of the gelu flag. Stochastic is the
    // point here rather than an edge case: this fuses into the *gradient*
    // quantize, which is exactly where stochastic rounding is required, so both
    // stochastic combinations that the backward path actually uses are
    // instantiated and the nearest ones are not.
    if (pre_act != nullptr) {
        if (gelu)
            throw std::runtime_error(
                "quantize_dual_output: gelu and pre_act are the forward and "
                "backward halves of the same fusion and cannot both be set");
        if (rht)
            throw std::runtime_error(
                "quantize_dual_output: pre_act with rht is not instantiated");
        if (stoch_A && stoch_B) {
            if (tn_mult == 2) DUAL_LAUNCH_TB(true, true, false, 2, false, true);
            else              DUAL_LAUNCH_TB(true, true, false, 1, false, true);
        } else if (!stoch_A && !stoch_B) {
            if (tn_mult == 2) DUAL_LAUNCH_TB(false, false, false, 2, false, true);
            else              DUAL_LAUNCH_TB(false, false, false, 1, false, true);
        } else {
            throw std::runtime_error(
                "quantize_dual_output: pre_act requires stoch_A == stoch_B");
        }
        cudaError_t berr = cudaGetLastError();
        if (berr != cudaSuccess)
            throw std::runtime_error(
                std::string("CUDA error in quantize_dual_output_fp4_cuda (gelu_bwd): ") +
                cudaGetErrorString(berr));
        return;
    }
#define DUAL_LAUNCH(SA, SB, R)                                                 \
    do { if (tn_mult == 2) DUAL_LAUNCH_T(SA, SB, R, 2, false);                 \
         else              DUAL_LAUNCH_T(SA, SB, R, 1, false); } while (0)

    // GELU is only instantiated for the nearest/nearest case. It exists to fuse
    // the forward MLP's activation, where neither output is stochastic; pairing
    // it with the stochastic combinations would double the template instantiations
    // of this file for paths that cannot use it.
    if (gelu) {
        if (stoch_A || stoch_B)
            throw std::runtime_error(
                "quantize_dual_output: gelu=True is forward-only and requires "
                "stoch_A=stoch_B=False");
        if (rht) { if (tn_mult == 2) DUAL_LAUNCH_T(false, false, true,  2, true);
                   else              DUAL_LAUNCH_T(false, false, true,  1, true); }
        else     { if (tn_mult == 2) DUAL_LAUNCH_T(false, false, false, 2, true);
                   else              DUAL_LAUNCH_T(false, false, false, 1, true); }
        cudaError_t gerr = cudaGetLastError();
        if (gerr != cudaSuccess)
            throw std::runtime_error(
                std::string("CUDA error in quantize_dual_output_fp4_cuda (gelu): ") +
                cudaGetErrorString(gerr));
        return;
    }

    if (rht) {
        if      ( stoch_A &&  stoch_B) DUAL_LAUNCH(true,  true,  true);
        else if ( stoch_A && !stoch_B) DUAL_LAUNCH(true,  false, true);
        else if (!stoch_A &&  stoch_B) DUAL_LAUNCH(false, true,  true);
        else                           DUAL_LAUNCH(false, false, true);
    } else {
        if      ( stoch_A &&  stoch_B) DUAL_LAUNCH(true,  true,  false);
        else if ( stoch_A && !stoch_B) DUAL_LAUNCH(true,  false, false);
        else if (!stoch_A &&  stoch_B) DUAL_LAUNCH(false, true,  false);
        else                           DUAL_LAUNCH(false, false, false);
    }
#undef DUAL_LAUNCH
#undef DUAL_LAUNCH_T
#undef DUAL_LAUNCH_TB
#undef DUAL_LAUNCH_TB_BY_SIZE
#undef DUAL_LAUNCH_TB_2
#undef DUAL_LAUNCH_TB_1
#undef DUAL_LAUNCH_BITS

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
        throw std::runtime_error(
            std::string("CUDA error in quantize_dual_output_fp4_cuda: ") +
            cudaGetErrorString(err));
}
