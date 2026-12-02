// Copyright (c) 2026 Moiz Yousufi
// SPDX-License-Identifier: Apache-2.0
//
// Dual-output MXFP4 quantization, v4 (default): an instruction-count rewrite of v3.
//
// Same contract as quantize_dual_output_v3 (quantize_dual_output.cu): input
// [M, N] BF16 -> output_A row-major FP4 with blocks along N, output_B
// col-major FP4 with blocks along M, both scale buffers in the TMEM block
// swizzle, even element in the HIGH nibble.
//
// Why a rewrite rather than another tile: B200 Nsight Compute (archive
// b200_quant_counters_20260923_003853) measured v3 at 51 (nearest) and 64
// (stochastic, fused GELU) executed thread-instructions per element, with
// 68-78% of issue slots busy and "not selected" as the top stall. The kernel
// is issue-bound. To be memory-bound instead, B200 needs roughly 12-17
// instructions per element (3.06 bytes/element against ~6.3 TB/s). Tile
// shape, load staging and bit-based scales all left the per-element count
// alone, which is why each was worth <=5%.
//
// Where v4 cuts per element:
//   * One thread owns a whole 32-element block in both phases, so there is no
//     4-lane shuffle reduction, broadcast or leader-only divergent branch.
//   * Scales come from the exponent bits of the absmax (branch-free). Blocks
//     outside the normal range (all-subnormal, Inf/NaN) take a __noinline__
//     copy of v3's arithmetic, so results stay byte-identical.
//   * Full interior tiles only (M,N multiples of the tile). No per-element
//     bounds predicates; v3 handles every other shape.
//   * Plain (non-GELU) blocks stay packed BF16x2: absmax is
//     HMNMX2.XORSIGN.ABS, the power-of-two scaling is an exact HMUL2, and
//     cvt.rn.satfinite.e2m1x2.bf16x2 converts two elements per instruction.
//   * The tile arrives by cp.async into an XOR-swizzled shared buffer that is
//     conflict-free for 16-byte row reads (Phase A) and 4-byte column reads
//     (Phase B).
//   * Scales are staged per tile and written as whole 512-byte swizzle blocks
//     (128x128 tiles), not 1-2 byte scattered stores.
//
// Stochastic rounding is also CORRECTED here. v3 adds fixed +-0.25 noise in
// scaled units, then rounds to nearest. E2M1 spacing is 0.5 below 2 but 1 in
// [2,4) and 2 in [4,6], so v3 is unbiased only for |x/scale| < 2. Measured
// bias: +-0.203 in [2,4); in [4,6] it is exactly round-to-nearest. That covers
// 15-30% of gradient elements, the largest ones in each block. v4 rounds
// against the true neighbouring grid points:
//   * sm_100a: hardware cvt.rs.satfinite.e2m1x4.f32 with 32 random bits per
//     four elements. Its nibble order is checked once at runtime (see
//     v4_sr_calibrate). If the check fails, v4 falls back to software.
//   * elsewhere, or MXFP4_SR_IMPL=sw: an exact software rounding in the
//     E2M1 code domain. The code c(a) = min(2a, a+2, a/2+4) maps [0,6] onto
//     [0,7] piecewise-linearly, so floor(c + U) with U ~ U[0,1) is stochastic
//     rounding between the true neighbours. 8 random bits per element, centred.
//
// Randomness: one 32-bit word per four consecutive elements along the block
// axis. It is derived from the element index, so it is independent of tiling.
// Phase A and Phase B use different keys, derived in-kernel from a PyTorch
// PhiloxCudaState: either (explicit seed, 0), or the default CUDA generator's
// state when no seed is given. The generator path is graph-safe: under CUDA
// graph capture the offset is read from device memory, so every replay draws
// new randomness instead of repeating the captured seed.

#include "../../common/mxfp4_format.h"
#include <ATen/cuda/CUDAGeneratorImpl.h>
#include <ATen/cuda/PhiloxCudaState.h>
#include <ATen/cuda/detail/UnpackRaw.cuh>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace {

constexpr int V4_THREADS = 256;

// SR implementation selector, a template parameter so each variant is
// branch-free: software, or hardware with the first cvt.rs operand in the
// most- or least-significant nibble.
constexpr int SR_SW = 0;
constexpr int SR_HW_MSB = 1;
constexpr int SR_HW_LSB = 2;

// XOR swizzle of 16-byte chunks within a shared-memory row. The low three bits
// make eight consecutive rows hit eight different bank groups (Phase A);
// row bit 5 separates rows r and r+32 (Phase B reads two 32-row groups per
// warp).
__device__ __forceinline__ int v4_swz(int row) {
    return (row & 7) ^ (((row >> 5) & 1) << 2);
}

__device__ __forceinline__ void v4_cp_async16(void* smem, const void* gmem) {
    const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(s), "l"(gmem));
}

__device__ __forceinline__ void v4_cp_async_wait_all() {
    asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;\n" ::: "memory");
}

// Stage an R x 128 BF16 tile (256-byte rows, 16 chunks each).
template <int R>
__device__ __forceinline__ void v4_stage_bf16(uint8_t* tile, const __nv_bfloat16* src,
                                              int row0, int col0, int N, int t) {
    #pragma unroll
    for (int i = 0; i < R * 16 / V4_THREADS; i++) {
        const int q = t + i * V4_THREADS, r = q >> 4, ch = q & 15;
        v4_cp_async16(tile + r * 256 + ((ch ^ v4_swz(r)) << 4),
                      src + (size_t)(row0 + r) * N + col0 + ch * 8);
    }
}

// ---------------------------------------------------------------------------
// Packed BF16 helpers
// ---------------------------------------------------------------------------

__device__ __forceinline__ uint32_t v4_absmax2(uint32_t a, uint32_t b) {
    uint32_t d;
    asm("max.xorsign.abs.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
    return d;
}

__device__ __forceinline__ uint32_t v4_mul2(uint32_t a, uint32_t b) {
    uint32_t d;
    asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
    return d;
}

// Four BF16x2 words -> 8 FP4 codes. The instruction puts each word's LOW half
// in the LOW nibble; callers arrange which element that is.
__device__ __forceinline__ uint32_t v4_cvt8_bf16(uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3) {
    uint32_t d;
    asm("{\n .reg .b8 b0, b1, b2, b3;\n"
        " cvt.rn.satfinite.e2m1x2.bf16x2 b0, %1;\n"
        " cvt.rn.satfinite.e2m1x2.bf16x2 b1, %2;\n"
        " cvt.rn.satfinite.e2m1x2.bf16x2 b2, %3;\n"
        " cvt.rn.satfinite.e2m1x2.bf16x2 b3, %4;\n"
        " mov.b32 %0, {b0, b1, b2, b3};\n}"
        : "=r"(d) : "r"(w0), "r"(w1), "r"(w2), "r"(w3));
    return d;
}

__device__ __forceinline__ uint32_t v4_swap_nibbles(uint32_t d) {
    return ((d >> 4) & 0x0F0F0F0Fu) | ((d << 4) & 0xF0F0F0F0u);
}

// Eight f32 -> 8 FP4 codes; the first source of each cvt is the even element
// and lands in the HIGH nibble (identical to v3's pack_two_fp4_dual).
__device__ __forceinline__ uint32_t v4_cvt8_f32(const float* n) {
    uint32_t d;
    asm("{\n .reg .b8 b0, b1, b2, b3;\n"
        " cvt.rn.satfinite.e2m1x2.f32 b0, %1, %2;\n"
        " cvt.rn.satfinite.e2m1x2.f32 b1, %3, %4;\n"
        " cvt.rn.satfinite.e2m1x2.f32 b2, %5, %6;\n"
        " cvt.rn.satfinite.e2m1x2.f32 b3, %7, %8;\n"
        " mov.b32 %0, {b0, b1, b2, b3};\n}"
        : "=r"(d)
        : "f"(n[0]), "f"(n[1]), "f"(n[2]), "f"(n[3]),
          "f"(n[4]), "f"(n[5]), "f"(n[6]), "f"(n[7]));
    return d;
}

__device__ __forceinline__ float v4_lo(uint32_t w) { return __uint_as_float(w << 16); }
__device__ __forceinline__ float v4_hi(uint32_t w) { return __uint_as_float(w & 0xFFFF0000u); }

// ---------------------------------------------------------------------------
// Scales
// ---------------------------------------------------------------------------

struct V4Scale {
    uint32_t expb;     // E8M0 byte
    uint32_t inv;      // f32 bits of 2^-E
    bool     fast;
};

// Scale from the f32 bits of a non-negative absmax. Equal to v3's
// compute_scale_dual (legacy log2 path) whenever the result is `fast`: the
// final exponent is the smallest E with absmax <= 6 * 2^E in both, which
// tests/test_dual_bit_scale.py pins for v3's bit path.
__device__ __forceinline__ V4Scale v4_scale(uint32_t ab) {
    V4Scale s;
    const uint32_t be = ab >> 23;
    if (ab == 0u) {
        s.expb = E8M0_EXP_BIAS; s.inv = 0x3F800000u; s.fast = true;
    } else if (be >= 3u && be <= 254u) {
        static_assert(E2M1_EMAX == 2 && FP4_MAX_NORMAL == 6.0f, "bit scale assumes E2M1");
        const int E = (int)be - 127 - E2M1_EMAX + ((ab & 0x007FFFFFu) > 0x00400000u);
        s.expb = (uint32_t)(E + E8M0_EXP_BIAS);
        s.inv = (uint32_t)(127 - E) << 23;
        s.fast = true;
    } else {
        s.expb = 0; s.inv = 0; s.fast = false;
    }
    return s;
}

// v3's compute_scale_dual, legacy path, verbatim. Only reached for blocks the
// bit path does not cover.
__device__ __forceinline__ float v4_legacy_scale(float max_abs, uint32_t* expb) {
    if (max_abs == 0.0f || !isfinite(max_abs)) {
        *expb = E8M0_EXP_BIAS;
        return 1.0f;
    }
    int exp = static_cast<int>(floorf(log2f(max_abs))) - E2M1_EMAX;
    if ((max_abs / exp2f(static_cast<float>(exp))) > FP4_MAX_NORMAL) exp++;
    exp = MXFP4_CLAMP_E8M0_EXP(exp);
    *expb = static_cast<uint32_t>(exp + E8M0_EXP_BIAS);
    return exp2f(static_cast<float>(exp));
}

// ---------------------------------------------------------------------------
// Randomness and stochastic rounding
// ---------------------------------------------------------------------------

__host__ __device__ __forceinline__ uint32_t v4_hash(uint32_t x) {
    x ^= x >> 16; x *= 0x7feb352du;
    x ^= x >> 15; x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

// Word j (0..7) of a 32-element block whose first element has linear index
// 4*base. `base` is a multiple of 8, so (lo | j) enumerates the eight words.
struct V4Rng {
    uint32_t lo, key;
    __device__ __forceinline__ V4Rng(uint32_t key0, uint64_t lin) {
        const uint64_t base = lin >> 2;
        lo  = static_cast<uint32_t>(base);
        key = key0 ^ (static_cast<uint32_t>(base >> 32) * 0x9E3779B9u);
    }
    __device__ __forceinline__ uint32_t word(uint32_t j) const {
        uint32_t x = (lo | j) ^ key;
        x *= 0x7feb352du; x ^= x >> 15;
        x *= 0x846ca68bu; x ^= x >> 16;
        return x;
    }
};

// Exact software stochastic rounding of one scaled value y (|y| <= 6 unless
// the block is non-finite) to a 4-bit E2M1 code with sign. `rsh` carries the
// element's 8 random bits in bits 15..22.
__device__ __forceinline__ uint32_t v4_sr_nibble(float y, uint32_t rsh) {
    constexpr float D = 1.0f / 512.0f;              // centres the 8-bit U
    const float a = fminf(fabsf(y), FP4_MAX_NORMAL);
    // code(a) + D - 1; code(a) = min(2a, a + 2, a/2 + 4) spans [0, 7]
    const float c = fminf(fminf(fmaf(a, 2.0f, D - 1.0f), a + (1.0f + D)),
                          fmaf(a, 0.5f, 3.0f + D));
    const float f = __uint_as_float(0x3F800000u | (rsh & 0x007F8000u));  // 1 + b/256
    const float s = c + f;                           // code(a) + (b + 0.5)/256 in (0, 8)
    const uint32_t k = __float_as_uint(__fadd_rz(s, 8388608.0f)) & 7u;   // floor(s)
    return k | ((__float_as_uint(y) >> 28) & 8u);
}

// Four consecutive elements -> 16 bits: byte0 = (e0 << 4 | e1), byte1 = (e2 << 4 | e3).
template <int SR>
__device__ __forceinline__ uint32_t v4_sr4(float e0, float e1, float e2, float e3, uint32_t rb) {
    if constexpr (SR == SR_SW) {
        return (v4_sr_nibble(e0, rb << 15) << 4) | v4_sr_nibble(e1, rb << 7)
             | (v4_sr_nibble(e2, rb >> 1) << 12) | (v4_sr_nibble(e3, rb >> 9) << 8);
    } else {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL) || defined(__CUDA_ARCH_FEAT_SM103_ALL)
        uint16_t d;
        if constexpr (SR == SR_HW_MSB)
            asm("cvt.rs.satfinite.e2m1x4.f32 %0, {%1, %2, %3, %4}, %5;"
                : "=h"(d) : "f"(e2), "f"(e3), "f"(e0), "f"(e1), "r"(rb));
        else
            asm("cvt.rs.satfinite.e2m1x4.f32 %0, {%1, %2, %3, %4}, %5;"
                : "=h"(d) : "f"(e1), "f"(e0), "f"(e3), "f"(e2), "r"(rb));
        return d;
#else
        __trap();
        return 0;
#endif
    }
}

// 32 scaled f32 values -> 16 bytes. Words j cover elements 4j..4j+3.
template <int SR>
__device__ __forceinline__ void v4_sr32(const float* y, const V4Rng& rng, uint32_t* o) {
    #pragma unroll
    for (int q = 0; q < 4; q++) {
        const uint32_t h0 = v4_sr4<SR>(y[8 * q], y[8 * q + 1], y[8 * q + 2], y[8 * q + 3],
                                       rng.word(2 * q));
        const uint32_t h1 = v4_sr4<SR>(y[8 * q + 4], y[8 * q + 5], y[8 * q + 6], y[8 * q + 7],
                                       rng.word(2 * q + 1));
        o[q] = h0 | (h1 << 16);
    }
}

// Rare-block path: v3's arithmetic exactly (fmaxf absmax, legacy scale,
// fast-math division). Kept out of line so the hot path's registers do not pay
// for it. Arguments and results are passed BY VALUE: handing a local array to
// a non-inlined call by pointer would pin that array in local memory on the
// fast path too.
struct V4Block { float v[32]; };
struct V4Out   { uint4 o; uint32_t expb; };

template <bool STOCH, int SR>
__device__ __noinline__ V4Out v4_slow_block(V4Block b, uint32_t key, uint64_t lin) {
    float max_abs = 0.0f;
    for (int e = 0; e < 32; e++) max_abs = fmaxf(max_abs, fabsf(b.v[e]));
    V4Out r;
    const float scale = v4_legacy_scale(max_abs, &r.expb);
    float n[32];
    for (int e = 0; e < 32; e++) n[e] = b.v[e] / scale;
    uint32_t o[4];
    if constexpr (STOCH) {
        v4_sr32<SR>(n, V4Rng(key, lin), o);
    } else {
        for (int q = 0; q < 4; q++) o[q] = v4_cvt8_f32(n + 8 * q);
    }
    r.o = make_uint4(o[0], o[1], o[2], o[3]);
    return r;
}

// 32 f32 values (already GELU'd or plain) -> 16 bytes + E8M0 byte.
template <bool STOCH, int SR>
__device__ __forceinline__ V4Out v4_quant32_f32(const float (&v)[32], uint32_t key, uint64_t lin) {
    float m = 0.0f;
    #pragma unroll
    for (int e = 0; e < 32; e++) m = fmaxf(m, fabsf(v[e]));
    const V4Scale s = v4_scale(__float_as_uint(m));
    if (!s.fast) {
        V4Block b;
        #pragma unroll
        for (int e = 0; e < 32; e++) b.v[e] = v[e];
        return v4_slow_block<STOCH, SR>(b, key, lin);
    }
    const float inv = __uint_as_float(s.inv);
    float n[32];
    #pragma unroll
    for (int e = 0; e < 32; e++) n[e] = v[e] * inv;
    uint32_t o[4];
    if constexpr (STOCH) {
        v4_sr32<SR>(n, V4Rng(key, lin), o);
    } else {
        #pragma unroll
        for (int q = 0; q < 4; q++) o[q] = v4_cvt8_f32(n + 8 * q);
    }
    V4Out r;
    r.o = make_uint4(o[0], o[1], o[2], o[3]);
    r.expb = s.expb;
    return r;
}

// Absmax of 16 BF16x2 words -> f32 bits of the absmax of each half.
template <int NW>
__device__ __forceinline__ uint32_t v4_absmax_words(const uint32_t* x) {
    uint32_t m[NW / 2];
    #pragma unroll
    for (int k = 0; k < NW / 2; k++) m[k] = v4_absmax2(x[2 * k], x[2 * k + 1]);
    #pragma unroll
    for (int s = NW / 4; s >= 1; s >>= 1) {
        #pragma unroll
        for (int k = 0; k < s; k++) m[k] = v4_absmax2(m[k], m[k + s]);
    }
    return m[0] & 0x7FFF7FFFu;
}

// GELU (tanh form) and its derivative: verbatim copies of v3's gelu_exact /
// gelu_bwd. The forward must stay byte-identical to v3, and the backward
// must be the derivative of the same variant.
__device__ __forceinline__ float v4_gelu(float x) {
    const float y = 0.7978845608028654f * fmaf(0.044715f, x * x * x, x);
    const float t = 1.0f - 2.0f / (__expf(2.0f * y) + 1.0f);
    return 0.5f * x * (1.0f + t);
}

__device__ __forceinline__ float v4_gelu_bwd(float g, float x) {
    constexpr float C = 0.7978845608028654f;
    const float x2 = x * x;
    const float u  = C * fmaf(0.044715f, x2 * x, x);
    const float t  = 1.0f - 2.0f / (__expf(2.0f * u) + 1.0f);
    const float du = C * fmaf(3.0f * 0.044715f, x2, 1.0f);
    return g * fmaf(0.5f * x * (1.0f - t * t), du, 0.5f * (1.0f + t));
}

// Default evaluation of the tanh-form GELU with the hardware tanh.approx.f32:
// ~5 FP ops + 1 MUFU instead of ~11 + 2 (EX2, RCP). tanh.approx has ~2^-11
// relative error, ~5e-4 in the GELU value: below BF16's 2^-8 resolution and
// far below FP4's quantization noise, but not byte-identical to v3
// (MXFP4_GELU=exact is). The backward is the same derivative with the same
// approximate tanh.
__device__ __forceinline__ float v4_tanh_approx(float x) {
    float y;
    asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float v4_gelu_fast(float x) {
    constexpr float C = 0.7978845608028654f, A = 0.044715f;
    const float h = 0.5f * x;
    return fmaf(h, v4_tanh_approx(x * fmaf(C * A, x * x, C)), h);
}

__device__ __forceinline__ float v4_gelu_bwd_fast(float g, float x) {
    constexpr float C = 0.7978845608028654f, A = 0.044715f;
    const float x2 = x * x;
    const float t  = v4_tanh_approx(x * fmaf(C * A, x2, C));
    const float du = fmaf(3.0f * C * A, x2, C);
    return g * fmaf(0.5f * x * fmaf(-t, t, 1.0f), du, fmaf(0.5f, t, 0.5f));
}

// Stream keys for outputs A and B from a Philox state (seed, offset).
__device__ __forceinline__ void v4_keys(at::PhiloxCudaState st, uint32_t& kA, uint32_t& kB) {
    const auto so = at::cuda::philox::unpack(st);
    const uint64_t seed = std::get<0>(so), off = std::get<1>(so);
    const uint32_t s_lo = static_cast<uint32_t>(seed), s_hi = static_cast<uint32_t>(seed >> 32);
    const uint32_t o = v4_hash(static_cast<uint32_t>(off) ^ v4_hash(static_cast<uint32_t>(off >> 32) ^ 0x2545F491u));
    kA = v4_hash(v4_hash(s_lo ^ 0xA511E9B3u) ^ s_hi ^ o);
    kB = v4_hash(v4_hash(s_lo ^ 0x63D83595u) ^ s_hi ^ o ^ 0x9E3779B9u);
}

// ---------------------------------------------------------------------------
// Plain kernel: 128x128 BF16 tile, 256 threads.
//
// Phase A: 512 row blocks (128 rows x 4), two per thread. In a warp, lanes
//   0-7 take rows r..r+7 of block 0, lanes 8-15 the same rows of block 1, and
//   so on. Each 8-lane shared-memory phase covers eight rows (conflict-free),
//   and each row's 64 output bytes are written by one instruction.
// Phase B: 256 tasks of (column pair, 32-row group), one per thread. A lane
//   reads one BF16x2 word per row, so it holds two columns at once.
//   Lanes = 16 pairs x 2 row groups: conflict-free reads, and each column's
//   32 output bytes form a full sector.
// ---------------------------------------------------------------------------
template <bool SA, bool SB, int SR>
__global__ __launch_bounds__(V4_THREADS, 3) void qdual_v4_bf16(
    const __nv_bfloat16* __restrict__ in,
    uint8_t* __restrict__ outA, uint8_t* __restrict__ scA,
    uint8_t* __restrict__ outB, uint8_t* __restrict__ scB,
    int M, int N, int ncbA, int ncbB, at::PhiloxCudaState rng
) {
    __shared__ __align__(128) uint8_t tile[128 * 256];
    __shared__ __align__(16) uint8_t sclA[512];
    __shared__ __align__(16) uint8_t sclB[512];

    const int t = threadIdx.x, lane = t & 31, w = t >> 5;
    const int row0 = blockIdx.x * 128, col0 = blockIdx.y * 128;
    uint32_t keyA = 0, keyB = 0;
    if constexpr (SA || SB) v4_keys(rng, keyA, keyB);

    v4_stage_bf16<128>(tile, in, row0, col0, N, t);
    v4_cp_async_wait_all();
    __syncthreads();

    // ====== Phase A: row blocks ======
    #pragma unroll 1
    for (int i = 0; i < 2; i++) {
        const int rr = 8 * (w + 8 * i) + (lane & 7), b = lane >> 3;
        uint32_t x[16];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            const uint4 q = *reinterpret_cast<const uint4*>(
                tile + rr * 256 + (((4 * b + j) ^ v4_swz(rr)) << 4));
            x[4 * j] = q.x; x[4 * j + 1] = q.y; x[4 * j + 2] = q.z; x[4 * j + 3] = q.w;
        }
        const uint32_t m = v4_absmax_words<16>(x);
        const uint32_t am = max(m & 0xFFFFu, m >> 16);
        const V4Scale s = v4_scale(am << 16);
        const uint64_t lin = (uint64_t)(row0 + rr) * N + col0 + 32 * b;
        uint32_t o[4];
        uint32_t expb = s.expb;
        if (s.fast) {
            const uint32_t ib = s.inv >> 16, inv2 = ib | (ib << 16);
            #pragma unroll
            for (int k = 0; k < 16; k++) x[k] = v4_mul2(x[k], inv2);
            if constexpr (SA) {
                float y[32];
                #pragma unroll
                for (int k = 0; k < 16; k++) { y[2 * k] = v4_lo(x[k]); y[2 * k + 1] = v4_hi(x[k]); }
                v4_sr32<SR>(y, V4Rng(keyA, lin), o);
            } else {
                #pragma unroll
                for (int q = 0; q < 4; q++)
                    o[q] = v4_swap_nibbles(v4_cvt8_bf16(x[4 * q], x[4 * q + 1], x[4 * q + 2], x[4 * q + 3]));
            }
        } else {
            V4Block blk;
            #pragma unroll
            for (int k = 0; k < 16; k++) { blk.v[2 * k] = v4_lo(x[k]); blk.v[2 * k + 1] = v4_hi(x[k]); }
            const V4Out r = v4_slow_block<SA, SR>(blk, keyA, lin);
            o[0] = r.o.x; o[1] = r.o.y; o[2] = r.o.z; o[3] = r.o.w;
            expb = r.expb;
        }
        *reinterpret_cast<uint4*>(outA + (size_t)(row0 + rr) * (N >> 1) + ((col0 + 32 * b) >> 1))
            = make_uint4(o[0], o[1], o[2], o[3]);
        sclA[(rr & 31) * 16 + (rr >> 5) * 4 + b] = static_cast<uint8_t>(expb);
    }

    // ====== Phase B: column blocks, two columns per lane ======
    {
        const int p = 16 * (w & 3) + (lane & 15);
        const int g = 2 * (w >> 2) + (lane >> 4);
        uint32_t u[32];
        #pragma unroll
        for (int i = 0; i < 32; i++) {
            const int row = 32 * g + i;
            u[i] = *reinterpret_cast<const uint32_t*>(
                tile + row * 256 + (((p >> 2) ^ v4_swz(row)) << 4) + ((p & 3) << 2));
        }
        const uint32_t m = v4_absmax_words<32>(u);
        const V4Scale s0 = v4_scale((m & 0xFFFFu) << 16);
        const V4Scale s1 = v4_scale(m & 0xFFFF0000u);
        const int c0 = col0 + 2 * p;
        const uint64_t lin0 = (uint64_t)c0 * M + row0 + 32 * g;
        const uint64_t lin1 = lin0 + (uint64_t)M;
        uint32_t o0[4], o1[4];
        uint32_t e0 = s0.expb, e1 = s1.expb;
        if (s0.fast && s1.fast) {
            const uint32_t inv2 = (s0.inv >> 16) | (s1.inv & 0xFFFF0000u);
            #pragma unroll
            for (int i = 0; i < 32; i++) u[i] = v4_mul2(u[i], inv2);
            if constexpr (SB) {
                float y[32];
                #pragma unroll
                for (int i = 0; i < 32; i++) y[i] = v4_lo(u[i]);
                v4_sr32<SR>(y, V4Rng(keyB, lin0), o0);
                #pragma unroll
                for (int i = 0; i < 32; i++) y[i] = v4_hi(u[i]);
                v4_sr32<SR>(y, V4Rng(keyB, lin1), o1);
            } else {
                // Pair rows (2k, 2k+1) of one column into a word whose LOW half
                // is the odd row, so the even row lands in the high nibble.
                #pragma unroll
                for (int q = 0; q < 4; q++) {
                    uint32_t a[4], c[4];
                    #pragma unroll
                    for (int k = 0; k < 4; k++) {
                        a[k] = __byte_perm(u[8 * q + 2 * k], u[8 * q + 2 * k + 1], 0x1054);
                        c[k] = __byte_perm(u[8 * q + 2 * k], u[8 * q + 2 * k + 1], 0x3276);
                    }
                    o0[q] = v4_cvt8_bf16(a[0], a[1], a[2], a[3]);
                    o1[q] = v4_cvt8_bf16(c[0], c[1], c[2], c[3]);
                }
            }
        } else {
            V4Block blk;
            #pragma unroll
            for (int i = 0; i < 32; i++) blk.v[i] = v4_lo(u[i]);
            const V4Out r0 = v4_slow_block<SB, SR>(blk, keyB, lin0);
            #pragma unroll
            for (int i = 0; i < 32; i++) blk.v[i] = v4_hi(u[i]);
            const V4Out r1 = v4_slow_block<SB, SR>(blk, keyB, lin1);
            o0[0] = r0.o.x; o0[1] = r0.o.y; o0[2] = r0.o.z; o0[3] = r0.o.w;
            o1[0] = r1.o.x; o1[1] = r1.o.y; o1[2] = r1.o.z; o1[3] = r1.o.w;
            e0 = r0.expb; e1 = r1.expb;
        }
        const size_t ob = (size_t)c0 * (M >> 1) + ((row0 + 32 * g) >> 1);
        *reinterpret_cast<uint4*>(outB + ob) = make_uint4(o0[0], o0[1], o0[2], o0[3]);
        *reinterpret_cast<uint4*>(outB + ob + (M >> 1)) = make_uint4(o1[0], o1[1], o1[2], o1[3]);
        const int cc = 2 * p;
        sclB[(cc & 31) * 16 + (cc >> 5) * 4 + g] = static_cast<uint8_t>(e0);
        sclB[((cc + 1) & 31) * 16 + ((cc + 1) >> 5) * 4 + g] = static_cast<uint8_t>(e1);
    }

    __syncthreads();
    if (t < 32) {
        *reinterpret_cast<uint4*>(scA + ((size_t)(row0 >> 7) * ncbA + (col0 >> 7)) * 512 + t * 16)
            = *reinterpret_cast<const uint4*>(sclA + t * 16);
    } else if (t < 64) {
        *reinterpret_cast<uint4*>(scB + ((size_t)(col0 >> 7) * ncbB + (row0 >> 7)) * 512 + (t - 32) * 16)
            = *reinterpret_cast<const uint4*>(sclB + (t - 32) * 16);
    }
}

// ---------------------------------------------------------------------------
// Fused-activation kernel: 64x128 tile, 256 threads, values in f32.
//
// MODE 1: GELU forward on the input. MODE 2: GELU backward, with the input
// being the incoming gradient and pre_act the pre-activation. MODE 3 / 4: the
// same with the opt-in tanh.approx evaluation. The element-wise
// function runs once per element in Phase A. Its f32 results replace the BF16
// staging in shared memory for Phase B, which reads one column per lane
// (16 columns x 2 row groups per warp).
// ---------------------------------------------------------------------------
template <int MODE, bool SA, bool SB, int SR>
__global__ __launch_bounds__(V4_THREADS, 3) void qdual_v4_act(
    const __nv_bfloat16* __restrict__ in, const __nv_bfloat16* __restrict__ pre,
    uint8_t* __restrict__ outA, uint8_t* __restrict__ scA,
    uint8_t* __restrict__ outB, uint8_t* __restrict__ scB,
    int M, int N, int ncbA, int ncbB, at::PhiloxCudaState rng
) {
    __shared__ __align__(128) uint8_t tile[64 * 512];   // BF16 staging, then f32
    __shared__ __align__(16) uint8_t sclA[256];
    __shared__ __align__(16) uint8_t sclB[256];

    const int t = threadIdx.x, lane = t & 31, w = t >> 5;
    const int row0 = blockIdx.x * 64, col0 = blockIdx.y * 128;
    uint32_t keyA = 0, keyB = 0;
    if constexpr (SA || SB) v4_keys(rng, keyA, keyB);

    constexpr bool BWD = (MODE == 2 || MODE == 4);
    v4_stage_bf16<64>(tile, in, row0, col0, N, t);
    if constexpr (BWD) v4_stage_bf16<64>(tile + 64 * 256, pre, row0, col0, N, t);
    v4_cp_async_wait_all();
    __syncthreads();

    // ====== Phase A ======
    const int rr = 8 * w + (lane & 7), b = lane >> 3;
    float v[32];
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        const int off = rr * 256 + (((4 * b + j) ^ v4_swz(rr)) << 4);
        const uint4 q = *reinterpret_cast<const uint4*>(tile + off);
        const uint32_t xw[4] = {q.x, q.y, q.z, q.w};
        if constexpr (!BWD) {
            #pragma unroll
            for (int k = 0; k < 4; k++) {
                if constexpr (MODE == 1) {
                    v[8 * j + 2 * k]     = v4_gelu(v4_lo(xw[k]));
                    v[8 * j + 2 * k + 1] = v4_gelu(v4_hi(xw[k]));
                } else {
                    v[8 * j + 2 * k]     = v4_gelu_fast(v4_lo(xw[k]));
                    v[8 * j + 2 * k + 1] = v4_gelu_fast(v4_hi(xw[k]));
                }
            }
        } else {
            const uint4 pq = *reinterpret_cast<const uint4*>(tile + 64 * 256 + off);
            const uint32_t pw[4] = {pq.x, pq.y, pq.z, pq.w};
            #pragma unroll
            for (int k = 0; k < 4; k++) {
                if constexpr (MODE == 2) {
                    v[8 * j + 2 * k]     = v4_gelu_bwd(v4_lo(xw[k]), v4_lo(pw[k]));
                    v[8 * j + 2 * k + 1] = v4_gelu_bwd(v4_hi(xw[k]), v4_hi(pw[k]));
                } else {
                    v[8 * j + 2 * k]     = v4_gelu_bwd_fast(v4_lo(xw[k]), v4_lo(pw[k]));
                    v[8 * j + 2 * k + 1] = v4_gelu_bwd_fast(v4_hi(xw[k]), v4_hi(pw[k]));
                }
            }
        }
    }
    {
        const uint64_t lin = (uint64_t)(row0 + rr) * N + col0 + 32 * b;
        const V4Out r = v4_quant32_f32<SA, SR>(v, keyA, lin);
        *reinterpret_cast<uint4*>(outA + (size_t)(row0 + rr) * (N >> 1) + ((col0 + 32 * b) >> 1)) = r.o;
        sclA[(rr & 31) * 8 + (rr >> 5) * 4 + b] = static_cast<uint8_t>(r.expb);
    }

    __syncthreads();   // every lane has finished reading the BF16 staging
    #pragma unroll
    for (int j = 0; j < 8; j++) {
        *reinterpret_cast<float4*>(tile + rr * 512 + (((8 * b + j) ^ v4_swz(rr)) << 4))
            = make_float4(v[4 * j], v[4 * j + 1], v[4 * j + 2], v[4 * j + 3]);
    }
    __syncthreads();

    // ====== Phase B: one column per lane ======
    {
        const int c = 16 * w + (lane & 15), g = lane >> 4;
        float y[32];
        #pragma unroll
        for (int i = 0; i < 32; i++) {
            const int row = 32 * g + i;
            y[i] = *reinterpret_cast<const float*>(
                tile + row * 512 + (((c >> 2) ^ v4_swz(row)) << 4) + ((c & 3) << 2));
        }
        const uint64_t lin = (uint64_t)(col0 + c) * M + row0 + 32 * g;
        const V4Out r = v4_quant32_f32<SB, SR>(y, keyB, lin);
        *reinterpret_cast<uint4*>(outB + (size_t)(col0 + c) * (M >> 1) + ((row0 + 32 * g) >> 1)) = r.o;
        sclB[c * 2 + g] = static_cast<uint8_t>(r.expb);
    }

    __syncthreads();
    // A 64-row tile owns half of each 512-byte swizzle block. hb = (row0 % 128)
    // / 32 is 0 or 2. For output A it selects the row quarter (byte offset
    // 4*hb, so an 8-byte run per row % 32); for output B, whose scale columns
    // run along M, it selects the scale column (2-byte runs).
    const int hb = (row0 & 127) >> 5;
    if (t < 32) {
        *reinterpret_cast<uint2*>(scA + ((size_t)(row0 >> 7) * ncbA + (col0 >> 7)) * 512 + t * 16 + 4 * hb)
            = *reinterpret_cast<const uint2*>(sclA + t * 8);
    } else if (t < 160) {
        const int cc = t - 32;
        *reinterpret_cast<uint16_t*>(scB + ((size_t)(col0 >> 7) * ncbB + (row0 >> 7)) * 512
                                     + (cc & 31) * 16 + (cc >> 5) * 4 + hb)
            = *reinterpret_cast<const uint16_t*>(sclB + cc * 2);
    }
}

// ---------------------------------------------------------------------------
// Fused-activation kernel with BF16 restaging: 128x128 tile, 256 threads.
//
// qdual_v4_act keeps the activation's f32 results in shared memory, so its
// tile is 64x128 (half the rows per launch) and its Phase B reads one f32 per
// element: ~28 (GELU) / ~40 (GELU backward) instructions per element, against
// ~10-15 for the plain kernel. B200 puts the fused kernels at 1.2-1.75
// ms per 1e9 elements where the plain ones run at 0.75-0.9.
//
// Here the activation is evaluated with the same f32 functions, and each
// result is rounded to BF16 and written back over its own input in the
// staged tile. From there on this IS the plain kernel: packed BF16x2 absmax,
// scaling and conversion in both phases, 128x128 tiles, whole 512-byte scale
// blocks. Phase A already owns every element exactly once (512 row blocks,
// two per thread), so the write-back needs no extra pass; one barrier makes
// it visible to Phase B.
//
// Result = plain quantization of BF16(f(x)): what an explicit activation
// followed by a quantize computes, where qdual_v4_act quantizes the f32 value
// directly. The two differ on the elements whose BF16 rounding crosses an FP4
// boundary (a fraction of a percent), by one code.
//
// MODE 1/3: GELU forward (exact / tanh.approx). MODE 2/4: GELU backward, `in`
// the incoming gradient and `pre` the pre-activation.
// ---------------------------------------------------------------------------
__device__ __forceinline__ uint32_t v4_pack_bf16(float lo, float hi) {
    const __nv_bfloat162 p = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&p);
}

template <int MODE, bool SA, bool SB, int SR>
__global__ __launch_bounds__(V4_THREADS, 3) void qdual_v4_actb(
    const __nv_bfloat16* __restrict__ in, const __nv_bfloat16* __restrict__ pre,
    uint8_t* __restrict__ outA, uint8_t* __restrict__ scA,
    uint8_t* __restrict__ outB, uint8_t* __restrict__ scB,
    int M, int N, int ncbA, int ncbB, at::PhiloxCudaState rng
) {
    constexpr bool BWD = (MODE == 2 || MODE == 4);
    __shared__ __align__(128) uint8_t tile[128 * 256];
    __shared__ __align__(128) uint8_t ptile[BWD ? 128 * 256 : 16];
    __shared__ __align__(16) uint8_t sclA[512];
    __shared__ __align__(16) uint8_t sclB[512];

    const int t = threadIdx.x, lane = t & 31, w = t >> 5;
    const int row0 = blockIdx.x * 128, col0 = blockIdx.y * 128;
    uint32_t keyA = 0, keyB = 0;
    if constexpr (SA || SB) v4_keys(rng, keyA, keyB);

    v4_stage_bf16<128>(tile, in, row0, col0, N, t);
    if constexpr (BWD) v4_stage_bf16<128>(ptile, pre, row0, col0, N, t);
    v4_cp_async_wait_all();
    __syncthreads();

    // ====== Phase A: activation, write-back, then the plain row blocks ======
    #pragma unroll 1
    for (int i = 0; i < 2; i++) {
        const int rr = 8 * (w + 8 * i) + (lane & 7), b = lane >> 3;
        uint32_t x[16];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            const int off = rr * 256 + (((4 * b + j) ^ v4_swz(rr)) << 4);
            const uint4 q = *reinterpret_cast<const uint4*>(tile + off);
            const uint32_t xw[4] = {q.x, q.y, q.z, q.w};
            uint32_t yw[4];
            if constexpr (!BWD) {
                #pragma unroll
                for (int k = 0; k < 4; k++) {
                    if constexpr (MODE == 1)
                        yw[k] = v4_pack_bf16(v4_gelu(v4_lo(xw[k])), v4_gelu(v4_hi(xw[k])));
                    else
                        yw[k] = v4_pack_bf16(v4_gelu_fast(v4_lo(xw[k])), v4_gelu_fast(v4_hi(xw[k])));
                }
            } else {
                const uint4 pq = *reinterpret_cast<const uint4*>(ptile + off);
                const uint32_t pw[4] = {pq.x, pq.y, pq.z, pq.w};
                #pragma unroll
                for (int k = 0; k < 4; k++) {
                    if constexpr (MODE == 2)
                        yw[k] = v4_pack_bf16(v4_gelu_bwd(v4_lo(xw[k]), v4_lo(pw[k])),
                                             v4_gelu_bwd(v4_hi(xw[k]), v4_hi(pw[k])));
                    else
                        yw[k] = v4_pack_bf16(v4_gelu_bwd_fast(v4_lo(xw[k]), v4_lo(pw[k])),
                                             v4_gelu_bwd_fast(v4_hi(xw[k]), v4_hi(pw[k])));
                }
            }
            *reinterpret_cast<uint4*>(tile + off) = make_uint4(yw[0], yw[1], yw[2], yw[3]);
            x[4 * j] = yw[0]; x[4 * j + 1] = yw[1]; x[4 * j + 2] = yw[2]; x[4 * j + 3] = yw[3];
        }
        const uint32_t m = v4_absmax_words<16>(x);
        const uint32_t am = max(m & 0xFFFFu, m >> 16);
        const V4Scale s = v4_scale(am << 16);
        const uint64_t lin = (uint64_t)(row0 + rr) * N + col0 + 32 * b;
        uint32_t o[4];
        uint32_t expb = s.expb;
        if (s.fast) {
            const uint32_t ib = s.inv >> 16, inv2 = ib | (ib << 16);
            #pragma unroll
            for (int k = 0; k < 16; k++) x[k] = v4_mul2(x[k], inv2);
            if constexpr (SA) {
                float y[32];
                #pragma unroll
                for (int k = 0; k < 16; k++) { y[2 * k] = v4_lo(x[k]); y[2 * k + 1] = v4_hi(x[k]); }
                v4_sr32<SR>(y, V4Rng(keyA, lin), o);
            } else {
                #pragma unroll
                for (int q = 0; q < 4; q++)
                    o[q] = v4_swap_nibbles(v4_cvt8_bf16(x[4 * q], x[4 * q + 1], x[4 * q + 2], x[4 * q + 3]));
            }
        } else {
            V4Block blk;
            #pragma unroll
            for (int k = 0; k < 16; k++) { blk.v[2 * k] = v4_lo(x[k]); blk.v[2 * k + 1] = v4_hi(x[k]); }
            const V4Out r = v4_slow_block<SA, SR>(blk, keyA, lin);
            o[0] = r.o.x; o[1] = r.o.y; o[2] = r.o.z; o[3] = r.o.w;
            expb = r.expb;
        }
        *reinterpret_cast<uint4*>(outA + (size_t)(row0 + rr) * (N >> 1) + ((col0 + 32 * b) >> 1))
            = make_uint4(o[0], o[1], o[2], o[3]);
        sclA[(rr & 31) * 16 + (rr >> 5) * 4 + b] = static_cast<uint8_t>(expb);
    }

    __syncthreads();   // the whole tile now holds BF16(f(x))

    // ====== Phase B: the plain kernel's column blocks, two columns per lane ======
    {
        const int p = 16 * (w & 3) + (lane & 15);
        const int g = 2 * (w >> 2) + (lane >> 4);
        uint32_t u[32];
        #pragma unroll
        for (int i = 0; i < 32; i++) {
            const int row = 32 * g + i;
            u[i] = *reinterpret_cast<const uint32_t*>(
                tile + row * 256 + (((p >> 2) ^ v4_swz(row)) << 4) + ((p & 3) << 2));
        }
        const uint32_t m = v4_absmax_words<32>(u);
        const V4Scale s0 = v4_scale((m & 0xFFFFu) << 16);
        const V4Scale s1 = v4_scale(m & 0xFFFF0000u);
        const int c0 = col0 + 2 * p;
        const uint64_t lin0 = (uint64_t)c0 * M + row0 + 32 * g;
        const uint64_t lin1 = lin0 + (uint64_t)M;
        uint32_t o0[4], o1[4];
        uint32_t e0 = s0.expb, e1 = s1.expb;
        if (s0.fast && s1.fast) {
            const uint32_t inv2 = (s0.inv >> 16) | (s1.inv & 0xFFFF0000u);
            #pragma unroll
            for (int i = 0; i < 32; i++) u[i] = v4_mul2(u[i], inv2);
            if constexpr (SB) {
                float y[32];
                #pragma unroll
                for (int i = 0; i < 32; i++) y[i] = v4_lo(u[i]);
                v4_sr32<SR>(y, V4Rng(keyB, lin0), o0);
                #pragma unroll
                for (int i = 0; i < 32; i++) y[i] = v4_hi(u[i]);
                v4_sr32<SR>(y, V4Rng(keyB, lin1), o1);
            } else {
                #pragma unroll
                for (int q = 0; q < 4; q++) {
                    uint32_t a[4], c[4];
                    #pragma unroll
                    for (int k = 0; k < 4; k++) {
                        a[k] = __byte_perm(u[8 * q + 2 * k], u[8 * q + 2 * k + 1], 0x1054);
                        c[k] = __byte_perm(u[8 * q + 2 * k], u[8 * q + 2 * k + 1], 0x3276);
                    }
                    o0[q] = v4_cvt8_bf16(a[0], a[1], a[2], a[3]);
                    o1[q] = v4_cvt8_bf16(c[0], c[1], c[2], c[3]);
                }
            }
        } else {
            V4Block blk;
            #pragma unroll
            for (int i = 0; i < 32; i++) blk.v[i] = v4_lo(u[i]);
            const V4Out r0 = v4_slow_block<SB, SR>(blk, keyB, lin0);
            #pragma unroll
            for (int i = 0; i < 32; i++) blk.v[i] = v4_hi(u[i]);
            const V4Out r1 = v4_slow_block<SB, SR>(blk, keyB, lin1);
            o0[0] = r0.o.x; o0[1] = r0.o.y; o0[2] = r0.o.z; o0[3] = r0.o.w;
            o1[0] = r1.o.x; o1[1] = r1.o.y; o1[2] = r1.o.z; o1[3] = r1.o.w;
            e0 = r0.expb; e1 = r1.expb;
        }
        const size_t ob = (size_t)c0 * (M >> 1) + ((row0 + 32 * g) >> 1);
        *reinterpret_cast<uint4*>(outB + ob) = make_uint4(o0[0], o0[1], o0[2], o0[3]);
        *reinterpret_cast<uint4*>(outB + ob + (M >> 1)) = make_uint4(o1[0], o1[1], o1[2], o1[3]);
        const int cc = 2 * p;
        sclB[(cc & 31) * 16 + (cc >> 5) * 4 + g] = static_cast<uint8_t>(e0);
        sclB[((cc + 1) & 31) * 16 + ((cc + 1) >> 5) * 4 + g] = static_cast<uint8_t>(e1);
    }

    __syncthreads();
    if (t < 32) {
        *reinterpret_cast<uint4*>(scA + ((size_t)(row0 >> 7) * ncbA + (col0 >> 7)) * 512 + t * 16)
            = *reinterpret_cast<const uint4*>(sclA + t * 16);
    } else if (t < 64) {
        *reinterpret_cast<uint4*>(scB + ((size_t)(col0 >> 7) * ncbB + (row0 >> 7)) * 512 + (t - 32) * 16)
            = *reinterpret_cast<const uint4*>(sclB + (t - 32) * 16);
    }
}

// BF16(f(x)) alone: the tensor qdual_v4_actb quantizes, for tests.
template <int MODE>
__global__ void v4_act_reference(const __nv_bfloat16* __restrict__ in,
                                 const __nv_bfloat16* __restrict__ pre,
                                 __nv_bfloat16* __restrict__ out, long long n) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float x = __bfloat162float(in[i]);
    float y;
    if constexpr (MODE == 1) y = v4_gelu(x);
    else if constexpr (MODE == 3) y = v4_gelu_fast(x);
    else if constexpr (MODE == 2) y = v4_gelu_bwd(x, __bfloat162float(pre[i]));
    else y = v4_gelu_bwd_fast(x, __bfloat162float(pre[i]));
    out[i] = __float2bfloat16_rn(y);
}

#if defined(MXFP4_SM_ARCH) && (MXFP4_SM_ARCH == 1000 || MXFP4_SM_ARCH == 1030)
// Determines where cvt.rs puts its first operand. Exact inputs round the same
// for every rbits, so the result must be one of two fixed patterns.
__global__ void v4_sr_calibrate(uint32_t* out) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL) || defined(__CUDA_ARCH_FEAT_SM103_ALL)
    uint16_t d0, d1;
    asm volatile("cvt.rs.satfinite.e2m1x4.f32 %0, {%1, %2, %3, %4}, %5;"
                 : "=h"(d0) : "f"(1.0f), "f"(2.0f), "f"(3.0f), "f"(4.0f), "r"(0u));
    asm volatile("cvt.rs.satfinite.e2m1x4.f32 %0, {%1, %2, %3, %4}, %5;"
                 : "=h"(d1) : "f"(1.0f), "f"(2.0f), "f"(3.0f), "f"(4.0f), "r"(0xFFFFFFFFu));
    out[0] = (uint32_t)d0 | ((uint32_t)d1 << 16);
#else
    out[0] = 0xFFFFFFFFu;
#endif
}
#endif

// ---------------------------------------------------------------------------
// Host-side selection
// ---------------------------------------------------------------------------

int g_kernel_override = 0;   // 0 = env default, 3, 4
int g_sr_override     = -1;  // -1 = env default, else SR_SW / SR_HW_*

// v4 is the default since the same-instance B200 validation
// (LLM_Project/benchmarks/20260924_v4_quantizer.md): byte-identical nearest
// output, hardware-SR unbiasedness tests passing, -12% FP4 step time by
// itself. MXFP4_DUAL_KERNEL=v3 restores v3.
int env_kernel_default() {
    static const int v = [] {
        const char* e = std::getenv("MXFP4_DUAL_KERNEL");
        if (!e || !*e || std::string(e) == "v4") return 4;
        if (std::string(e) == "v3") return 3;
        throw std::runtime_error("MXFP4_DUAL_KERNEL must be 'v3' or 'v4'");
    }();
    return v;
}

int hw_sr_mode() {
#if defined(MXFP4_SM_ARCH) && (MXFP4_SM_ARCH == 1000 || MXFP4_SM_ARCH == 1030)
    static const int mode = [] {
        uint32_t* d = nullptr;
        uint32_t h = 0;
        if (cudaMalloc(&d, sizeof(uint32_t)) != cudaSuccess) return SR_SW;
        v4_sr_calibrate<<<1, 1>>>(d);
        const bool ok = cudaMemcpy(&h, d, sizeof(h), cudaMemcpyDeviceToHost) == cudaSuccess;
        cudaFree(d);
        if (ok && h == 0x24562456u) return SR_HW_MSB;
        if (ok && h == 0x65426542u) return SR_HW_LSB;
        std::fprintf(stderr, "[mxfp4] cvt.rs calibration returned 0x%08x; "
                             "using software stochastic rounding\n", h);
        return SR_SW;
    }();
    return mode;
#else
    return SR_SW;
#endif
}

int env_sr_default() {
    static const int v = [] {
        const char* e = std::getenv("MXFP4_SR_IMPL");
        const std::string s = e ? e : "";
        if (s.empty() || s == "auto") return hw_sr_mode();
        if (s == "sw") return SR_SW;
        if (s == "hw") {
            const int m = hw_sr_mode();
            if (m == SR_SW) throw std::runtime_error("MXFP4_SR_IMPL=hw but cvt.rs is unavailable");
            return m;
        }
        throw std::runtime_error("MXFP4_SR_IMPL must be 'auto', 'hw' or 'sw'");
    }();
    return v;
}

int g_gelu_override = -1;   // -1 = MXFP4_GELU default, 0 exact, 1 fast

// Fast (tanh.approx) is the default: on B200 it cuts the fused-GELU kernels
// 17% (0.082 -> 0.068 / 0.111 -> 0.093 ms at 8192x8192). The 10k-step 114M
// C4 check measured +0.1012 nats vs +0.1118 exact, against BF16 (within
// noise). MXFP4_GELU=exact restores v3-identical values.
bool gelu_fast() {
    static const bool env = [] {
        const char* e = std::getenv("MXFP4_GELU");
        if (!e || !*e || std::string(e) == "fast") return true;
        if (std::string(e) == "exact") return false;
        throw std::runtime_error("MXFP4_GELU must be 'exact' or 'fast'");
    }();
    return g_gelu_override >= 0 ? g_gelu_override == 1 : env;
}

int g_stage_override = -1;   // -1 = MXFP4_GELU_STAGE default, 0 f32, 1 bf16

// Staging of the fused-GELU kernels. "f32" (default) is qdual_v4_act; "bf16"
// is qdual_v4_actb, which quantizes BF16(f(x)) with the plain kernel's
// packed phases. bf16 needs whole 128x128 tiles; other shapes use f32.
bool gelu_stage_bf16() {
    static const bool env = [] {
        const char* e = std::getenv("MXFP4_GELU_STAGE");
        if (!e || !*e || std::string(e) == "f32") return false;
        if (std::string(e) == "bf16") return true;
        throw std::runtime_error("MXFP4_GELU_STAGE must be 'f32' or 'bf16'");
    }();
    return g_stage_override >= 0 ? g_stage_override == 1 : env;
}

template <int SR, bool SA, bool SB>
void launch_v4(int mode, const void* input, const void* pre_act, void* oA, void* sA,
               void* oB, void* sB, int M, int N, int ncbA, int ncbB,
               const at::PhiloxCudaState& rng, cudaStream_t stream) {
    auto* in  = reinterpret_cast<const __nv_bfloat16*>(input);
    auto* pre = reinterpret_cast<const __nv_bfloat16*>(pre_act);
    auto* a = reinterpret_cast<uint8_t*>(oA);
    auto* as = reinterpret_cast<uint8_t*>(sA);
    auto* b = reinterpret_cast<uint8_t*>(oB);
    auto* bs = reinterpret_cast<uint8_t*>(sB);
    if (mode == 0) {
        qdual_v4_bf16<SA, SB, SR><<<dim3(M / 128, N / 128), V4_THREADS, 0, stream>>>(
            in, a, as, b, bs, M, N, ncbA, ncbB, rng);
    } else if (gelu_stage_bf16() && M % 128 == 0) {
        const dim3 grid(M / 128, N / 128);
        if (mode == 1 && gelu_fast())
            qdual_v4_actb<3, SA, SB, SR><<<grid, V4_THREADS, 0, stream>>>(
                in, pre, a, as, b, bs, M, N, ncbA, ncbB, rng);
        else if (mode == 1)
            qdual_v4_actb<1, SA, SB, SR><<<grid, V4_THREADS, 0, stream>>>(
                in, pre, a, as, b, bs, M, N, ncbA, ncbB, rng);
        else if (gelu_fast())
            qdual_v4_actb<4, SA, SB, SR><<<grid, V4_THREADS, 0, stream>>>(
                in, pre, a, as, b, bs, M, N, ncbA, ncbB, rng);
        else
            qdual_v4_actb<2, SA, SB, SR><<<grid, V4_THREADS, 0, stream>>>(
                in, pre, a, as, b, bs, M, N, ncbA, ncbB, rng);
    } else if (mode == 1) {
        if (gelu_fast())
            qdual_v4_act<3, SA, SB, SR><<<dim3(M / 64, N / 128), V4_THREADS, 0, stream>>>(
                in, pre, a, as, b, bs, M, N, ncbA, ncbB, rng);
        else
            qdual_v4_act<1, SA, SB, SR><<<dim3(M / 64, N / 128), V4_THREADS, 0, stream>>>(
                in, pre, a, as, b, bs, M, N, ncbA, ncbB, rng);
    } else {
        if (gelu_fast())
            qdual_v4_act<4, SA, SB, SR><<<dim3(M / 64, N / 128), V4_THREADS, 0, stream>>>(
                in, pre, a, as, b, bs, M, N, ncbA, ncbB, rng);
        else
            qdual_v4_act<2, SA, SB, SR><<<dim3(M / 64, N / 128), V4_THREADS, 0, stream>>>(
                in, pre, a, as, b, bs, M, N, ncbA, ncbB, rng);
    }
}

template <int SR>
void launch_v4_sr(int mode, bool sa, bool sb, const void* input, const void* pre_act,
                  void* oA, void* sA, void* oB, void* sB, int M, int N, int ncbA, int ncbB,
                  const at::PhiloxCudaState& rng, cudaStream_t stream) {
    if (sa && sb)
        launch_v4<SR, true, true>(mode, input, pre_act, oA, sA, oB, sB, M, N, ncbA, ncbB, rng, stream);
    else if (sa)
        launch_v4<SR, true, false>(mode, input, pre_act, oA, sA, oB, sB, M, N, ncbA, ncbB, rng, stream);
    else if (sb)
        launch_v4<SR, false, true>(mode, input, pre_act, oA, sA, oB, sB, M, N, ncbA, ncbB, rng, stream);
    else
        launch_v4<SR, false, false>(mode, input, pre_act, oA, sA, oB, sB, M, N, ncbA, ncbB, rng, stream);
}

}  // namespace

// Select the dual-output kernel for this process: 0 restores the
// MXFP4_DUAL_KERNEL default, 3 or 4 force a version. Tests use this to compare
// both kernels in one process.
extern "C" void mxfp4_dual_set_kernel(int version) {
    if (version != 0 && version != 3 && version != 4)
        throw std::runtime_error("dual kernel version must be 0, 3 or 4");
    g_kernel_override = version;
}

// -1 restores the MXFP4_SR_IMPL default; 0 forces software; 1 forces the
// calibrated hardware path (errors if unavailable).
extern "C" void mxfp4_dual_set_sr(int mode) {
    if (mode == -1 || mode == 0) { g_sr_override = mode; return; }
    if (mode != 1) throw std::runtime_error("sr mode must be -1, 0 or 1");
    const int hw = hw_sr_mode();
    if (hw == SR_SW) throw std::runtime_error("hardware stochastic rounding is unavailable");
    g_sr_override = hw;
}

// v4 fused-GELU evaluation: -1 restores MXFP4_GELU (default fast), 0 exact
// (v3-identical), 1 tanh.approx.
extern "C" void mxfp4_dual_set_gelu(int mode) {
    if (mode < -1 || mode > 1) throw std::runtime_error("gelu mode must be -1, 0 or 1");
    g_gelu_override = mode;
}

// Fused-GELU staging: -1 restores MXFP4_GELU_STAGE (default f32), 0 f32, 1 bf16.
extern "C" void mxfp4_dual_set_gelu_stage(int mode) {
    if (mode < -1 || mode > 1) throw std::runtime_error("gelu stage must be -1, 0 or 1");
    g_stage_override = mode;
}

// 1 when the fused-GELU kernels restage in BF16, else 0.
extern "C" int mxfp4_dual_gelu_stage() { return gelu_stage_bf16() ? 1 : 0; }

// BF16(f(x)) for the fused activation in effect (exact or fast GELU; backward
// when pre_act is given): the tensor the bf16-staged kernel quantizes.
extern "C" void mxfp4_dual_act_reference(const void* input, const void* pre_act, void* output,
                                         long long n, uintptr_t stream_ptr) {
    auto* in  = reinterpret_cast<const __nv_bfloat16*>(input);
    auto* pre = reinterpret_cast<const __nv_bfloat16*>(pre_act);
    auto* out = reinterpret_cast<__nv_bfloat16*>(output);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const unsigned grid = static_cast<unsigned>((n + 255) / 256);
    if (!pre_act && gelu_fast())      v4_act_reference<3><<<grid, 256, 0, stream>>>(in, pre, out, n);
    else if (!pre_act)                v4_act_reference<1><<<grid, 256, 0, stream>>>(in, pre, out, n);
    else if (gelu_fast())             v4_act_reference<4><<<grid, 256, 0, stream>>>(in, pre, out, n);
    else                              v4_act_reference<2><<<grid, 256, 0, stream>>>(in, pre, out, n);
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
        throw std::runtime_error(std::string("CUDA error in dual_act_reference: ") +
                                 cudaGetErrorString(err));
}

// Returns (kernel version in use) * 10 + (SR mode in use), for logging/tests.
extern "C" int mxfp4_dual_config() {
    const int k = g_kernel_override ? g_kernel_override : env_kernel_default();
    const int s = g_sr_override >= 0 ? g_sr_override : env_sr_default();
    return k * 10 + s;
}

// Launches v4 when it is selected and covers the call; returns false to fall
// back to v3 (RHT, or shapes that are not whole tiles). use_generator takes
// the stochastic stream from the default CUDA generator (graph-safe) instead
// of `seed`.
bool quantize_dual_output_v4_try(
    const void* input, const void* pre_act,
    void* output_A, void* scales_A, void* output_B, void* scales_B,
    int M, int N, int n_col_blk_A, int n_col_blk_B,
    bool stoch_A, bool stoch_B, unsigned long long seed, bool use_generator,
    uintptr_t stream_ptr, bool rht, bool gelu
) {
    const int version = g_kernel_override ? g_kernel_override : env_kernel_default();
    if (version != 4 || rht) return false;
    const int mode = gelu ? 1 : (pre_act ? 2 : 0);
    if (mode == 0 && (M % 128 || N % 128)) return false;
    if (mode != 0 && (M % 64 || N % 128)) return false;

    const bool any_stoch = stoch_A || stoch_B;
    const int sr = !any_stoch ? SR_SW
                 : (g_sr_override >= 0 ? g_sr_override : env_sr_default());

    at::PhiloxCudaState rng(seed, 0);
    if (any_stoch && use_generator) {
        auto* gen = at::get_generator_or_default<at::CUDAGeneratorImpl>(
            std::nullopt, at::cuda::detail::getDefaultCUDAGenerator());
        std::lock_guard<std::mutex> lock(gen->mutex_);
        rng = gen->philox_cuda_state(4);
    }

    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    if (sr == SR_HW_MSB)
        launch_v4_sr<SR_HW_MSB>(mode, stoch_A, stoch_B, input, pre_act, output_A, scales_A,
                                output_B, scales_B, M, N, n_col_blk_A, n_col_blk_B, rng, stream);
    else if (sr == SR_HW_LSB)
        launch_v4_sr<SR_HW_LSB>(mode, stoch_A, stoch_B, input, pre_act, output_A, scales_A,
                                output_B, scales_B, M, N, n_col_blk_A, n_col_blk_B, rng, stream);
    else
        launch_v4_sr<SR_SW>(mode, stoch_A, stoch_B, input, pre_act, output_A, scales_A,
                            output_B, scales_B, M, N, n_col_blk_A, n_col_blk_B, rng, stream);

    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
        throw std::runtime_error(std::string("CUDA error in quantize_dual_output v4: ") +
                                 cudaGetErrorString(err));
    return true;
}
