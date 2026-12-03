// Copyright (c) 2026 Moiz Yousufi
// SPDX-License-Identifier: Apache-2.0
//
// MXFP4 Format Definitions (OCP MX Specification v1.0)
// Shared by the CUDA kernels (JIT and pre-built paths)

#ifndef MXFP4_FORMAT_H
#define MXFP4_FORMAT_H

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <string.h>

// =============================================================================
// MXFP4 Format Constants (OCP MX v1.0)
// =============================================================================

// E2M1 Format (FP4)
// - 1 sign bit
// - 2 exponent bits (bias = 1)
// - 1 mantissa bit
#define FP4_SIGN_BITS 1
#define FP4_EXP_BITS 2
#define FP4_MANT_BITS 1
// NOTE: Named MXFP4_E2M1_EXP_BIAS (not FP4_EXP_BIAS) to avoid clashing with the
// identically-named local variable in CUDA 13.1+ cuda_fp4.hpp.
#define MXFP4_E2M1_EXP_BIAS 1

// E8M0 Format (Scales)
// - 8 exponent bits (bias = 127, same as FP32)
// - 0 mantissa bits (power of 2)
#define E8M0_EXP_BITS 8
#define E8M0_EXP_BIAS 127

// Block size (OCP standard)
#define MXFP4_BLOCK_SIZE 32

// FP4 value range (E2M1, exponent bias 1). The eight magnitudes, by code:
//   0b000 0.0   0b001 0.5   0b010 1.0   0b011 1.5
//   0b100 2.0   0b101 3.0   0b110 4.0   0b111 6.0
// Max normal 1.5 * 2^2 = 6.0; min normal 1.0 * 2^0 = 1.0; the one subnormal is
// 0.5 * 2^0 = 0.5 (code 0b001). No infinities or NaN. This is what the tensor
// cores decode and what cvt.rn.satfinite.e2m1x2 encodes.
// E2M1's largest magnitude is 6.0 = 1.5 * 2^2, not 3.0. This is used to decide
// whether a block's absmax still fits after scaling, so a value of 3.0 both
// understates the format and -- combined with the exponent below -- meant the
// check could never fire.
#define FP4_MAX_NORMAL 6.0f

// The E8M0 block scale is 2^(floor(log2(absmax)) - E2M1_EMAX), which puts a
// block's absmax near E2M1's top magnitude instead of near 1.0.
//
// Without the offset, absmax/scale lands in [1, 2) and the quantizer only ever
// reaches the magnitudes {0, .5, 1, 1.5, 2} -- five of the format's eight, so
// roughly three bits of a four-bit format. Measured SQNR against fp32, 32-element
// blocks:
//
//   distribution   offset 0   offset 2
//   gaussian        11.59 dB   18.75 dB
//   uniform         18.06 dB   20.11 dB
//   1% x20 heavy    12.20 dB   15.32 dB
//   lognormal       10.46 dB   16.10 dB
//
// Better on every distribution tested. This is the OCP MX convention: the spec
// sets X = 2^(floor(log2(absmax)) - emax_elem), and emax_elem is 2 for E2M1.
#define E2M1_EMAX 2

// E8M0 stores the block exponent biased by 127 in a single byte, so the
// representable range is [-127, 127] (the OCP spec reserves 255 for NaN).
//
// Clamping is not defensive padding. Subtracting E2M1_EMAX pushes the exponent
// two lower, and a gradient block whose absmax sits near BF16's smallest normal
// (2^-126) then lands below -127. The cast to uint8 *wraps*: exp = -128 becomes
// byte 255, a scale of 2^128 instead of 2^-128. In the GEMM scale_A * scale_B
// then overflows to inf, inf * 0 is NaN, and whole rows of grad_weight come back
// NaN. Synthetic tensors never get small enough to show it; a real model's
// gradients do.
#define E8M0_EXP_MIN (-127)
#define E8M0_EXP_MAX 127

#define MXFP4_CLAMP_E8M0_EXP(e) \
    ((e) < E8M0_EXP_MIN ? E8M0_EXP_MIN : ((e) > E8M0_EXP_MAX ? E8M0_EXP_MAX : (e)))
#define FP4_MIN_NORMAL 1.0f

// =============================================================================
// MXFP4 Data Structures
// =============================================================================

// Packed FP4 storage (2 elements per byte)
// Layout: [elem1 (lower 4 bits) | elem0 (upper 4 bits)]
struct __align__(1) PackedFP4 {
    uint8_t data;

    __device__ __host__ inline uint8_t get_elem0() const {
        return (data >> 4) & 0x0F;
    }

    __device__ __host__ inline uint8_t get_elem1() const {
        return data & 0x0F;
    }

    __device__ __host__ inline void set_elem0(uint8_t val) {
        data = (data & 0x0F) | ((val & 0x0F) << 4);
    }

    __device__ __host__ inline void set_elem1(uint8_t val) {
        data = (data & 0xF0) | (val & 0x0F);
    }
};

// E8M0 scale (power of 2)
struct __align__(1) E8M0Scale {
    uint8_t exponent;  // Biased exponent (bias = 127)

    __device__ __host__ inline float to_float() const {
        // E8M0: scale = 2^(exponent - bias)
        int exp = (int)exponent - E8M0_EXP_BIAS;
        return exp2f((float)exp);
    }

    __device__ __host__ inline void from_float(float scale) {
        // Find exponent such that 2^exp ≈ scale
        int exp = (int)floorf(log2f(scale));
        // Same wrap hazard as the block-scale path: an out-of-range exponent
        // cast to uint8 silently becomes a wildly wrong scale rather than a
        // clipped one.
        exp = MXFP4_CLAMP_E8M0_EXP(exp);
        exponent = (uint8_t)(exp + E8M0_EXP_BIAS);
    }
};

// MXFP4 block: 32 FP4 elements + 1 E8M0 scale
struct __align__(16) MXFP4Block {
    PackedFP4 elements[MXFP4_BLOCK_SIZE / 2];  // 16 bytes (32 elements, 2 per byte)
    E8M0Scale scale;                           // 1 byte
    uint8_t _padding[15];                      // Padding to 32 bytes for alignment
};

// =============================================================================
// FP4 Encoding/Decoding (E2M1)
// =============================================================================

// FP4 E2M1 bit layout: [sign:1][exp:2][mant:1], exponent bias 1.
//   exp 0: subnormal, value 0.mant * 2^0     -> 0.0, 0.5
//   exp e: normal,    value 1.mant * 2^(e-1) -> 1, 1.5, 2, 3, 4, 6
// 0b0000 is +0 and 0b1000 is -0. There is no infinity or NaN: 0b0111 is 6.0.
//
// The software quantize kernels (quantize_optimized.cu,
// quantize_stochastic_optimized.cu, stochastic_round.cu) encode with these
// functions and fp4_matmul.cu decodes with them, while the native kernels use
// the hardware cvt and the FP4 GEMM decodes in the tensor cores. The two must
// agree code for code; tests/test_e2m1_codec.py holds them to it. Until
// 2026-12-03 the subnormal decoded as 0.25 and the encoder followed a format
// with half these magnitudes (max 3.0), so the software paths and
// dequantize() disagreed with the GEMM.

// Sign bit of a float, including -0.0, on host and device.
__device__ __host__ inline uint8_t fp4_sign_bit(float val) {
    uint32_t bits;
    memcpy(&bits, &val, sizeof(bits));
    return (uint8_t)((bits >> 31) << 3);
}

// Round to the nearest E2M1 value, ties to the even code (mantissa bit 0), and
// saturate at +-6: cvt.rn.satfinite.e2m1x2. Each threshold is the midpoint
// between two neighbours; a value exactly on it goes to the even one. A NaN
// input becomes +-6 (all comparisons fail).
__device__ __host__ inline uint8_t float_to_fp4_e2m1(float val) {
    const float a = fabsf(val);
    uint8_t code;
    if      (a <= 0.25f) code = 0;   // 0.25 is the tie between 0 and 0.5
    else if (a <  0.75f) code = 1;   // 0.5;  0.75 ties to 1.0
    else if (a <= 1.25f) code = 2;   // 1.0;  1.25 ties to 1.0
    else if (a <  1.75f) code = 3;   // 1.5;  1.75 ties to 2.0
    else if (a <= 2.50f) code = 4;   // 2.0;  2.5 ties to 2.0
    else if (a <  3.50f) code = 5;   // 3.0;  3.5 ties to 4.0
    else if (a <= 5.00f) code = 6;   // 4.0;  5.0 ties to 4.0
    else                 code = 7;   // 6.0, and everything above it
    return fp4_sign_bit(val) | code;
}

__device__ __host__ inline float fp4_e2m1_to_float(uint8_t fp4) {
    const uint8_t m = fp4 & 0x7;
    // codes 0-1: 0.mant * 2^0; codes 2-7: 1.mant * 2^(exp - 1)
    const float val = (m < 2) ? 0.5f * (float)m
                              : (1.0f + 0.5f * (float)(m & 1)) * (float)(1u << ((m >> 1) - 1));
    return (fp4 & 0x8) ? -val : val;
}

// Stochastic rounding of a value already divided by its block scale: up to the
// next E2M1 value with probability equal to the fraction of the gap covered, so
// E[decode(code)] = val for |val| <= 6. u is uniform on [0, 1). The gap is 0.5
// below 2, 1 in [2, 4) and 2 in [4, 6]; rounding to integers instead skips 0.5
// and 1.5, and reaches 5, which E2M1 does not have. Saturates at +-6.
__device__ __host__ inline uint8_t float_to_fp4_e2m1_stochastic(float val, float u) {
    const float a = fminf(fabsf(val), FP4_MAX_NORMAL);
    const float step = (a < 2.0f) ? 0.5f : ((a < 4.0f) ? 1.0f : 2.0f);
    const float lo = floorf(a / step) * step;   // exact: step is a power of two
    const float up = (u < (a - lo) / step) ? step : 0.0f;
    return fp4_sign_bit(val) | float_to_fp4_e2m1(lo + up);   // lo + up is an E2M1 value
}

// =============================================================================
// Stochastic Rounding Modes
// =============================================================================

enum class RoundMode {
    NEAREST,         // Standard round-to-nearest
    STOCHASTIC,      // Stochastic rounding (unbiased)
    DITHER_SCALE     // Tseng et al. (2025): scale by 3/4, stochastic round, scale back
};

// =============================================================================
// Utilities
// =============================================================================

// Compute shared exponent for a block (max absolute value)
__device__ inline float compute_shared_exponent(const float* block, int size) {
    float max_abs = 0.0f;
    for (int i = 0; i < size; i++) {
        max_abs = fmaxf(max_abs, fabsf(block[i]));
    }
    return max_abs;
}

// Convert __nv_bfloat16 to float (for Blackwell compatibility)
__device__ inline float bf16_to_float(__nv_bfloat16 val) {
    return __bfloat162float(val);
}

// Convert float to __nv_bfloat16
__device__ inline __nv_bfloat16 float_to_bf16(float val) {
    return __float2bfloat16(val);
}

#endif // MXFP4_FORMAT_H
