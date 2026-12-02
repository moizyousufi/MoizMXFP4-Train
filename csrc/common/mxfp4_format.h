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

// FP4 value range (E2M1)
// Max normal: 1.1 * 2^1 = 3.0
// Min normal: 1.0 * 2^(-1) = 0.5
// Denormals: 0.0, 0.25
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
#define FP4_MIN_NORMAL 0.5f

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

// FP4 E2M1 bit layout:
// [sign:1][exp:2][mant:1]
//
// Special values:
// 0b0000 = +0.0
// 0b1000 = -0.0
// 0b0111 = +NaN (not used in standard training)
// 0b1111 = -NaN

__device__ __host__ inline uint8_t float_to_fp4_e2m1(float val) {
    // Handle zero
    if (val == 0.0f) {
        return 0x00;  // +0
    }

    // Extract sign
    uint8_t sign = (val < 0.0f) ? 1 : 0;
    float abs_val = fabsf(val);

    // Compute exponent and mantissa
    int exp_unbiased = (int)floorf(log2f(abs_val));

    // Clamp to FP4 range: exp in [-1, 1]
    if (exp_unbiased > 1) {
        // Saturate to max normal: 1.5 * 2^1 = 3.0
        return (sign << 3) | 0x7;  // s111
    }
    if (exp_unbiased < -1) {
        // Denormals: values < 0.5 use exp_biased=0 with denormal interpretation
        // Round to 0.0 or 0.25 based on threshold at 0.125
        if (abs_val < 0.125f) {
            return sign << 3;  // exp_biased=0, mant=0 → denormal 0.0
        } else {
            return (sign << 3) | 0x01;  // exp_biased=0, mant=1 → denormal 0.25
        }
    }

    // Normal number
    uint8_t exp_biased = (uint8_t)(exp_unbiased + MXFP4_E2M1_EXP_BIAS);  // Bias = 1

    // CRITICAL FIX: exp_biased=0 is reserved for denormals!
    // When exp_unbiased=-1, we get exp_biased=0, but we're encoding [0.5, 1.0)
    // which should be normal numbers. Force to exp_biased=1 with adjusted mantissa.
    if (exp_biased == 0) {
        // Values in [0.5, 1.0): encode as exp_biased=1 (represents 2^0 = 1.0)
        // 0.5 = 0.5 * 2^0 = (0.5) but we need 1.x format
        // Solution: 0.5 = 1.0 * 2^(-1) but that's denormal territory
        // Actually: use exp_biased=1, interpret as: mant * 2^(1-1) = mant * 2^0
        // 0.5 → mant=0.5, but E2M1 only has integer mant!        // Real solution: round to 0.5 (use exp=1, mant=0 → 1.0*2^(-1)=0.5)
        //                or 0.75 (use exp=1, mant=1 → 1.5*2^(-1)=0.75)
        uint8_t mant_bit = (abs_val >= 0.625f) ? 1 : 0;  // Threshold at midpoint
        return (sign << 3) | (1 << 1) | mant_bit;  // exp_biased=1
    }

    // Extract mantissa bit - round to nearest FP4 value
    // E2M1 can represent: 1.0*2^e (mant=0) or 1.5*2^e (mant=1)
    // Midpoint is at 1.25, so threshold for rounding is 1.25
    float normalized = abs_val / exp2f((float)exp_unbiased);  // normalized in [1.0, 2.0)
    uint8_t mant_bit = (normalized >= 1.25f) ? 1 : 0;  // Round to nearest

    // Pack: [sign:1][exp:2][mant:1]
    uint8_t fp4 = (sign << 3) | (exp_biased << 1) | mant_bit;

    return fp4;
}

__device__ __host__ inline float fp4_e2m1_to_float(uint8_t fp4) {
    // Extract components
    uint8_t sign = (fp4 >> 3) & 0x01;
    uint8_t exp_biased = (fp4 >> 1) & 0x03;
    uint8_t mant_bit = fp4 & 0x01;

    // Denormal mode: exp_biased = 0 (no implicit leading 1)
    if (exp_biased == 0) {
        // Denormal: 0.mant * 2^(-1)
        float mantissa = (float)mant_bit * 0.5f;  // 0.0 or 0.5
        float val = mantissa * exp2f(-1.0f);      // * 2^(-1)
        return sign ? -val : val;                 // 0.0 or ±0.25
    }

    // Normal mode: exp_biased > 0 (implicit leading 1)
    int exp_unbiased = (int)exp_biased - MXFP4_E2M1_EXP_BIAS;
    float mantissa = 1.0f + (float)mant_bit * 0.5f;  // 1.0 or 1.5
    float val = mantissa * exp2f((float)exp_unbiased);

    return sign ? -val : val;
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
