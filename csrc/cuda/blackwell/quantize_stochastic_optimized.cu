// Copyright (c) 2026 Moiz Yousufi
// SPDX-License-Identifier: Apache-2.0
//
// Optimized MXFP4 Stochastic Quantization Kernel — v4
//
// Key improvement over v3 (1 lane/element, scalar load, 32 lanes/block):
//   v4: 4 elements per lane via uint2 (64-bit) load, 8 lanes per MXFP4 block,
//       4 blocks per warp, 32 blocks per CTA.
//   Load instructions per MXFP4 block: 32 (v3) → 8 (v4) = 4× reduction.
//
// Stochastic rounding specifics:
//   - Stateless splitmix32 RNG: each element uses seed XOR (index * 0x9e3779b9).
//     4 RNG calls per lane (one per element), no cuRAND state needed.
//   - Float-domain warp reduce (fmaxf) instead of integer—simpler since we
//     already need float values for the rand/round operations.
//
// Other optimizations:
//   - Packed scale writes: 32 × uint8 → 8 × uint32_t
//   - One __syncwarp() + one __syncthreads() per CTA; no atomics

#include "../../common/mxfp4_format.h"
#include <cuda_runtime.h>

namespace {

constexpr int KERNEL_MXFP4_BLOCK_SIZE = 32;
constexpr int ELEMS_PER_LANE          = 4;    // uint2 = 64-bit = 4 × BF16
constexpr int LANES_PER_BLOCK         = KERNEL_MXFP4_BLOCK_SIZE / ELEMS_PER_LANE;  // 8
constexpr int BLOCKS_PER_WARP         = 32 / LANES_PER_BLOCK;                       // 4
constexpr int WARPS_PER_CTA           = 8;
constexpr int BLOCKS_PER_CTA          = WARPS_PER_CTA * BLOCKS_PER_WARP;            // 32
constexpr int THREADS_PER_CTA         = WARPS_PER_CTA * 32;                          // 256

__device__ __forceinline__ uint32_t splitmix32(uint32_t x) {
    x += 0x9e3779b9u;
    x = (x ^ (x >> 16)) * 0x85ebca6bu;
    x = (x ^ (x >> 13)) * 0xc2b2ae35u;
    return x ^ (x >> 16);
}

__device__ __forceinline__ float random_uniform01(unsigned long long seed, int64_t index) {
    // XOR in the high word so indices past 2^32 do not alias. Below 2^32 the
    // high word is zero and the low 32 bits of index*GOLDEN match 32-bit
    // arithmetic, so the stream is unchanged there.
    uint32_t s = (uint32_t)seed ^ (uint32_t)((uint64_t)index * 0x9e3779b9ull)
                               ^ (uint32_t)((uint64_t)index >> 32);
    return (float)splitmix32(s) * (1.f / 4294967296.f);
}

__global__ void quantize_stochastic_v4_kernel(
    const __nv_bfloat16* __restrict__ input,
    PackedFP4*           __restrict__ output,
    E8M0Scale*           __restrict__ scales,
    int64_t num_elements,
    unsigned long long seed
) {
    __shared__ float   block_scales[BLOCKS_PER_CTA];   // 128 bytes
    __shared__ uint8_t scale_exps  [BLOCKS_PER_CTA];   // 32 bytes

    const int tid           = threadIdx.x;
    const int warp_id       = tid >> 5;
    const int lane_id       = tid & 31;
    const int block_in_warp = lane_id / LANES_PER_BLOCK;
    const int lane_in_block = lane_id & (LANES_PER_BLOCK - 1);

    const int smem_slot = warp_id * BLOCKS_PER_WARP + block_in_warp;

    const int mxfp4_block_idx = blockIdx.x * BLOCKS_PER_CTA
                               + warp_id   * BLOCKS_PER_WARP
                               + block_in_warp;

    // Widen before scaling: block_idx * 32 overflows int32 past ~2.1e9 elements.
    const int64_t elem_base = (int64_t)mxfp4_block_idx * KERNEL_MXFP4_BLOCK_SIZE
                            + lane_in_block * ELEMS_PER_LANE;

    const int64_t cta_first_elem = (int64_t)blockIdx.x * BLOCKS_PER_CTA * KERNEL_MXFP4_BLOCK_SIZE;
    if (cta_first_elem >= num_elements) return;

    const bool block_active = ((int64_t)mxfp4_block_idx * KERNEL_MXFP4_BLOCK_SIZE < num_elements);

    // --- Phase 1: 64-bit vectorized load ---
    float f[4] = {0.f, 0.f, 0.f, 0.f};
    if (block_active) {
        uint2 v = *reinterpret_cast<const uint2*>(&input[elem_base]);
        uint16_t h[4];
        h[0] = (uint16_t)( v.x        & 0xFFFFu);
        h[1] = (uint16_t)((v.x >> 16) & 0xFFFFu);
        h[2] = (uint16_t)( v.y        & 0xFFFFu);
        h[3] = (uint16_t)((v.y >> 16) & 0xFFFFu);
        for (int i = 0; i < 4; i++) {
            f[i] = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&h[i]));
        }
    }

    // Per-lane float absmax across 4 elements
    float my_abs = fmaxf(fmaxf(fabsf(f[0]), fabsf(f[1])),
                         fmaxf(fabsf(f[2]), fabsf(f[3])));

    // --- Phase 2: reduce within 8-lane block group ---
    const unsigned int block_mask = 0xFFu << (block_in_warp * 8);
    for (int offset = 4; offset > 0; offset >>= 1) {
        my_abs = fmaxf(my_abs, __shfl_down_sync(block_mask, my_abs, offset));
    }

    // --- Phase 3: compute scale (root lane of each group) ---
    float block_scale = 1.f;
    if (lane_in_block == 0) {
        uint8_t exp_byte;
        if (!block_active || my_abs == 0.f || !isfinite(my_abs)) {
            exp_byte    = E8M0_EXP_BIAS;
            block_scale = 1.f;
        } else {
            int exp = (int)floorf(log2f(my_abs)) - E2M1_EMAX;
            if (my_abs / exp2f((float)exp) > FP4_MAX_NORMAL) exp += 1;
            exp = MXFP4_CLAMP_E8M0_EXP(exp);
            exp_byte    = (uint8_t)(exp + E8M0_EXP_BIAS);
            block_scale = exp2f((float)exp);
        }
        block_scales[smem_slot] = block_scale;
        scale_exps  [smem_slot] = exp_byte;
    }
    __syncwarp();
    block_scale = block_scales[smem_slot];

    // --- Phase 4: stochastic quantize 4 elements ---
    // Each element gets an independent RNG call keyed on its global index.
    // fp4[i] must be valid (0) for ALL lanes before the packing shuffles below.
    uint8_t fp4[4] = {0, 0, 0, 0};
    if (block_active) {
        for (int i = 0; i < 4; i++) {
            float normalized = f[i] / block_scale;
            float frac       = normalized - floorf(normalized);
            float rand_val   = random_uniform01(seed, elem_base + i);
            float rounded    = (rand_val < frac) ? ceilf(normalized) : floorf(normalized);
            fp4[i] = float_to_fp4_e2m1(rounded);
        }
    }

    // --- Phase 5: pack pairs and write 2 bytes per lane ---
    // No __shfl_down_sync needed: each lane packs its own 4 values directly.
    if (block_active) {
        const int64_t byte_base = (int64_t)mxfp4_block_idx * 16 + lane_in_block * 2;
        output[byte_base    ].data = ((fp4[0] & 0xFu) << 4) | (fp4[1] & 0xFu);
        output[byte_base + 1].data = ((fp4[2] & 0xFu) << 4) | (fp4[3] & 0xFu);
    }

    // --- Phase 6: packed scale write (32 scales → 8 × uint32_t) ---
    __syncthreads();
    if (tid < 8) {
        uint32_t* dst = reinterpret_cast<uint32_t*>(scales + (size_t)blockIdx.x * BLOCKS_PER_CTA);
        dst[tid] = *reinterpret_cast<const uint32_t*>(&scale_exps[tid * 4]);
    }
}

}  // namespace

extern "C" void launch_quantize_stochastic_optimized(
    const void* input,
    void* output,
    void* scales,
    int64_t num_elements,
    int block_size,
    unsigned long long seed,
    cudaStream_t stream
) {
    const int64_t num_mxfp4_blocks = (num_elements + KERNEL_MXFP4_BLOCK_SIZE - 1)
                                 / KERNEL_MXFP4_BLOCK_SIZE;
    const int grid_x = (int)((num_mxfp4_blocks + BLOCKS_PER_CTA - 1) / BLOCKS_PER_CTA);

    quantize_stochastic_v4_kernel<<<dim3(grid_x), dim3(THREADS_PER_CTA), 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(input),
        reinterpret_cast<PackedFP4*>(output),
        reinterpret_cast<E8M0Scale*>(scales),
        num_elements,
        seed
    );
}
