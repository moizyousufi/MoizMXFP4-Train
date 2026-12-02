// Copyright (c) 2026 Moiz Yousufi
// SPDX-License-Identifier: Apache-2.0
//
// Optimized MXFP4 Nearest-Rounding Quantization Kernel — v4
//
// Key improvement over v3 (1 lane/element, 32 lanes/block, 8 blocks/CTA):
//   v4: 4 elements per lane via uint2 (64-bit) load, 8 lanes per MXFP4 block,
//       4 blocks per warp, 32 blocks per CTA.
//   Load instructions per MXFP4 block: 32 (v3) → 8 (v4) = 4× reduction.
//   Better utilization of B200's 8 TB/s HBM3e burst bandwidth.
//
// Other optimizations preserved from v3:
//   - Packed scale writes: 32 × uint8 → 8 × uint32_t (100% cache sector use)
//   - Integer-domain absmax (uint16 bit tricks, no FP conversion until scale)
//   - One __syncwarp() + one __syncthreads() per CTA; no atomics

#include <cstdint>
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

__global__ void quantize_mxfp4_v4_kernel(
    const __nv_bfloat16* __restrict__ input,
    PackedFP4*           __restrict__ output,
    E8M0Scale*           __restrict__ scales,
    int64_t num_elements
) {
    // block_scales: root lane (lane_in_block==0) writes after scale compute;
    //              the other 7 lanes of that block read after __syncwarp().
    // scale_exps:  same—root lane writes E8M0 byte; thread 0 packs to uint32 at end.
    __shared__ float   block_scales[BLOCKS_PER_CTA];   // 32 × 4 = 128 bytes
    __shared__ uint8_t scale_exps  [BLOCKS_PER_CTA];   // 32 bytes

    const int tid           = threadIdx.x;
    const int warp_id       = tid >> 5;
    const int lane_id       = tid & 31;
    const int block_in_warp = lane_id / LANES_PER_BLOCK;        // 0..3
    const int lane_in_block = lane_id & (LANES_PER_BLOCK - 1);  // 0..7

    // Shared-memory slot shared by all 8 lanes in one MXFP4 block
    const int smem_slot = warp_id * BLOCKS_PER_WARP + block_in_warp;  // 0..31

    const int mxfp4_block_idx = blockIdx.x * BLOCKS_PER_CTA
                               + warp_id   * BLOCKS_PER_WARP
                               + block_in_warp;

    // Starting element in HBM covered by this lane's 4-element group
    // Widen before scaling: a 70B grad tensor at 131072 tokens is 3.76e9
    // elements, so block_idx * 32 overflows int32.
    const int64_t elem_base = (int64_t)mxfp4_block_idx * KERNEL_MXFP4_BLOCK_SIZE
                            + lane_in_block * ELEMS_PER_LANE;

    // CTA-wide early return (avoids __syncthreads deadlock on fully OOB CTAs)
    const int64_t cta_first_elem = (int64_t)blockIdx.x * BLOCKS_PER_CTA * KERNEL_MXFP4_BLOCK_SIZE;
    if (cta_first_elem >= num_elements) return;

    const bool block_active = ((int64_t)mxfp4_block_idx * KERNEL_MXFP4_BLOCK_SIZE < num_elements);

    // --- Phase 1: 64-bit vectorized load + integer absmax ---
    // uint2 reads 4 BF16 values in one LDG.E.64 instruction (4× fewer vs scalar).
    // BF16 stored as uint16; clearing sign bit gives |BF16| with the same ordering
    // as |float| for finite values → integer max is exact float absmax.
    uint16_t h[4] = {0, 0, 0, 0};
    float    f[4] = {0.f, 0.f, 0.f, 0.f};

    if (block_active) {
        // elem_base is always 8-byte aligned: mxfp4_block * 32 * 2B + lane_in_block * 4 * 2B
        uint2 v = *reinterpret_cast<const uint2*>(&input[elem_base]);
        h[0] = (uint16_t)( v.x        & 0xFFFFu);
        h[1] = (uint16_t)((v.x >> 16) & 0xFFFFu);
        h[2] = (uint16_t)( v.y        & 0xFFFFu);
        h[3] = (uint16_t)((v.y >> 16) & 0xFFFFu);
        for (int i = 0; i < 4; i++) {
            f[i] = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&h[i]));
        }
    }

    // Per-lane absmax across its 4 elements (integer comparison)
    uint16_t my_max = (uint16_t)max(max((int)(h[0] & 0x7FFFu), (int)(h[1] & 0x7FFFu)),
                                    max((int)(h[2] & 0x7FFFu), (int)(h[3] & 0x7FFFu)));

    // --- Phase 2: reduce within 8-lane block group ---
    // The warp holds 4 independent MXFP4 blocks: lanes 0-7, 8-15, 16-23, 24-31.
    // Reduce only within each group using the group's active-lane mask.
    const unsigned int block_mask = 0xFFu << (block_in_warp * 8);
    for (int offset = 4; offset > 0; offset >>= 1) {
        uint16_t other = (uint16_t)__shfl_down_sync(block_mask, (unsigned int)my_max, offset);
        my_max = (my_max > other) ? my_max : other;
    }

    // --- Phase 3: compute scale (root lane of each group only) ---
    float block_scale = 1.f;
    if (lane_in_block == 0) {
        float max_abs = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&my_max));
        uint8_t exp_byte;

        if (!block_active || max_abs == 0.f || !isfinite(max_abs)) {
            exp_byte    = E8M0_EXP_BIAS;
            block_scale = 1.f;
        } else {
            int exp = (int)floorf(log2f(max_abs)) - E2M1_EMAX;
            if (max_abs / exp2f((float)exp) > FP4_MAX_NORMAL) exp += 1;
            exp = MXFP4_CLAMP_E8M0_EXP(exp);
            exp_byte    = (uint8_t)(exp + E8M0_EXP_BIAS);
            block_scale = exp2f((float)exp);
        }
        block_scales[smem_slot] = block_scale;
        scale_exps  [smem_slot] = exp_byte;
    }

    // Full warp sync: ensures all 4 root-lane smem writes are visible before
    // the 28 non-root lanes read their block's scale from shared memory.
    __syncwarp();
    block_scale = block_scales[smem_slot];

    // --- Phase 4: nearest quantize 4 elements ---
    uint8_t fp4[4] = {0, 0, 0, 0};
    if (block_active) {
        for (int i = 0; i < 4; i++) {
            fp4[i] = float_to_fp4_e2m1(f[i] / block_scale);
        }
    }

    // --- Phase 5: pack pairs and write 2 bytes per lane ---
    // Each lane writes 2 consecutive packed bytes covering its 4 elements:
    //   byte 0: high nibble = fp4[0], low nibble = fp4[1]
    //   byte 1: high nibble = fp4[2], low nibble = fp4[3]
    // 8 lanes × 2 bytes = 16 bytes/block = 32 FP4 values/block. ✓
    if (block_active) {
        const int64_t byte_base = (int64_t)mxfp4_block_idx * 16 + lane_in_block * 2;
        output[byte_base    ].data = ((fp4[0] & 0xFu) << 4) | (fp4[1] & 0xFu);
        output[byte_base + 1].data = ((fp4[2] & 0xFu) << 4) | (fp4[3] & 0xFu);
    }

    // --- Phase 6: packed scale write (32 scales → 8 × uint32_t) ---
    // Replaces 32 × STG.E.U8 (3.1% 32B-sector utilization) with 8 × STG.E.32.
    __syncthreads();
    if (tid < 8) {
        uint32_t* dst = reinterpret_cast<uint32_t*>(scales + (size_t)blockIdx.x * BLOCKS_PER_CTA);
        dst[tid] = *reinterpret_cast<const uint32_t*>(&scale_exps[tid * 4]);
    }
}

}  // namespace

// =============================================================================
// Host API
// =============================================================================

extern "C" void quantize_mxfp4_optimized(
    const void* input,
    void*       output,
    void*       scales,
    int64_t     num_elements,
    int         block_size,      // unused: always 32 (MXFP4 OCP standard)
    cudaStream_t stream
) {
    const int64_t num_mxfp4_blocks = (num_elements + KERNEL_MXFP4_BLOCK_SIZE - 1)
                                     / KERNEL_MXFP4_BLOCK_SIZE;
    const int grid_x = (int)((num_mxfp4_blocks + BLOCKS_PER_CTA - 1) / BLOCKS_PER_CTA);

    quantize_mxfp4_v4_kernel<<<dim3(grid_x), dim3(THREADS_PER_CTA), 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(input),
        reinterpret_cast<PackedFP4*>(output),
        reinterpret_cast<E8M0Scale*>(scales),
        num_elements
    );
}
