// Copyright (c) 2026 Moiz Yousufi
// SPDX-License-Identifier: Apache-2.0
//
// Native FP4 Quantization using Blackwell Hardware Instructions
//
// v5: Vectorized 64-bit loads with parallel 4-block processing per warp.
//
//   v4 loaded BF16 scalars (16-bit per lane) and processed BLOCKS_PER_WARP blocks
//   sequentially per lane. v5 instead assigns 8 lanes to each MXFP4 block (32 elems)
//   and each lane loads 4 BF16 as a single uint2 (64-bit) load — 4× fewer load
//   instructions per lane.
//
//   Lane assignment (warp = 32 lanes, 4 blocks, 8 lanes/block, 4 elems/lane):
//     block_in_warp = lane_id / 8     (0..3)
//     lane_in_block = lane_id % 8     (0..7)
//     load_addr     = base_elem + block_in_warp*32 + lane_in_block*4
//
//   All 4 blocks are processed fully in parallel (no sequential loop over BPW).
//   This eliminates 4× the register-file round-trips and maximizes ILP.
//
//   Max reduction uses 8-lane subgroup masks (CUDA 9.0+ independent subgroups):
//     sg_mask = 0xFFu << (block_in_warp * 8)   — lanes sharing the same block
//
//   After reduction, scale bytes are collected by 4 warp-wide shuffles (all 32
//   lanes participate) and written as a single uint32_t by lane 0 (same
//   write_scales<4> fast path as v4).
//
//   Packing: each lane independently packs its 2 (even,odd) pairs into 2 bytes.
//   No cross-lane shuffle needed for packing — the load covers 4 consecutive
//   elements so pairs (0,1) and (2,3) are always even+odd.
//
//   Dispatch:
//     grid_size >= num_sms*2 at BPW=4  → v5 (vectorized, 4 blocks/warp in parallel)
//     grid_size >= num_sms*2 at BPW=2  → v4<2> (split-K, sequential)
//     else                             → v4<1> (split-K, sequential)
//
// v4 (kept for BPW=1,2 split-K): software-pipelined template, sequential per-block.
//   Phase B.3: fused to_blocked() swizzle (scale_cols path).
//   Phase B.4: BLOCKS_PER_WARP template param, launched with fewer blocks/CTA for
//              small tensors to improve SM utilization on B200 (132 SMs).
//
// PTX instruction: cvt.rn.satfinite.e2m1x2.f32 dst, src_b, src_a
//   dst[7:4] = fp4(src_b)  (upper nibble)
//   dst[3:0] = fp4(src_a)  (lower nibble)

#include <cstdint>
#include "../../common/mxfp4_format.h"
#include <cuda_runtime.h>
#include <stdexcept>
#include <string>

namespace {

constexpr int KERNEL_MXFP4_BLOCK_SIZE = 32;
constexpr int WARPS_PER_CTA           = 8;
constexpr int THREADS_PER_CTA         = WARPS_PER_CTA * 32;  // 256

// v5 constants
constexpr int V5_BLOCKS_PER_WARP  = 4;
constexpr int V5_LANES_PER_BLOCK  = 8;   // WARP_SIZE / V5_BLOCKS_PER_WARP
constexpr int V5_ELEMS_PER_LANE   = 4;   // BLOCK_SIZE / V5_LANES_PER_BLOCK

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

__device__ __forceinline__ float warpReduceMax(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        val = fmaxf(val, __shfl_down_sync(0xffffffff, val, offset));
    return val;
}

// Reduce max within an 8-lane subgroup using an independent subgroup mask.
// CUDA 9.0+ allows different lanes to call __shfl_down_sync with different
// masks provided all lanes in each mask are converged — valid here since all
// 32 lanes take the same code path (no divergence around the loop).
__device__ __forceinline__ float subgroupReduceMax8(float val, unsigned sg_mask) {
    #pragma unroll
    for (int offset = 4; offset > 0; offset >>= 1)
        val = fmaxf(val, __shfl_down_sync(sg_mask, val, offset));
    return val;
}

__device__ __forceinline__ uint32_t splitmix32(uint32_t x) {
    x += 0x9e3779b9u;
    x = (x ^ (x >> 16)) * 0x85ebca6bu;
    x = (x ^ (x >> 13)) * 0xc2b2ae35u;
    return x ^ (x >> 16);
}

__device__ __forceinline__ float random_uniform01(unsigned long long seed, int64_t index) {
    // XOR in the high word so indices past 2^32 do not alias. Below 2^32 the
    // high word is zero and the low 32 bits of index*GOLDEN are the same in
    // 32- and 64-bit arithmetic, so the stream is unchanged there.
    uint32_t s    = static_cast<uint32_t>(seed)
                  ^ static_cast<uint32_t>(static_cast<uint64_t>(index) * 0x9e3779b9ull)
                  ^ static_cast<uint32_t>(static_cast<uint64_t>(index) >> 32);
    uint32_t bits = splitmix32(s);
    return static_cast<float>(bits) * (1.0f / 4294967296.0f);
}

// Pack two normalized FP32 values into one byte using native PTX.
// Output byte: bits[7:4]=fp4(even_val), bits[3:0]=fp4(odd_val)
//
// PTX note: cvt.rn.satfinite.e2m1x2.f32 writes to a .b8 destination.
// %1 = odd_val  → lower nibble (src_a in PTX)
// %2 = even_val → upper nibble (src_b in PTX)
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

// Compute E8M0 scale and return float scale value.
__device__ __forceinline__ float compute_scale_value(float max_abs, uint8_t* exp_out) {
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

// Write BPW scale bytes for this warp.
//
// scale_cols > 0 → swizzled TMEM layout (to_blocked-compatible).
//   Fast path (BPW==4, LLM dims: scale_cols >= 4, scale_cols%4==0):
//     4 consecutive scale bytes packed as uint32_t (one 4-byte store).
//   Slow path: each byte written individually.
//
// scale_cols == 0 → flat 1D layout.
template <int BPW>
__device__ __forceinline__ void write_scales(
    E8M0Scale* __restrict__ scales,
    const uint8_t*          scale_byte,
    int                     base_block,
    int                     base_elem,
    int64_t                 num_elements,
    int                     scale_cols,
    int                     n_col_blocks
) {
    if (scale_cols > 0) {
        const int c0 = base_block % scale_cols;
        if constexpr (BPW == 4) {
            if (scale_cols >= 4 && (c0 % 4) == 0) {
                const int r         = base_block / scale_cols;
                const int block_out = (r / 128) * n_col_blocks + (c0 / 4);
                const int within    = (r % 32) * 16 + ((r % 128) / 32) * 4;
                uint32_t packed = (uint32_t)scale_byte[0]
                                | ((uint32_t)scale_byte[1] <<  8)
                                | ((uint32_t)scale_byte[2] << 16)
                                | ((uint32_t)scale_byte[3] << 24);
                *reinterpret_cast<uint32_t*>((uint8_t*)scales + block_out * 512 + within) = packed;
                return;
            }
        }
        #pragma unroll
        for (int b = 0; b < BPW; b++) {
            const int64_t blk_start = base_elem + b * KERNEL_MXFP4_BLOCK_SIZE;
            if (blk_start >= num_elements) break;
            const int bi        = base_block + b;
            const int r         = bi / scale_cols;
            const int c         = bi % scale_cols;
            const int block_out = (r / 128) * n_col_blocks + (c / 4);
            const int within    = (r % 32) * 16 + ((r % 128) / 32) * 4 + (c % 4);
            ((uint8_t*)scales)[block_out * 512 + within] = scale_byte[b];
        }
    } else {
        #pragma unroll
        for (int b = 0; b < BPW; b++) {
            const int64_t blk_start = base_elem + b * KERNEL_MXFP4_BLOCK_SIZE;
            if (blk_start < num_elements)
                scales[base_block + b].exponent = scale_byte[b];
        }
    }
}

// =============================================================================
// v5: Vectorized deterministic kernel (nearest rounding)
//
// 8 lanes/block, 4 blocks/warp, each lane loads 4 BF16 via uint2 (64-bit).
// All 4 blocks are processed in parallel — no sequential loop over BPW.
// =============================================================================

__global__ void quantize_native_deterministic_v5(
    const __nv_bfloat16* __restrict__ input,
    PackedFP4* __restrict__           output,
    E8M0Scale* __restrict__           scales,
    int64_t                           num_elements,
    int                               scale_cols,
    int                               n_col_blocks
) {
    const int tid          = threadIdx.x;
    const int warp_id      = tid >> 5;
    const int lane_id      = tid & 31;
    const int block_in_warp = lane_id / V5_LANES_PER_BLOCK;   // 0..3
    const int lane_in_block = lane_id % V5_LANES_PER_BLOCK;   // 0..7

    const int base_block = (blockIdx.x * WARPS_PER_CTA + warp_id) * V5_BLOCKS_PER_WARP;
    const int64_t base_elem = (int64_t)base_block * KERNEL_MXFP4_BLOCK_SIZE;

    if (base_elem >= num_elements) return;

    const int block_idx = base_block + block_in_warp;
    const int64_t load_elem = base_elem + block_in_warp * KERNEL_MXFP4_BLOCK_SIZE
                                        + lane_in_block * V5_ELEMS_PER_LANE;

    // -------------------------------------------------------------------------
    // Phase 1: Vectorized load — 4 BF16 per lane via uint2 (64-bit).
    // load_elem is always 8-byte aligned: block starts at 64-byte boundary,
    // lane_in_block*4 BF16 = lane_in_block*8 bytes, always divisible by 8.
    // -------------------------------------------------------------------------
    float v[V5_ELEMS_PER_LANE];
    if (load_elem + V5_ELEMS_PER_LANE - 1 < num_elements) {
        // Fast path: all 4 elements in bounds → single 64-bit load.
        uint2 raw = *reinterpret_cast<const uint2*>(input + load_elem);
        // Reinterpret the 8 bytes as 4 consecutive BF16 values.
        const __nv_bfloat16* p = reinterpret_cast<const __nv_bfloat16*>(&raw);
        v[0] = __bfloat162float(p[0]);
        v[1] = __bfloat162float(p[1]);
        v[2] = __bfloat162float(p[2]);
        v[3] = __bfloat162float(p[3]);
    } else {
        // Slow path: tail of tensor — load elements individually with guard.
        #pragma unroll
        for (int e = 0; e < V5_ELEMS_PER_LANE; e++)
            v[e] = (load_elem + e < num_elements)
                   ? __bfloat162float(input[load_elem + e]) : 0.0f;
    }

    // -------------------------------------------------------------------------
    // Phase 2: Absmax within each 8-lane subgroup (one subgroup per block).
    //
    // sg_mask isolates the 8 lanes that share this block. CUDA 9.0+ supports
    // different subgroups calling __shfl_down_sync with different masks at the
    // same program point (all 32 lanes remain converged).
    // -------------------------------------------------------------------------
    const unsigned sg_mask = 0xFFu << (block_in_warp * 8);
    float local_max = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])),
                            fmaxf(fabsf(v[2]), fabsf(v[3])));
    local_max = subgroupReduceMax8(local_max, sg_mask);
    // After reduction, only the group base lane (lane_in_block==0) has the max.
    // Broadcast within subgroup from group base lane.
    local_max = __shfl_sync(sg_mask, local_max, block_in_warp * V5_LANES_PER_BLOCK);

    // -------------------------------------------------------------------------
    // Phase 3: E8M0 scale — each group base lane computes; collect via 4
    // warp-wide shuffles so lane 0 can write the packed uint32_t.
    // -------------------------------------------------------------------------
    float   scale_val  = 1.0f;
    uint8_t scale_byte_v = E8M0_EXP_BIAS;
    if (lane_in_block == 0 && (int64_t)block_idx * KERNEL_MXFP4_BLOCK_SIZE < num_elements)
        scale_val = compute_scale_value(local_max, &scale_byte_v);

    // Broadcast scale_val within subgroup so all 8 lanes can normalize.
    scale_val = __shfl_sync(sg_mask, scale_val, block_in_warp * V5_LANES_PER_BLOCK);

    // Collect scale bytes from the 4 group base lanes (0, 8, 16, 24) at lane 0.
    // All 32 lanes participate in each warp-wide shuffle (same mask, same srcLane).
    uint8_t sb[V5_BLOCKS_PER_WARP];
    sb[0] = (uint8_t)__shfl_sync(0xFFFFFFFF, (unsigned)scale_byte_v,  0);
    sb[1] = (uint8_t)__shfl_sync(0xFFFFFFFF, (unsigned)scale_byte_v,  8);
    sb[2] = (uint8_t)__shfl_sync(0xFFFFFFFF, (unsigned)scale_byte_v, 16);
    sb[3] = (uint8_t)__shfl_sync(0xFFFFFFFF, (unsigned)scale_byte_v, 24);

    // -------------------------------------------------------------------------
    // Phase 4: Normalize, pack, write FP4 output.
    // Each lane writes 2 bytes covering elements [load_elem..load_elem+3].
    // Pairs are (elem0, elem1) and (elem2, elem3) — both always even+odd
    // since lane_in_block*4 is always a multiple of 4 (even).
    // -------------------------------------------------------------------------
    if ((int64_t)block_idx * KERNEL_MXFP4_BLOCK_SIZE < num_elements) {
        float n0 = v[0] / scale_val;
        float n1 = v[1] / scale_val;
        float n2 = v[2] / scale_val;
        float n3 = v[3] / scale_val;

        const int64_t out_base = (int64_t)block_idx * (KERNEL_MXFP4_BLOCK_SIZE / 2)
                           + lane_in_block * (V5_ELEMS_PER_LANE / 2);
        if (load_elem < num_elements)
            output[out_base].data = pack_two_fp4_native(n0, n1);
        if (load_elem + 2 < num_elements)
            output[out_base + 1].data = pack_two_fp4_native(n2, n3);
    }

    // -------------------------------------------------------------------------
    // Phase 5: Lane 0 writes all 4 scale bytes (same write_scales<4> fast path).
    // -------------------------------------------------------------------------
    if (lane_id == 0)
        write_scales<4>(scales, sb, base_block, base_elem, num_elements,
                        scale_cols, n_col_blocks);
}

// =============================================================================
// v5: Vectorized stochastic kernel (unbiased rounding)
// =============================================================================

__global__ void quantize_native_stochastic_v5(
    const __nv_bfloat16* __restrict__ input,
    PackedFP4* __restrict__           output,
    E8M0Scale* __restrict__           scales,
    int64_t                           num_elements,
    unsigned long long                seed,
    int                               scale_cols,
    int                               n_col_blocks
) {
    const int tid           = threadIdx.x;
    const int warp_id       = tid >> 5;
    const int lane_id       = tid & 31;
    const int block_in_warp = lane_id / V5_LANES_PER_BLOCK;
    const int lane_in_block = lane_id % V5_LANES_PER_BLOCK;

    const int base_block = (blockIdx.x * WARPS_PER_CTA + warp_id) * V5_BLOCKS_PER_WARP;
    const int64_t base_elem = (int64_t)base_block * KERNEL_MXFP4_BLOCK_SIZE;

    if (base_elem >= num_elements) return;

    const int block_idx = base_block + block_in_warp;
    const int64_t load_elem = base_elem + block_in_warp * KERNEL_MXFP4_BLOCK_SIZE
                                        + lane_in_block * V5_ELEMS_PER_LANE;

    // Phase 1: Vectorized load.
    float v[V5_ELEMS_PER_LANE];
    if (load_elem + V5_ELEMS_PER_LANE - 1 < num_elements) {
        uint2 raw = *reinterpret_cast<const uint2*>(input + load_elem);
        const __nv_bfloat16* p = reinterpret_cast<const __nv_bfloat16*>(&raw);
        v[0] = __bfloat162float(p[0]);
        v[1] = __bfloat162float(p[1]);
        v[2] = __bfloat162float(p[2]);
        v[3] = __bfloat162float(p[3]);
    } else {
        #pragma unroll
        for (int e = 0; e < V5_ELEMS_PER_LANE; e++)
            v[e] = (load_elem + e < num_elements)
                   ? __bfloat162float(input[load_elem + e]) : 0.0f;
    }

    // Phase 2: Subgroup absmax reduce + broadcast.
    const unsigned sg_mask = 0xFFu << (block_in_warp * 8);
    float local_max = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])),
                            fmaxf(fabsf(v[2]), fabsf(v[3])));
    local_max = subgroupReduceMax8(local_max, sg_mask);
    local_max = __shfl_sync(sg_mask, local_max, block_in_warp * V5_LANES_PER_BLOCK);

    // Phase 3: Scale compute + collect.
    float   scale_val    = 1.0f;
    uint8_t scale_byte_v = E8M0_EXP_BIAS;
    if (lane_in_block == 0 && (int64_t)block_idx * KERNEL_MXFP4_BLOCK_SIZE < num_elements)
        scale_val = compute_scale_value(local_max, &scale_byte_v);
    scale_val = __shfl_sync(sg_mask, scale_val, block_in_warp * V5_LANES_PER_BLOCK);

    uint8_t sb[V5_BLOCKS_PER_WARP];
    sb[0] = (uint8_t)__shfl_sync(0xFFFFFFFF, (unsigned)scale_byte_v,  0);
    sb[1] = (uint8_t)__shfl_sync(0xFFFFFFFF, (unsigned)scale_byte_v,  8);
    sb[2] = (uint8_t)__shfl_sync(0xFFFFFFFF, (unsigned)scale_byte_v, 16);
    sb[3] = (uint8_t)__shfl_sync(0xFFFFFFFF, (unsigned)scale_byte_v, 24);

    // Phase 4: Stochastic noise, normalize, pack, write.
    if ((int64_t)block_idx * KERNEL_MXFP4_BLOCK_SIZE < num_elements) {
        float n[V5_ELEMS_PER_LANE];
        #pragma unroll
        for (int e = 0; e < V5_ELEMS_PER_LANE; e++) {
            n[e] = v[e] / scale_val;
            if (load_elem + e < num_elements) {
                float noise = (random_uniform01(seed, load_elem + e) - 0.5f) * 0.5f;
                n[e] += noise;
            }
        }

        const int64_t out_base = (int64_t)block_idx * (KERNEL_MXFP4_BLOCK_SIZE / 2)
                           + lane_in_block * (V5_ELEMS_PER_LANE / 2);
        if (load_elem < num_elements)
            output[out_base].data = pack_two_fp4_native(n[0], n[1]);
        if (load_elem + 2 < num_elements)
            output[out_base + 1].data = pack_two_fp4_native(n[2], n[3]);
    }

    // Phase 5: Scale write.
    if (lane_id == 0)
        write_scales<4>(scales, sb, base_block, base_elem, num_elements,
                        scale_cols, n_col_blocks);
}

// =============================================================================
// v6/v7: 128-bit loads — raise memory-level parallelism for B200
//
// v5 issues one 64-bit load per thread and then blocks on it (the absmax
// reduction depends on it), so bytes in flight = SMs * threads/SM * 8. On
// consumer Blackwell that saturates HBM; on B200, which has ~9x the bandwidth
// but only ~1.8x the SMs, it supplies roughly half of what Little's Law needs.
//
// Measured (scripts/bench_quantize_mlp.cu, 1879M elements):
//   B200        nearest  v5 1643 -> v6 2211 (1.35x) -> v7 2426 GB/s (1.48x)
//               stoch    v5 1296 -> v6 1598 (1.23x) -> v7 1674 GB/s (1.29x)
//   RTX 5090    nearest  all three at the copy ceiling (no spread)
//               stoch    v5  648 -> v6  788 (1.22x) -> v7  755 GB/s (1.16x)
//
// v6: 4 lanes/block, 8 blocks/warp, one uint4 (16 B) load, one 4-byte store.
//     32 registers on sm_100a, so full 2048-thread occupancy is retained.
// v7: v6 with ILP=2 — two independent uint4 loads issued before either is
//     consumed (32 B/thread in flight). Costs occupancy (48 regs), which wins
//     on B200 and loses on sm_120a; the dispatch picks per architecture.
// =============================================================================

constexpr int V6_LANES_PER_BLOCK = 4;
constexpr int V6_ELEMS_PER_LANE  = 8;   // BLOCK_SIZE / V6_LANES_PER_BLOCK
constexpr int V6_BLOCKS_PER_WARP = 8;   // WARP_SIZE / V6_LANES_PER_BLOCK

__device__ __forceinline__ float subgroupReduceMax4(float val, unsigned sg_mask) {
    #pragma unroll
    for (int offset = 2; offset > 0; offset >>= 1)
        val = fmaxf(val, __shfl_down_sync(sg_mask, val, offset));
    return val;
}

// Process one group of V6_BLOCKS_PER_WARP blocks. Shared by v6 and v7 so the
// two variants cannot drift in numerics.
template <bool STOCHASTIC>
__device__ __forceinline__ void quantize_group_v6(
    const __nv_bfloat16* __restrict__ input,
    PackedFP4* __restrict__           output,
    E8M0Scale* __restrict__           scales,
    int base_block, int lane_id, int block_in_warp, int lane_in_block,
    int64_t num_elements, unsigned long long seed, int scale_cols, int n_col_blocks
) {
    const int64_t base_elem = (int64_t)base_block * KERNEL_MXFP4_BLOCK_SIZE;
    const int block_idx = base_block + block_in_warp;
    const int64_t load_elem = base_elem + block_in_warp * KERNEL_MXFP4_BLOCK_SIZE
                                        + lane_in_block * V6_ELEMS_PER_LANE;

    // Phase 1: 128-bit load (8 BF16). load_elem*2 is always 16-byte aligned:
    // base_elem is a multiple of 256 elements and lane_in_block*8 BF16 = 16 B.
    float v[V6_ELEMS_PER_LANE];
    if (load_elem + V6_ELEMS_PER_LANE - 1 < num_elements) {
        uint4 raw = *reinterpret_cast<const uint4*>(input + load_elem);
        const __nv_bfloat16* p = reinterpret_cast<const __nv_bfloat16*>(&raw);
        #pragma unroll
        for (int e = 0; e < V6_ELEMS_PER_LANE; e++) v[e] = __bfloat162float(p[e]);
    } else {
        #pragma unroll
        for (int e = 0; e < V6_ELEMS_PER_LANE; e++)
            v[e] = (load_elem + e < num_elements)
                   ? __bfloat162float(input[load_elem + e]) : 0.0f;
    }

    // Phase 2: absmax within the 4-lane subgroup covering this block.
    const unsigned sg_mask = 0xFu << (block_in_warp * V6_LANES_PER_BLOCK);
    float local_max = 0.0f;
    #pragma unroll
    for (int e = 0; e < V6_ELEMS_PER_LANE; e++) local_max = fmaxf(local_max, fabsf(v[e]));
    local_max = subgroupReduceMax4(local_max, sg_mask);
    local_max = __shfl_sync(sg_mask, local_max, block_in_warp * V6_LANES_PER_BLOCK);

    // Phase 3: E8M0 scale, then collect the 8 group-base bytes at lane 0.
    float   scale_val    = 1.0f;
    uint8_t scale_byte_v = E8M0_EXP_BIAS;
    if (lane_in_block == 0 && (int64_t)block_idx * KERNEL_MXFP4_BLOCK_SIZE < num_elements)
        scale_val = compute_scale_value(local_max, &scale_byte_v);
    scale_val = __shfl_sync(sg_mask, scale_val, block_in_warp * V6_LANES_PER_BLOCK);

    uint8_t sb[V6_BLOCKS_PER_WARP];
    #pragma unroll
    for (int b = 0; b < V6_BLOCKS_PER_WARP; b++)
        sb[b] = (uint8_t)__shfl_sync(0xFFFFFFFF, (unsigned)scale_byte_v,
                                     b * V6_LANES_PER_BLOCK);

    // Phase 4: normalize, pack 8 elements into 4 bytes, single 32-bit store.
    if ((int64_t)block_idx * KERNEL_MXFP4_BLOCK_SIZE < num_elements) {
        float n[V6_ELEMS_PER_LANE];
        #pragma unroll
        for (int e = 0; e < V6_ELEMS_PER_LANE; e++) {
            n[e] = v[e] / scale_val;
            if (STOCHASTIC && load_elem + e < num_elements)
                n[e] += (random_uniform01(seed, load_elem + e) - 0.5f) * 0.5f;
        }

        const int64_t out_base = (int64_t)block_idx * (KERNEL_MXFP4_BLOCK_SIZE / 2)
                           + lane_in_block * (V6_ELEMS_PER_LANE / 2);
        if (load_elem + V6_ELEMS_PER_LANE - 1 < num_elements) {
            uint32_t packed = (uint32_t)pack_two_fp4_native(n[0], n[1])
                            | ((uint32_t)pack_two_fp4_native(n[2], n[3]) <<  8)
                            | ((uint32_t)pack_two_fp4_native(n[4], n[5]) << 16)
                            | ((uint32_t)pack_two_fp4_native(n[6], n[7]) << 24);
            *reinterpret_cast<uint32_t*>(&output[out_base]) = packed;
        } else {
            // Tail: write byte by byte so no out-of-range element is stored.
            #pragma unroll
            for (int e = 0; e < V6_ELEMS_PER_LANE; e += 2)
                if (load_elem + e < num_elements)
                    output[out_base + e / 2].data = pack_two_fp4_native(n[e], n[e + 1]);
        }
    }

    // Phase 5: lane 0 writes 8 scale bytes as two write_scales<4> fast paths.
    if (lane_id == 0) {
        write_scales<4>(scales, sb, base_block, base_elem, num_elements,
                        scale_cols, n_col_blocks);
        write_scales<4>(scales, sb + 4, base_block + 4,
                        base_elem + 4 * KERNEL_MXFP4_BLOCK_SIZE, num_elements,
                        scale_cols, n_col_blocks);
    }
}

template <bool STOCHASTIC>
__global__ void quantize_native_v6(
    const __nv_bfloat16* __restrict__ input,
    PackedFP4* __restrict__           output,
    E8M0Scale* __restrict__           scales,
    int64_t num_elements, unsigned long long seed, int scale_cols, int n_col_blocks
) {
    const int lane_id       = threadIdx.x & 31;
    const int warp_id       = threadIdx.x >> 5;
    const int block_in_warp = lane_id / V6_LANES_PER_BLOCK;
    const int lane_in_block = lane_id % V6_LANES_PER_BLOCK;

    const int base_block = (blockIdx.x * WARPS_PER_CTA + warp_id) * V6_BLOCKS_PER_WARP;
    if ((int64_t)base_block * KERNEL_MXFP4_BLOCK_SIZE >= num_elements) return;

    quantize_group_v6<STOCHASTIC>(input, output, scales, base_block, lane_id,
                                  block_in_warp, lane_in_block, num_elements,
                                  seed, scale_cols, n_col_blocks);
}

template <bool STOCHASTIC>
__global__ void quantize_native_v7(
    const __nv_bfloat16* __restrict__ input,
    PackedFP4* __restrict__           output,
    E8M0Scale* __restrict__           scales,
    int64_t num_elements, unsigned long long seed, int scale_cols, int n_col_blocks
) {
    constexpr int ILP = 2;
    const int lane_id       = threadIdx.x & 31;
    const int warp_id       = threadIdx.x >> 5;
    const int block_in_warp = lane_id / V6_LANES_PER_BLOCK;
    const int lane_in_block = lane_id % V6_LANES_PER_BLOCK;

    const int warp_base = (blockIdx.x * WARPS_PER_CTA + warp_id)
                        * V6_BLOCKS_PER_WARP * ILP;
    if (warp_base * KERNEL_MXFP4_BLOCK_SIZE >= num_elements) return;

    // Both groups are independent; ptxas hoists the two uint4 loads ahead of
    // the first reduction, which is the point of this variant.
    #pragma unroll
    for (int i = 0; i < ILP; i++) {
        const int base_block = warp_base + i * V6_BLOCKS_PER_WARP;
        if ((int64_t)base_block * KERNEL_MXFP4_BLOCK_SIZE >= num_elements) break;
        quantize_group_v6<STOCHASTIC>(input, output, scales, base_block, lane_id,
                                      block_in_warp, lane_in_block, num_elements,
                                      seed, scale_cols, n_col_blocks);
    }
}

// =============================================================================
// v4: Software-pipelined template (BPW=1,2 split-K fallback for small tensors)
// =============================================================================

template <int BPW>
__global__ void quantize_native_deterministic_v4(
    const __nv_bfloat16* __restrict__ input,
    PackedFP4* __restrict__           output,
    E8M0Scale* __restrict__           scales,
    int64_t                           num_elements,
    int                               scale_cols,
    int                               n_col_blocks
) {
    const int tid        = threadIdx.x;
    const int warp_id    = tid >> 5;
    const int lane_id    = tid & 31;

    const int base_block = (blockIdx.x * WARPS_PER_CTA + warp_id) * BPW;
    const int64_t base_elem = (int64_t)base_block * KERNEL_MXFP4_BLOCK_SIZE;

    if (base_elem >= num_elements) return;

    float vals[BPW];
    #pragma unroll
    for (int b = 0; b < BPW; b++) {
        const int64_t elem = base_elem + b * KERNEL_MXFP4_BLOCK_SIZE + lane_id;
        vals[b] = (elem < num_elements) ? __bfloat162float(input[elem]) : 0.0f;
    }

    float max_abs[BPW];
    #pragma unroll
    for (int b = 0; b < BPW; b++)
        max_abs[b] = warpReduceMax(fabsf(vals[b]));

    float   block_scale[BPW];
    uint8_t scale_byte [BPW];
    #pragma unroll
    for (int b = 0; b < BPW; b++) {
        block_scale[b] = 1.0f;
        scale_byte [b] = E8M0_EXP_BIAS;
        const int64_t blk_start = base_elem + b * KERNEL_MXFP4_BLOCK_SIZE;
        if (blk_start < num_elements) {
            if (lane_id == 0)
                block_scale[b] = compute_scale_value(max_abs[b], &scale_byte[b]);
            block_scale[b] = __shfl_sync(0xffffffff, block_scale[b], 0);
        }
    }

    #pragma unroll
    for (int b = 0; b < BPW; b++) {
        const int64_t blk_start = base_elem + b * KERNEL_MXFP4_BLOCK_SIZE;
        const int my_elem   = blk_start + lane_id;

        if (blk_start >= num_elements) break;

        float normalized      = vals[b] / block_scale[b];
        float normalized_next = __shfl_down_sync(0xffffffff, normalized, 1);

        if (my_elem < num_elements && (lane_id & 1) == 0)
            output[blk_start / 2 + lane_id / 2].data =
                pack_two_fp4_native(normalized, normalized_next);
    }

    if (lane_id == 0)
        write_scales<BPW>(scales, scale_byte, base_block, base_elem, num_elements,
                          scale_cols, n_col_blocks);
}

template <int BPW>
__global__ void quantize_native_stochastic_v4(
    const __nv_bfloat16* __restrict__ input,
    PackedFP4* __restrict__           output,
    E8M0Scale* __restrict__           scales,
    int64_t                           num_elements,
    unsigned long long                seed,
    int                               scale_cols,
    int                               n_col_blocks
) {
    const int tid        = threadIdx.x;
    const int warp_id    = tid >> 5;
    const int lane_id    = tid & 31;

    const int base_block = (blockIdx.x * WARPS_PER_CTA + warp_id) * BPW;
    const int64_t base_elem = (int64_t)base_block * KERNEL_MXFP4_BLOCK_SIZE;

    if (base_elem >= num_elements) return;

    float vals[BPW];
    #pragma unroll
    for (int b = 0; b < BPW; b++) {
        const int64_t elem = base_elem + b * KERNEL_MXFP4_BLOCK_SIZE + lane_id;
        vals[b] = (elem < num_elements) ? __bfloat162float(input[elem]) : 0.0f;
    }

    float max_abs[BPW];
    #pragma unroll
    for (int b = 0; b < BPW; b++)
        max_abs[b] = warpReduceMax(fabsf(vals[b]));

    float   block_scale[BPW];
    uint8_t scale_byte [BPW];
    #pragma unroll
    for (int b = 0; b < BPW; b++) {
        block_scale[b] = 1.0f;
        scale_byte [b] = E8M0_EXP_BIAS;
        const int64_t blk_start = base_elem + b * KERNEL_MXFP4_BLOCK_SIZE;
        if (blk_start < num_elements) {
            if (lane_id == 0)
                block_scale[b] = compute_scale_value(max_abs[b], &scale_byte[b]);
            block_scale[b] = __shfl_sync(0xffffffff, block_scale[b], 0);
        }
    }

    #pragma unroll
    for (int b = 0; b < BPW; b++) {
        const int64_t blk_start = base_elem + b * KERNEL_MXFP4_BLOCK_SIZE;
        const int my_elem   = blk_start + lane_id;

        if (blk_start >= num_elements) break;

        float normalized = vals[b] / block_scale[b];
        if (my_elem < num_elements) {
            float noise = (random_uniform01(seed, my_elem) - 0.5f) * 0.5f;
            normalized += noise;
        }

        float normalized_next = __shfl_down_sync(0xffffffff, normalized, 1);

        if (my_elem < num_elements && (lane_id & 1) == 0)
            output[blk_start / 2 + lane_id / 2].data =
                pack_two_fp4_native(normalized, normalized_next);
    }

    if (lane_id == 0)
        write_scales<BPW>(scales, scale_byte, base_block, base_elem, num_elements,
                          scale_cols, n_col_blocks);
}

// Explicit v4 instantiations for BPW=1,2 (BPW=4 handled by v5).
template __global__ void quantize_native_deterministic_v4<2>(
    const __nv_bfloat16*, PackedFP4*, E8M0Scale*, int64_t, int, int);
template __global__ void quantize_native_deterministic_v4<1>(
    const __nv_bfloat16*, PackedFP4*, E8M0Scale*, int64_t, int, int);

template __global__ void quantize_native_stochastic_v4<2>(
    const __nv_bfloat16*, PackedFP4*, E8M0Scale*, int64_t, unsigned long long, int, int);
template __global__ void quantize_native_stochastic_v4<1>(
    const __nv_bfloat16*, PackedFP4*, E8M0Scale*, int64_t, unsigned long long, int, int);

} // namespace

// =============================================================================
// C++ API
// =============================================================================

void quantize_native_fp4_cuda(
    const void*        input,
    void*              output,
    void*              scales,
    int64_t            num_elements,
    bool               stochastic,
    unsigned long long seed,
    uintptr_t          stream_ptr,
    int                scale_cols,
    int                n_col_blocks
) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);

    // Query SM count for split-K dispatch (~zero cost, cached by CUDA runtime).
    int device;
    cudaGetDevice(&device);
    int num_sms = 132;
    cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, device);

    // Compute capability decides between v7 and v6 for large tensors.
    // sm_100 (B200): v7's extra bytes in flight beat its occupancy loss.
    // sm_120 (RTX 5090 etc.): already bandwidth-saturated, so v7's 48-register
    // footprint is a net loss and v6 is the better pick.
    int cc_major = 0;
    cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, device);
    const bool prefer_v7 = (cc_major == 10);

    const int64_t num_mxfp4_blocks = (num_elements + KERNEL_MXFP4_BLOCK_SIZE - 1) / KERNEL_MXFP4_BLOCK_SIZE;
    const int cta_target = num_sms * 2;  // aim for >= 2 full waves

    // Grid size for each kernel variant.
    // v5 (vectorized): same throughput as BPW=4 (4 blocks/warp), larger grid.
    auto grid = [&](int bpw) {
        return (int)((num_mxfp4_blocks + WARPS_PER_CTA * bpw - 1) / (WARPS_PER_CTA * bpw));
    };

    auto* inp = reinterpret_cast<const __nv_bfloat16*>(input);
    auto* out = reinterpret_cast<PackedFP4*>(output);
    auto* scl = reinterpret_cast<E8M0Scale*>(scales);

    // v7 covers 16 blocks/warp, v6 covers 8. Both need enough CTAs to fill the
    // GPU; below that the narrower variants give better SM utilization.
    if (prefer_v7 && grid(16) >= cta_target) {
        if (stochastic)
            quantize_native_v7<true><<<grid(16), THREADS_PER_CTA, 0, stream>>>(
                inp, out, scl, num_elements, seed, scale_cols, n_col_blocks);
        else
            quantize_native_v7<false><<<grid(16), THREADS_PER_CTA, 0, stream>>>(
                inp, out, scl, num_elements, seed, scale_cols, n_col_blocks);
    } else if (grid(8) >= cta_target) {
        if (stochastic)
            quantize_native_v6<true><<<grid(8), THREADS_PER_CTA, 0, stream>>>(
                inp, out, scl, num_elements, seed, scale_cols, n_col_blocks);
        else
            quantize_native_v6<false><<<grid(8), THREADS_PER_CTA, 0, stream>>>(
                inp, out, scl, num_elements, seed, scale_cols, n_col_blocks);
    } else if (grid(4) >= cta_target) {
        // Large tensor: use v5 (vectorized 64-bit loads, BPW=4 in parallel).
        if (stochastic)
            quantize_native_stochastic_v5<<<grid(4), THREADS_PER_CTA, 0, stream>>>(
                inp, out, scl, num_elements, seed, scale_cols, n_col_blocks);
        else
            quantize_native_deterministic_v5<<<grid(4), THREADS_PER_CTA, 0, stream>>>(
                inp, out, scl, num_elements, scale_cols, n_col_blocks);
    } else if (grid(2) >= cta_target) {
        // Medium tensor: v4 BPW=2 (split-K, more CTAs, sequential scalar loads).
        if (stochastic)
            quantize_native_stochastic_v4<2><<<grid(2), THREADS_PER_CTA, 0, stream>>>(
                inp, out, scl, num_elements, seed, scale_cols, n_col_blocks);
        else
            quantize_native_deterministic_v4<2><<<grid(2), THREADS_PER_CTA, 0, stream>>>(
                inp, out, scl, num_elements, scale_cols, n_col_blocks);
    } else {
        // Small tensor: v4 BPW=1 (maximum CTAs, best SM utilization).
        if (stochastic)
            quantize_native_stochastic_v4<1><<<grid(1), THREADS_PER_CTA, 0, stream>>>(
                inp, out, scl, num_elements, seed, scale_cols, n_col_blocks);
        else
            quantize_native_deterministic_v4<1><<<grid(1), THREADS_PER_CTA, 0, stream>>>(
                inp, out, scl, num_elements, scale_cols, n_col_blocks);
    }

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        throw std::runtime_error(
            std::string("CUDA error in quantize_native_fp4_cuda: ") + cudaGetErrorString(err));
    }
}
