// Copyright (c) 2026 Moiz Yousufi
// SPDX-License-Identifier: Apache-2.0
//
// Standalone A/B benchmark: memory-level parallelism in the MXFP4 quantize kernel.
//
// Hypothesis under test
// ---------------------
// The v5 kernel in quantize_native_fp4.cu issues ONE 64-bit (uint2) load per
// thread and then immediately blocks on it (the absmax reduction depends on it).
// Bytes in flight per GPU therefore equal:
//
//     SMs * max_threads_per_SM * 8 bytes
//
// Little's Law says saturating HBM needs  bandwidth * latency  bytes in flight:
//
//     RTX 5090 laptop:  ~0.77 TB/s * ~700ns  =>  ~0.5 MB needed
//                       82 SMs  * 1536 * 8B  =    1.0 MB supplied   (2x  -- saturated)
//     B200:             ~7 TB/s   * ~700ns   =>  ~4.9 MB needed
//                       148 SMs * 2048 * 8B  =    2.4 MB supplied   (0.5x -- predicted starved)
//
// Prediction: the identical kernel saturates consumer Blackwell but is latency-
// starved on B200, which has ~9x the bandwidth but only ~1.8x the SMs. Measured
// on RTX 5090 laptop: nearest is already at 104% of the copy ceiling for all
// three variants (nothing to gain -- consumer Blackwell cannot reveal this), but
// stochastic goes 648 -> 788 GB/s (1.22x) from v5 to v6. Run on B200 to test
// whether the wider-load variants open up a much larger gap there.
//
//   v5  (baseline, verbatim from quantize_native_fp4.cu)
//        uint2 load  =  8 B/thread in flight, 2 x 1-byte stores
//   v6   uint4 load  = 16 B/thread in flight, 1 x 4-byte store
//   v7   2x uint4    = 32 B/thread in flight, 2 x 4-byte stores (ILP=2)
//
// Build & run (same command on both machines):
//   nvcc -O3 --use_fast_math -std=c++17 -arch=sm_120a \
//        -DCUDA_PTX_FP4FP6_CVT_ENABLED scripts/bench_quantize_mlp.cu -o bench_mlp
//   nvcc -O3 --use_fast_math -std=c++17 -arch=sm_100a \
//        -DCUDA_PTX_FP4FP6_CVT_ENABLED scripts/bench_quantize_mlp.cu -o bench_mlp   # B200
//   ./bench_mlp
//
// Correctness: v6/v7 are checked bit-exact against v5 for both rounding modes
// before any timing is reported.

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <vector>
#include <algorithm>
#include <cmath>

#define E8M0_EXP_BIAS  127
#define FP4_MAX_NORMAL 3.0f

#define CUDA_CHECK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); \
    exit(1); } } while (0)

namespace {

constexpr int BLOCK_SIZE      = 32;
constexpr int WARPS_PER_CTA   = 8;
constexpr int THREADS_PER_CTA = WARPS_PER_CTA * 32;   // 256

// ---------------------------------------------------------------------------
// Shared helpers (identical to quantize_native_fp4.cu)
// ---------------------------------------------------------------------------

__device__ __forceinline__ float subgroupReduceMax(float val, unsigned mask, int width) {
    for (int offset = width / 2; offset > 0; offset >>= 1)
        val = fmaxf(val, __shfl_down_sync(mask, val, offset));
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

__device__ __forceinline__ float compute_scale_value(float max_abs, uint8_t* exp_out) {
    if (max_abs == 0.0f || !isfinite(max_abs)) {
        *exp_out = E8M0_EXP_BIAS;
        return 1.0f;
    }
    int exp = static_cast<int>(floorf(log2f(max_abs)));
    if ((max_abs / exp2f(static_cast<float>(exp))) > FP4_MAX_NORMAL) exp++;
    *exp_out = static_cast<uint8_t>(exp + E8M0_EXP_BIAS);
    return exp2f(static_cast<float>(exp));
}

// Write 4 scale bytes in TMEM swizzle layout (matches write_scales<4> fast path).
__device__ __forceinline__ void write_scales4(
    uint8_t* __restrict__ scales, const uint8_t* sb,
    int base_block, int scale_cols, int n_col_blocks
) {
    const int c0 = base_block % scale_cols;
    if (scale_cols >= 4 && (c0 % 4) == 0) {
        const int r         = base_block / scale_cols;
        const int block_out = (r / 128) * n_col_blocks + (c0 / 4);
        const int within    = (r % 32) * 16 + ((r % 128) / 32) * 4;
        uint32_t packed = (uint32_t)sb[0] | ((uint32_t)sb[1] << 8)
                        | ((uint32_t)sb[2] << 16) | ((uint32_t)sb[3] << 24);
        *reinterpret_cast<uint32_t*>(scales + block_out * 512 + within) = packed;
        return;
    }
    for (int b = 0; b < 4; b++) {
        const int bi        = base_block + b;
        const int r         = bi / scale_cols;
        const int c         = bi % scale_cols;
        const int block_out = (r / 128) * n_col_blocks + (c / 4);
        const int within    = (r % 32) * 16 + ((r % 128) / 32) * 4 + (c % 4);
        scales[block_out * 512 + within] = sb[b];
    }
}

// ===========================================================================
// v5 baseline: 8 lanes/block, 4 blocks/warp, uint2 (8 B) load, 2 x 1 B stores
// ===========================================================================

template <bool STOCHASTIC>
__global__ void quantize_v5(
    const __nv_bfloat16* __restrict__ input,
    uint8_t* __restrict__             output,
    uint8_t* __restrict__             scales,
    int num_elements, unsigned long long seed, int scale_cols, int n_col_blocks
) {
    constexpr int LANES_PER_BLOCK = 8;
    constexpr int ELEMS_PER_LANE  = 4;
    constexpr int BLOCKS_PER_WARP = 4;

    const int lane_id       = threadIdx.x & 31;
    const int warp_id       = threadIdx.x >> 5;
    const int block_in_warp = lane_id / LANES_PER_BLOCK;
    const int lane_in_block = lane_id % LANES_PER_BLOCK;

    const int base_block = (blockIdx.x * WARPS_PER_CTA + warp_id) * BLOCKS_PER_WARP;
    const int base_elem  = base_block * BLOCK_SIZE;
    if (base_elem >= num_elements) return;

    const int block_idx = base_block + block_in_warp;
    const int load_elem = base_elem + block_in_warp * BLOCK_SIZE + lane_in_block * ELEMS_PER_LANE;

    float v[ELEMS_PER_LANE];
    uint2 raw = *reinterpret_cast<const uint2*>(input + load_elem);
    const __nv_bfloat16* p = reinterpret_cast<const __nv_bfloat16*>(&raw);
    #pragma unroll
    for (int e = 0; e < ELEMS_PER_LANE; e++) v[e] = __bfloat162float(p[e]);

    const unsigned sg_mask = 0xFFu << (block_in_warp * LANES_PER_BLOCK);
    float local_max = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    local_max = subgroupReduceMax(local_max, sg_mask, LANES_PER_BLOCK);
    local_max = __shfl_sync(sg_mask, local_max, block_in_warp * LANES_PER_BLOCK);

    float   scale_val    = 1.0f;
    uint8_t scale_byte_v = E8M0_EXP_BIAS;
    if (lane_in_block == 0) scale_val = compute_scale_value(local_max, &scale_byte_v);
    scale_val = __shfl_sync(sg_mask, scale_val, block_in_warp * LANES_PER_BLOCK);

    uint8_t sb[BLOCKS_PER_WARP];
    #pragma unroll
    for (int b = 0; b < BLOCKS_PER_WARP; b++)
        sb[b] = (uint8_t)__shfl_sync(0xFFFFFFFF, (unsigned)scale_byte_v, b * LANES_PER_BLOCK);

    float n[ELEMS_PER_LANE];
    #pragma unroll
    for (int e = 0; e < ELEMS_PER_LANE; e++) {
        n[e] = v[e] / scale_val;
        if (STOCHASTIC) n[e] += (random_uniform01(seed, load_elem + e) - 0.5f) * 0.5f;
    }

    const int out_base = block_idx * (BLOCK_SIZE / 2) + lane_in_block * (ELEMS_PER_LANE / 2);
    output[out_base]     = pack_two_fp4_native(n[0], n[1]);
    output[out_base + 1] = pack_two_fp4_native(n[2], n[3]);

    if (lane_id == 0) write_scales4(scales, sb, base_block, scale_cols, n_col_blocks);
}

// ===========================================================================
// v6: 4 lanes/block, 8 blocks/warp, uint4 (16 B) load, 1 x 4 B store
// ===========================================================================

template <bool STOCHASTIC>
__global__ void quantize_v6(
    const __nv_bfloat16* __restrict__ input,
    uint8_t* __restrict__             output,
    uint8_t* __restrict__             scales,
    int num_elements, unsigned long long seed, int scale_cols, int n_col_blocks
) {
    constexpr int LANES_PER_BLOCK = 4;
    constexpr int ELEMS_PER_LANE  = 8;
    constexpr int BLOCKS_PER_WARP = 8;

    const int lane_id       = threadIdx.x & 31;
    const int warp_id       = threadIdx.x >> 5;
    const int block_in_warp = lane_id / LANES_PER_BLOCK;    // 0..7
    const int lane_in_block = lane_id % LANES_PER_BLOCK;    // 0..3

    const int base_block = (blockIdx.x * WARPS_PER_CTA + warp_id) * BLOCKS_PER_WARP;
    const int base_elem  = base_block * BLOCK_SIZE;
    if (base_elem >= num_elements) return;

    const int block_idx = base_block + block_in_warp;
    const int load_elem = base_elem + block_in_warp * BLOCK_SIZE + lane_in_block * ELEMS_PER_LANE;

    // 128-bit load: 8 BF16 per lane, 16 B in flight per thread.
    float v[ELEMS_PER_LANE];
    uint4 raw = *reinterpret_cast<const uint4*>(input + load_elem);
    const __nv_bfloat16* p = reinterpret_cast<const __nv_bfloat16*>(&raw);
    #pragma unroll
    for (int e = 0; e < ELEMS_PER_LANE; e++) v[e] = __bfloat162float(p[e]);

    const unsigned sg_mask = 0xFu << (block_in_warp * LANES_PER_BLOCK);
    float local_max = 0.0f;
    #pragma unroll
    for (int e = 0; e < ELEMS_PER_LANE; e++) local_max = fmaxf(local_max, fabsf(v[e]));
    local_max = subgroupReduceMax(local_max, sg_mask, LANES_PER_BLOCK);
    local_max = __shfl_sync(sg_mask, local_max, block_in_warp * LANES_PER_BLOCK);

    float   scale_val    = 1.0f;
    uint8_t scale_byte_v = E8M0_EXP_BIAS;
    if (lane_in_block == 0) scale_val = compute_scale_value(local_max, &scale_byte_v);
    scale_val = __shfl_sync(sg_mask, scale_val, block_in_warp * LANES_PER_BLOCK);

    uint8_t sb[BLOCKS_PER_WARP];
    #pragma unroll
    for (int b = 0; b < BLOCKS_PER_WARP; b++)
        sb[b] = (uint8_t)__shfl_sync(0xFFFFFFFF, (unsigned)scale_byte_v, b * LANES_PER_BLOCK);

    float n[ELEMS_PER_LANE];
    #pragma unroll
    for (int e = 0; e < ELEMS_PER_LANE; e++) {
        n[e] = v[e] / scale_val;
        if (STOCHASTIC) n[e] += (random_uniform01(seed, load_elem + e) - 0.5f) * 0.5f;
    }

    // 4 packed bytes -> single 32-bit store (v5 issued two 1-byte stores).
    uint32_t packed = (uint32_t)pack_two_fp4_native(n[0], n[1])
                    | ((uint32_t)pack_two_fp4_native(n[2], n[3]) <<  8)
                    | ((uint32_t)pack_two_fp4_native(n[4], n[5]) << 16)
                    | ((uint32_t)pack_two_fp4_native(n[6], n[7]) << 24);
    const int out_base = block_idx * (BLOCK_SIZE / 2) + lane_in_block * (ELEMS_PER_LANE / 2);
    *reinterpret_cast<uint32_t*>(output + out_base) = packed;

    if (lane_id == 0) {
        write_scales4(scales, sb,     base_block,     scale_cols, n_col_blocks);
        write_scales4(scales, sb + 4, base_block + 4, scale_cols, n_col_blocks);
    }
}

// ===========================================================================
// v7: v6 with ILP=2 -- two independent uint4 loads issued before either is
//     consumed, giving 32 B/thread in flight.
// ===========================================================================

template <bool STOCHASTIC>
__global__ void quantize_v7(
    const __nv_bfloat16* __restrict__ input,
    uint8_t* __restrict__             output,
    uint8_t* __restrict__             scales,
    int num_elements, unsigned long long seed, int scale_cols, int n_col_blocks
) {
    constexpr int LANES_PER_BLOCK = 4;
    constexpr int ELEMS_PER_LANE  = 8;
    constexpr int BLOCKS_PER_WARP = 8;
    constexpr int ILP             = 2;

    const int lane_id       = threadIdx.x & 31;
    const int warp_id       = threadIdx.x >> 5;
    const int block_in_warp = lane_id / LANES_PER_BLOCK;
    const int lane_in_block = lane_id % LANES_PER_BLOCK;

    const int warp_base = (blockIdx.x * WARPS_PER_CTA + warp_id) * BLOCKS_PER_WARP * ILP;
    if (warp_base * BLOCK_SIZE >= num_elements) return;

    int base_block[ILP], load_elem[ILP];
    #pragma unroll
    for (int i = 0; i < ILP; i++) {
        base_block[i] = warp_base + i * BLOCKS_PER_WARP;
        load_elem[i]  = base_block[i] * BLOCK_SIZE + block_in_warp * BLOCK_SIZE
                      + lane_in_block * ELEMS_PER_LANE;
    }

    // Both loads issued back-to-back -- neither result is used until after the
    // second is in flight, so the memory pipeline holds 32 B/thread.
    uint4 raw[ILP];
    #pragma unroll
    for (int i = 0; i < ILP; i++)
        raw[i] = *reinterpret_cast<const uint4*>(input + load_elem[i]);

    float v[ILP][ELEMS_PER_LANE];
    #pragma unroll
    for (int i = 0; i < ILP; i++) {
        const __nv_bfloat16* p = reinterpret_cast<const __nv_bfloat16*>(&raw[i]);
        #pragma unroll
        for (int e = 0; e < ELEMS_PER_LANE; e++) v[i][e] = __bfloat162float(p[e]);
    }

    const unsigned sg_mask = 0xFu << (block_in_warp * LANES_PER_BLOCK);

    #pragma unroll
    for (int i = 0; i < ILP; i++) {
        float local_max = 0.0f;
        #pragma unroll
        for (int e = 0; e < ELEMS_PER_LANE; e++) local_max = fmaxf(local_max, fabsf(v[i][e]));
        local_max = subgroupReduceMax(local_max, sg_mask, LANES_PER_BLOCK);
        local_max = __shfl_sync(sg_mask, local_max, block_in_warp * LANES_PER_BLOCK);

        float   scale_val    = 1.0f;
        uint8_t scale_byte_v = E8M0_EXP_BIAS;
        if (lane_in_block == 0) scale_val = compute_scale_value(local_max, &scale_byte_v);
        scale_val = __shfl_sync(sg_mask, scale_val, block_in_warp * LANES_PER_BLOCK);

        uint8_t sb[BLOCKS_PER_WARP];
        #pragma unroll
        for (int b = 0; b < BLOCKS_PER_WARP; b++)
            sb[b] = (uint8_t)__shfl_sync(0xFFFFFFFF, (unsigned)scale_byte_v, b * LANES_PER_BLOCK);

        float n[ELEMS_PER_LANE];
        #pragma unroll
        for (int e = 0; e < ELEMS_PER_LANE; e++) {
            n[e] = v[i][e] / scale_val;
            if (STOCHASTIC) n[e] += (random_uniform01(seed, load_elem[i] + e) - 0.5f) * 0.5f;
        }

        uint32_t packed = (uint32_t)pack_two_fp4_native(n[0], n[1])
                        | ((uint32_t)pack_two_fp4_native(n[2], n[3]) <<  8)
                        | ((uint32_t)pack_two_fp4_native(n[4], n[5]) << 16)
                        | ((uint32_t)pack_two_fp4_native(n[6], n[7]) << 24);
        const int blk      = base_block[i] + block_in_warp;
        const int out_base = blk * (BLOCK_SIZE / 2) + lane_in_block * (ELEMS_PER_LANE / 2);
        *reinterpret_cast<uint32_t*>(output + out_base) = packed;

        if (lane_id == 0) {
            write_scales4(scales, sb,     base_block[i],     scale_cols, n_col_blocks);
            write_scales4(scales, sb + 4, base_block[i] + 4, scale_cols, n_col_blocks);
        }
    }
}

// Pure streaming copy: empirical bandwidth ceiling for this GPU.
__global__ void copy_kernel(const uint4* __restrict__ in, uint4* __restrict__ out, size_t n) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (; i < n; i += stride) out[i] = in[i];
}

} // namespace

// ---------------------------------------------------------------------------

struct Result { float ms; double gbs; };

template <typename F>
Result time_kernel(F launch, double bytes, int iters = 30, int warmup = 10) {
    cudaEvent_t a, b;
    CUDA_CHECK(cudaEventCreate(&a));
    CUDA_CHECK(cudaEventCreate(&b));
    for (int i = 0; i < warmup; i++) launch();
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaEventRecord(a));
    for (int i = 0; i < iters; i++) launch();
    CUDA_CHECK(cudaEventRecord(b));
    CUDA_CHECK(cudaEventSynchronize(b));
    float ms = 0;
    CUDA_CHECK(cudaEventElapsedTime(&ms, a, b));
    ms /= iters;
    CUDA_CHECK(cudaEventDestroy(a));
    CUDA_CHECK(cudaEventDestroy(b));
    return {ms, bytes / (ms * 1e-3) / 1e9};
}

int main() {
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));

    const int sms = prop.multiProcessorCount;
    const int max_thr_sm = prop.maxThreadsPerMultiProcessor;
    printf("GPU: %s  sm_%d%d  SMs=%d  maxThreads/SM=%d  mem=%.0f GB\n",
           prop.name, prop.major, prop.minor, sms, max_thr_sm,
           prop.totalGlobalMem / 1e9);
    // memoryClockRate was removed from cudaDeviceProp in CUDA 13; use the attribute API.
    int mem_clk_khz = 0, bus_bits = 0;
    cudaDeviceGetAttribute(&mem_clk_khz, cudaDevAttrMemoryClockRate, dev);
    cudaDeviceGetAttribute(&bus_bits, cudaDevAttrGlobalMemoryBusWidth, dev);
    printf("Theoretical HBM: %.0f GB/s (%d-bit @ %.2f GHz)\n\n",
           2.0 * (double)mem_clk_khz * 1e3 * (bus_bits / 8.0) / 1e9,
           bus_bits, mem_clk_khz / 1e6);

    // 70B FFN grad tensor: [65536, 28672]
    const long long M = 65536, K = 28672;
    long long nelem = M * K;

    size_t free_b, total_b;
    CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
    // input(2B) + output(0.5B) + scales(~1B/32) + copy-ceiling buffers
    while (nelem > 0 && (size_t)(nelem * 2.6) > free_b * 0.55) nelem /= 2;
    printf("Tensor: %lld elements (%.2f GB BF16)  [scaled to fit memory]\n\n",
           nelem, nelem * 2 / 1e9);

    const int scale_cols   = (int)(K / BLOCK_SIZE);
    const int n_col_blocks = (scale_cols + 3) / 4;
    const long long nblocks = nelem / BLOCK_SIZE;
    const long long n_row_blocks = (nblocks / scale_cols + 127) / 128;
    const size_t scales_bytes = (size_t)n_row_blocks * n_col_blocks * 512;

    __nv_bfloat16* d_in;
    uint8_t *d_out, *d_scales, *d_out_ref, *d_scales_ref;
    CUDA_CHECK(cudaMalloc(&d_in,  nelem * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_out, nelem / 2));
    CUDA_CHECK(cudaMalloc(&d_out_ref, nelem / 2));
    CUDA_CHECK(cudaMalloc(&d_scales, scales_bytes));
    CUDA_CHECK(cudaMalloc(&d_scales_ref, scales_bytes));

    // Fill with a deterministic pseudo-random pattern (host side, chunked).
    {
        const size_t chunk = 16u << 20;
        std::vector<__nv_bfloat16> h(chunk);
        uint32_t s = 12345;
        for (long long off = 0; off < nelem; off += chunk) {
            size_t nc = (size_t)std::min<long long>(chunk, nelem - off);
            for (size_t i = 0; i < nc; i++) {
                s = s * 1664525u + 1013904223u;
                float f = ((float)(s >> 8) * (1.0f / 16777216.0f) - 0.5f) * 4.0f;
                h[i] = __float2bfloat16(f);
            }
            CUDA_CHECK(cudaMemcpy(d_in + off, h.data(), nc * sizeof(__nv_bfloat16),
                                  cudaMemcpyHostToDevice));
        }
    }

    // Bytes actually moved: read BF16 + write FP4 + write scales.
    const double qbytes = (double)nelem * 2 + (double)nelem / 2 + (double)nelem / 32;

    // --- Empirical ceiling ---
    double ceiling_gbs = 0;
    {
        size_t n4 = (nelem * 2) / 16;
        Result r = time_kernel([&]{
            copy_kernel<<<sms * 32, 256>>>((const uint4*)d_in, (uint4*)d_out_ref, n4);
        }, (double)n4 * 16 * 2, 20, 5);
        CUDA_CHECK(cudaGetLastError());
        ceiling_gbs = r.gbs;
        printf("Empirical copy ceiling (read+write): %.0f GB/s\n\n", ceiling_gbs);
    }

    const int grid_v5 = (int)((nblocks + WARPS_PER_CTA * 4 - 1) / (WARPS_PER_CTA * 4));
    const int grid_v6 = (int)((nblocks + WARPS_PER_CTA * 8 - 1) / (WARPS_PER_CTA * 8));
    const int grid_v7 = (int)((nblocks + WARPS_PER_CTA * 16 - 1) / (WARPS_PER_CTA * 16));
    const unsigned long long SEED = 7777;

    struct Variant {
        const char* name;
        int   grid;
        int   bytes_in_flight;
        void (*launch)(int, const __nv_bfloat16*, uint8_t*, uint8_t*, int,
                       unsigned long long, int, int, bool);
    };

    auto launch_v5 = [](int g, const __nv_bfloat16* in, uint8_t* o, uint8_t* s, int n,
                        unsigned long long sd, int sc, int ncb, bool st) {
        if (st) quantize_v5<true><<<g, THREADS_PER_CTA>>>(in, o, s, n, sd, sc, ncb);
        else    quantize_v5<false><<<g, THREADS_PER_CTA>>>(in, o, s, n, sd, sc, ncb);
    };
    auto launch_v6 = [](int g, const __nv_bfloat16* in, uint8_t* o, uint8_t* s, int n,
                        unsigned long long sd, int sc, int ncb, bool st) {
        if (st) quantize_v6<true><<<g, THREADS_PER_CTA>>>(in, o, s, n, sd, sc, ncb);
        else    quantize_v6<false><<<g, THREADS_PER_CTA>>>(in, o, s, n, sd, sc, ncb);
    };
    auto launch_v7 = [](int g, const __nv_bfloat16* in, uint8_t* o, uint8_t* s, int n,
                        unsigned long long sd, int sc, int ncb, bool st) {
        if (st) quantize_v7<true><<<g, THREADS_PER_CTA>>>(in, o, s, n, sd, sc, ncb);
        else    quantize_v7<false><<<g, THREADS_PER_CTA>>>(in, o, s, n, sd, sc, ncb);
    };

    Variant vars[] = {
        {"v5 (current: uint2, 2x1B st)", grid_v5,  8, launch_v5},
        {"v6 (uint4, 1x4B st)",          grid_v6, 16, launch_v6},
        {"v7 (2x uint4 ILP=2)",          grid_v7, 32, launch_v7},
    };

    // ---------------- Correctness: v6/v7 must match v5 bit-exactly ----------
    printf("Correctness vs v5 (bit-exact over %lld elements):\n", nelem);
    std::vector<uint8_t> ref(nelem / 2), got(nelem / 2);
    std::vector<uint8_t> refs(scales_bytes), gots(scales_bytes);
    bool all_ok = true;
    for (int mode = 0; mode < 2; mode++) {
        const bool stoch = (mode == 1);
        CUDA_CHECK(cudaMemset(d_scales_ref, 0, scales_bytes));
        launch_v5(grid_v5, d_in, d_out_ref, d_scales_ref, (int)nelem, SEED,
                  scale_cols, n_col_blocks, stoch);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(ref.data(), d_out_ref, nelem / 2, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(refs.data(), d_scales_ref, scales_bytes, cudaMemcpyDeviceToHost));

        for (int vi = 1; vi < 3; vi++) {
            CUDA_CHECK(cudaMemset(d_scales, 0, scales_bytes));
            vars[vi].launch(vars[vi].grid, d_in, d_out, d_scales, (int)nelem, SEED,
                            scale_cols, n_col_blocks, stoch);
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaMemcpy(got.data(), d_out, nelem / 2, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(gots.data(), d_scales, scales_bytes, cudaMemcpyDeviceToHost));
            long long dm = 0, ds = 0;
            for (size_t i = 0; i < ref.size(); i++) if (ref[i] != got[i]) dm++;
            for (size_t i = 0; i < refs.size(); i++) if (refs[i] != gots[i]) ds++;
            bool ok = (dm == 0 && ds == 0);
            all_ok &= ok;
            printf("  %-30s %-11s  %s (data diff=%lld, scale diff=%lld)\n",
                   vars[vi].name, stoch ? "stochastic" : "nearest",
                   ok ? "PASS" : "FAIL", dm, ds);
        }
    }
    if (!all_ok) printf("  !! mismatch -- timings below are not meaningful\n");
    printf("\n");

    // ---------------- Timing ----------------
    // In-flight bytes must account for register-limited occupancy, not just the
    // hardware max: a variant that holds more bytes per thread but spills
    // occupancy can end up with less total traffic in flight.
    auto inflight_mb = [&](int vi, bool stoch) {
        int blocks_per_sm = 0;
        const void* fn = nullptr;
        switch (vi) {
            case 0: fn = stoch ? (const void*)quantize_v5<true> : (const void*)quantize_v5<false>; break;
            case 1: fn = stoch ? (const void*)quantize_v6<true> : (const void*)quantize_v6<false>; break;
            default: fn = stoch ? (const void*)quantize_v7<true> : (const void*)quantize_v7<false>; break;
        }
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_sm, fn, THREADS_PER_CTA, 0);
        double threads_per_sm = (double)blocks_per_sm * THREADS_PER_CTA;
        return std::make_pair(threads_per_sm / max_thr_sm,
                              (double)sms * threads_per_sm * vars[vi].bytes_in_flight / 1e6);
    };

    printf("%-30s %6s %6s %8s %8s %9s %8s %7s\n",
           "variant", "B/thr", "occ", "inflight", "ms", "GB/s", "vs v5", "%ceil");
    printf("---------------------------------------------------------------------------------------\n");

    for (int mode = 0; mode < 2; mode++) {
        const bool stoch = (mode == 1);
        printf("[%s]\n", stoch ? "stochastic" : "nearest");
        double base_gbs = 0;
        for (int vi = 0; vi < 3; vi++) {
            auto& v = vars[vi];
            Result r = time_kernel([&]{
                v.launch(v.grid, d_in, d_out, d_scales, (int)nelem, SEED,
                         scale_cols, n_col_blocks, stoch);
            }, qbytes);
            CUDA_CHECK(cudaGetLastError());
            if (base_gbs == 0) base_gbs = r.gbs;
            auto [occ, mb] = inflight_mb(vi, stoch);
            printf("  %-28s %6d %5.0f%% %6.2fMB %8.3f %9.0f %7.2fx %6.0f%%\n",
                   v.name, v.bytes_in_flight, occ * 100, mb, r.ms, r.gbs,
                   r.gbs / base_gbs, 100.0 * r.gbs / ceiling_gbs);
        }
    }

    printf("\nLittle's Law: saturating this GPU needs roughly\n");
    printf("  %.0f GB/s x ~700ns latency = %.1f MB in flight\n",
           ceiling_gbs, ceiling_gbs * 1e9 * 700e-9 / 1e6);

    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaFree(d_out_ref));
    CUDA_CHECK(cudaFree(d_scales));
    CUDA_CHECK(cudaFree(d_scales_ref));
    return all_ok ? 0 : 1;
}
