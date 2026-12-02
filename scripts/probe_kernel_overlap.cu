// Copyright (c) 2026 Moiz Yousufi
// SPDX-License-Identifier: Apache-2.0
//
// Does a kernel on a second CUDA stream run while another kernel still has
// CTAs waiting to be launched?
//
// Why this exists
// ---------------
// A B200 training step sits at its power limit, so its time follows the work
// on its critical path rather than the sum of its kernels: a memory-bound
// kernel that runs *beside* a GEMM costs its energy but not its time. Putting
// two micro-batch chains on two streams gained nothing, though (LLM_Project
// benchmarks/20261201_push_past_2p5x.md): with any build of the FP4 GEMM, and
// with cuBLAS BF16, the second stream's kernels ran only after the GEMM.
//
// This probe separates the two possible reasons with plain kernels. The same
// "heavy" work is launched in two shapes, both holding 60% of an SM's shared
// memory per CTA so that exactly one fits per SM and other kernels' CTAs still
// have room:
//
//   static   grid == number of SMs, each CTA runs the whole time. Every CTA is
//            resident from the start: a persistent kernel with a static grid.
//   queued   grid == 200 x SMs of short CTAs. One is resident per SM at a time
//            and the rest wait to be launched: what CUTLASS's dynamic
//            persistent scheduler (cluster launch control, one cluster per
//            output tile) looks like to the GPU.
//
// A "light" kernel with a large grid and no shared memory goes on a second
// stream. RTX 5090 Laptop (sm_120), 40 ms of heavy work, 1.66 ms of light:
//
//   heavy static, heavy first:  light done at  3.6 ms   (beside the heavy one)
//   heavy queued, heavy first:  light done at 41.8 ms   (after it)
//   3 x heavy static || 3 x light: 121.6 ms, the heavy work alone
//   3 x heavy queued || 3 x light: 125.3 ms, the serial sum
//
// So the GPU launches kernels' CTAs in order: nothing starts while an earlier
// kernel still has CTAs to launch, and a kernel whose whole grid is resident
// blocks nothing. That is the reason for the FP4 GEMM's static-scheduler
// variants (lean8s, lean6s, directs in fp4_gemm.cu).
//
// Build and run (any CUDA GPU):
//   nvcc -O2 -std=c++17 scripts/probe_kernel_overlap.cu -o probe_overlap && ./probe_overlap
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#define CHECK(x) do { cudaError_t e_=(x); if(e_!=cudaSuccess){ printf("CUDA error %s line %d\n", cudaGetErrorString(e_), __LINE__); exit(1);} } while(0)

__global__ void spin(unsigned iters, unsigned* out) {
  extern __shared__ unsigned char smem[];
  unsigned x = blockIdx.x * 2654435761u + threadIdx.x;
  for (unsigned i = 0; i < iters; i++) x = x * 1664525u + 1013904223u;
  if (threadIdx.x == 0) out[blockIdx.x & 1023] = x + (blockDim.x > 100000 ? smem[0] : 0);
}

static double ms(cudaEvent_t a, cudaEvent_t b) { float t; CHECK(cudaEventElapsedTime(&t, a, b)); return t; }

int main() {
  cudaDeviceProp p; CHECK(cudaGetDeviceProperties(&p, 0));
  int smem_block = 0; CHECK(cudaDeviceGetAttribute(&smem_block, cudaDevAttrMaxSharedMemoryPerBlockOptin, 0));
  const int nsm = p.multiProcessorCount;
  const int heavy_smem = (int)(0.6 * smem_block);
  printf("GPU %s sm_%d%d  SMs=%d  smem/block(optin)=%d  heavy CTA holds %d B\n", p.name, p.major, p.minor, nsm, smem_block, heavy_smem);
  CHECK(cudaFuncSetAttribute(spin, cudaFuncAttributeMaxDynamicSharedMemorySize, heavy_smem));
  unsigned* out; CHECK(cudaMalloc(&out, 1024 * sizeof(unsigned)));
  cudaStream_t s1, s2; CHECK(cudaStreamCreate(&s1)); CHECK(cudaStreamCreate(&s2));
  cudaEvent_t e0, eh, el; CHECK(cudaEventCreate(&e0)); CHECK(cudaEventCreate(&eh)); CHECK(cudaEventCreate(&el));

  // Calibrate iterations for ~40 ms of one resident CTA.
  unsigned it = 2000000;
  for (int k = 0; k < 4; k++) {
    CHECK(cudaEventRecord(e0, s1)); spin<<<nsm, 64, heavy_smem, s1>>>(it, out); CHECK(cudaEventRecord(eh, s1));
    CHECK(cudaEventSynchronize(eh));
    double t = ms(e0, eh); it = (unsigned)(it * 40.0 / t);
  }
  const int Q = 200;                                  // queued: Q short CTAs per SM
  const unsigned light_iters = it / 2000;             // ~20 us per light CTA
  const int light_grid = 40000;

  auto heavy = [&](bool queued, cudaStream_t s) {
    if (queued) spin<<<nsm * Q, 64, heavy_smem, s>>>(it / Q, out);
    else        spin<<<nsm, 64, heavy_smem, s>>>(it, out);
  };
  auto light = [&](cudaStream_t s) { spin<<<light_grid, 64, 0, s>>>(light_iters, out); };

  auto alone = [&](int which) {
    double best = 1e9;
    for (int r = 0; r < 3; r++) {
      CHECK(cudaDeviceSynchronize());
      CHECK(cudaEventRecord(e0, s1));
      if (which == 2) light(s1); else heavy(which == 1, s1);
      CHECK(cudaEventRecord(eh, s1)); CHECK(cudaEventSynchronize(eh));
      best = ms(e0, eh) < best ? ms(e0, eh) : best;
    }
    return best;
  };
  double t_static = alone(0), t_queued = alone(1), t_light = alone(2);
  printf("alone: heavy static %.2f ms, heavy queued %.2f ms, light %.2f ms\n\n", t_static, t_queued, t_light);

  for (int queued = 0; queued < 2; queued++) {
    for (int order = 0; order < 2; order++) {
      double lh = 0, ll = 0;
      for (int r = 0; r < 3; r++) {
        CHECK(cudaDeviceSynchronize());
        CHECK(cudaEventRecord(e0, s1));
        CHECK(cudaStreamWaitEvent(s2, e0, 0));
        if (order == 0) { heavy(queued, s1); light(s2); } else { light(s2); heavy(queued, s1); }
        CHECK(cudaEventRecord(eh, s1)); CHECK(cudaEventRecord(el, s2));
        CHECK(cudaEventSynchronize(eh)); CHECK(cudaEventSynchronize(el));
        lh = ms(e0, eh); ll = ms(e0, el);
      }
      double serial = (queued ? t_queued : t_static) + t_light;
      printf("heavy %-6s, %s launched first: heavy done at %6.2f ms, light done at %6.2f ms  (serial would end at %.2f; light alone %.2f)\n",
             queued ? "queued" : "static", order == 0 ? "heavy" : "light", lh, ll, serial, t_light);
    }
  }
  // A chain: heavy, heavy, heavy on one stream; light x3 on the other.
  for (int queued = 0; queued < 2; queued++) {
    CHECK(cudaDeviceSynchronize());
    CHECK(cudaEventRecord(e0, s1)); CHECK(cudaStreamWaitEvent(s2, e0, 0));
    for (int i = 0; i < 3; i++) heavy(queued, s1);
    for (int i = 0; i < 3; i++) light(s2);
    CHECK(cudaEventRecord(eh, s1)); CHECK(cudaEventRecord(el, s2));
    CHECK(cudaEventSynchronize(eh)); CHECK(cudaEventSynchronize(el));
    double end = ms(e0, eh) > ms(e0, el) ? ms(e0, eh) : ms(e0, el);
    printf("3 x heavy %-6s || 3 x light: all done at %6.2f ms (heavy %.2f, light %.2f); serial %.2f\n", queued ? "queued" : "static",
           end, ms(e0, eh), ms(e0, el), 3 * ((queued ? t_queued : t_static) + t_light));
  }
  return 0;
}
