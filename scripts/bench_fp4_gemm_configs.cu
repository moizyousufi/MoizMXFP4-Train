// Copyright (c) 2026 Moiz Yousufi
// SPDX-License-Identifier: Apache-2.0
//
// Standalone A/B of CUTLASS FP4 GEMM configurations at real training shapes.
//
// Why this exists
// ---------------
// TRAINING_PERFORMANCE.md claimed FP4 is 2x BF16 dense on B200 and concluded the
// GEMM was near its ceiling. That was wrong: Blackwell tensor-core rates double
// per precision halving, so BF16 -> FP8 -> FP4 is 4x, not 2x. Derived from
// the former profile_performance.py at 70B (M=65536, K=8192, N=28672, 30.78 TFLOP):
//
//     cuBLAS BF16   22.66 ms -> 1.36 PF   (~60% of 2.25 PF dense peak)
//     our FP4 GEMM  ~8.14 ms -> 3.78 PF   (~42% of 9.00 PF dense peak)
//
// The FP4 kernel is *less* efficient than cuBLAS's BF16 on hardware giving it 4x
// the headroom, so the config is worth sweeping rather than assumed optimal.
//
// Self-calibrating, deliberately: rather than trusting a datasheet peak, this
// times cuBLAS BF16 on the identical shape in the same process and reports the
// FP4:BF16 ratio. Hardware allows 4.0x. Whatever fraction of that we reach is
// the honest measure, and it survives driver and clock differences.
//
// The repo config is ClusterShape <2,1,1>; NVIDIA's own narrow-precision
// reference (examples/72_blackwell_narrow_precision_gemm) uses <2,4,1>. Cluster
// N is the TMA multicast dimension: with N=1 every CTA fetches B independently,
// which at FP4 MMA rates can starve the mainloop.
//
// Build (B200 only — multi-SM clusters do not exist on sm_120). Needs a host
// compiler nvcc accepts: gcc 14 trips on __is_array etc. once <vector>/<string>
// and cuBLAS headers are pulled in, so pass -ccbin explicitly if the default is 14.
//   nvcc -O3 -std=c++17 -ccbin g++-13 \
//        -I external/cutlass/include -I csrc/common \
//        -gencode=arch=compute_100a,code=sm_100a \
//        -DCUTLASS_ARCH_MMA_SM100_SUPPORTED=1 -DCUTE_ARCH_TCGEN05_TMEM_ENABLED=1 \
//        --expt-relaxed-constexpr \
//        scripts/bench_fp4_gemm_configs.cu -o bench_gemm -lcublas
//   ./bench_gemm
//
// Configs that the builder rejects for a shape are reported as "unsupported"
// rather than skipped silently.
//
// Round 1 (B200, measured) swept cluster shape and the 1Sm/2Sm schedules:
//
//   config                              fwd     grad_in  grad_wt
//   <256,256,256> cluster<2,1,1> Auto   1.84x   2.35x    2.43x    <- repo, best
//   <256,256,256> cluster<2,2,1>        1.68x   2.04x    2.11x
//   <256,256,256> cluster<2,4,1>        1.53x   1.82x    1.90x    <- nvidia ref, worse
//   <128,256,256> cluster<1,1,1> 1Sm    1.29x   1.66x    1.70x
//
// Two results worth keeping: KernelScheduleAuto and an explicit 2Sm schedule were
// identical to three decimals, so the repo was already on 2SM; and larger clusters
// were monotonically worse, so TMA multicast does not pay at these shapes. Both
// axes are therefore dropped from round 2.
//
// What round 1 did surface is that efficiency tracks K depth -- fwd (K=8192, only
// 32 K-iterations per 256-deep tile) reaches 1.84x while grad_weight (K=65536, 256
// iterations) reaches 2.43x. A short mainloop amortizes per-tile fixed costs badly
// at FP4 MMA rates. Round 2 therefore varies tile shape and adds the Stream-K
// scheduler, which exists precisely to balance work when the K loop cannot fill
// the machine.
//
// Round 3 (2026-12): the kernel's footprint on the SM, sustained, with energy
// ---------------------------------------------------------------------------
// Rounds 1 and 2 timed 20 iterations (0.1-0.2 s), shorter than the ~0.1 s
// window the B200 power limiter averages over, and varied the tile and the
// cluster only. The step that matters runs at the power limit for seconds, and
// two other knobs were never touched:
//
//   * the source operand. The engine's kernel is built with a BF16 C although
//     every GEMM except a gradient accumulation runs with beta = 0. The C path
//     costs 33 KB of shared memory (two fewer main-loop stages) and takes the
//     kernel from 176 to 255 registers per thread;
//   * the epilogue. The builder's default stages C and D tiles in shared
//     memory for TMA (67-100 KB); the direct one ("NoSmem") converts and
//     stores from registers. With it and a fixed stage count the kernel holds
//     72 KB and 96 registers instead of the whole SM.
//
// Round 3 therefore sweeps (C or none) x (TMA or direct epilogue) x stage count
// on the engine's <256,256,128> tile, runs each config for BENCH_SECONDS at the
// limit, and reports joules per call next to milliseconds. Shapes default to
// one layer of the plateau width (H = 8192, 16384 tokens); BENCH_HIDDEN and
// BENCH_TOKENS change them. cuBLAS is no longer linked: the BF16 reference for
// these shapes is LLM_Project/scripts/bench_gemm_energy.py.
//
// Build (sm_100a only):
//   nvcc -O3 -std=c++17 --use_fast_math --expt-relaxed-constexpr \
//        -I external/cutlass/include \
//        -gencode=arch=compute_100a,code=sm_100a \
//        -DCUTLASS_ARCH_MMA_SM100_SUPPORTED=1 -DCUTE_ARCH_TCGEN05_TMEM_ENABLED=1 \
//        scripts/bench_fp4_gemm_configs.cu -o bench_gemm
//   BENCH_SECONDS=2 ./bench_gemm

#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <vector>
#include <string>
#include <type_traits>
#include <algorithm>
#include <chrono>

#include <cuda_runtime.h>
#include <dlfcn.h>

#include <cutlass/cutlass.h>
#include <cutlass/gemm/device/gemm_universal_adapter.h>
#include <cutlass/gemm/kernel/gemm_universal.hpp>
#include <cutlass/gemm/collective/collective_builder.hpp>
#include <cutlass/epilogue/collective/collective_builder.hpp>
#include <cute/tensor.hpp>

using namespace cute;

#define CHECK(x) do { cudaError_t e_=(x); if(e_!=cudaSuccess){ \
  printf("CUDA error %s at %d\n", cudaGetErrorString(e_), __LINE__); exit(1);} } while(0)

// ---------------------------------------------------------------------------
// One GEMM configuration, parameterised on the knobs of round 3.
//   ElementC_   cutlass::bfloat16_t, or void for a kernel with no source operand
//   Epilogue_   EpilogueScheduleAuto (TMA) or NoSmemWarpSpecialized2Sm (direct)
//   Stages_     main-loop pipeline stages; 0 = as many as fit
//   Scheduler_  void: the dynamic persistent tile scheduler (cluster launch
//               control; CTAs wait to be launched until the kernel ends), or
//               StaticPersistentScheduler (every CTA resident from the start)
// ---------------------------------------------------------------------------
template <class MmaTileShape_, class ClusterShape_, class ElementC_, class Epilogue_, int Stages_,
          class Scheduler_ = void>
struct Cfg {
  using ElementA = cutlass::mx_float4_t<cutlass::float_e2m1_t>;
  using ElementB = cutlass::mx_float4_t<cutlass::float_e2m1_t>;
  using ElementC = ElementC_;
  using ElementD = cutlass::bfloat16_t;
  using ElementAcc = float;
  using LayoutA = cutlass::layout::RowMajor;
  using LayoutB = cutlass::layout::ColumnMajor;
  using LayoutC = cutlass::layout::RowMajor;
  using ArchTag = cutlass::arch::Sm100;
  using OpClass = cutlass::arch::OpClassBlockScaledTensorOp;

  static constexpr int AlignA = 128;
  static constexpr int AlignB = 128;
  static constexpr int AlignC = 128 / cutlass::sizeof_bits<ElementD>::value;

  using Epilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
      ArchTag, OpClass, MmaTileShape_, ClusterShape_,
      cutlass::epilogue::collective::EpilogueTileAuto,
      ElementAcc, ElementAcc,
      ElementC, LayoutC, AlignC,
      ElementD, LayoutC, AlignC,
      Epilogue_>::CollectiveOp;

  using StageT = std::conditional_t<
      (Stages_ > 0),
      cutlass::gemm::collective::StageCount<Stages_>,
      cutlass::gemm::collective::StageCountAutoCarveout<
          static_cast<int>(sizeof(typename Epilogue::SharedStorage))>>;

  using Mainloop = typename cutlass::gemm::collective::CollectiveBuilder<
      ArchTag, OpClass,
      ElementA, LayoutA, AlignA,
      ElementB, LayoutB, AlignB,
      ElementAcc, MmaTileShape_, ClusterShape_,
      StageT,
      cutlass::gemm::collective::KernelScheduleAuto>::CollectiveOp;

  using Kernel = cutlass::gemm::kernel::GemmUniversal<
      Shape<int,int,int,int>, Mainloop, Epilogue, Scheduler_>;
  using Gemm = cutlass::gemm::device::GemmUniversalAdapter<Kernel>;
};

struct Buffers { void *A, *B, *SFA, *SFB, *C; };

// Pseudo-random operand bytes. Constant operands let the part hold a boost
// clock it cannot hold on real data (measured: 1965 MHz against 1196-1452 in
// training, on identical configs), so nothing here is ever constant.
__global__ void fill_random_bytes(uint8_t* p, size_t n, unsigned seed) {
  size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  size_t stride = (size_t)gridDim.x * blockDim.x;
  for (; i < n; i += stride) {
    unsigned x = (unsigned)i ^ seed;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    p[i] = (uint8_t)(x & 0xFFu);
  }
}

// E8M0 scales in a narrow band around 127 (2^0): fully random exponents would
// drive the accumulator to inf, which measures something other than the GEMM.
__global__ void fill_random_scales(uint8_t* p, size_t n, unsigned seed) {
  size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  size_t stride = (size_t)gridDim.x * blockDim.x;
  for (; i < n; i += stride) {
    unsigned x = (unsigned)i ^ seed;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    p[i] = (uint8_t)(124u + (x % 7u));      // 124..130
  }
}

static void fill_bytes(void* p, size_t n, unsigned seed) {
  fill_random_bytes<<<1024, 256>>>((uint8_t*)p, n, seed);
}
static void fill_scales(void* p, size_t n, unsigned seed) {
  fill_random_scales<<<1024, 256>>>((uint8_t*)p, n, seed);
}

// SM clock, power-limit time and the cumulative energy counter over NVML,
// loaded with dlopen so the build needs no extra link flag.
struct Nvml {
  void* so = nullptr;
  int (*p_init)() = nullptr;
  int (*p_handle)(unsigned, void**) = nullptr;
  int (*p_clock)(void*, int, unsigned*) = nullptr;
  int (*p_energy)(void*, unsigned long long*) = nullptr;
  void* h = nullptr;
  bool ok = false;

  Nvml() {
    so = dlopen("libnvidia-ml.so.1", RTLD_LAZY);
    if (!so) so = dlopen("libnvidia-ml.so", RTLD_LAZY);
    if (!so) return;
    p_init   = (int(*)())dlsym(so, "nvmlInit_v2");
    p_handle = (int(*)(unsigned, void**))dlsym(so, "nvmlDeviceGetHandleByIndex_v2");
    p_clock  = (int(*)(void*, int, unsigned*))dlsym(so, "nvmlDeviceGetClockInfo");
    p_energy = (int(*)(void*, unsigned long long*))dlsym(so, "nvmlDeviceGetTotalEnergyConsumption");
    if (!p_init || !p_handle || !p_clock || !p_energy) return;
    if (p_init() != 0) return;
    if (p_handle(0, &h) != 0) return;
    ok = true;
  }
  unsigned sm_mhz() { unsigned v = 0; if (ok) p_clock(h, 1 /*NVML_CLOCK_SM*/, &v); return v; }
  double joules() { unsigned long long mj = 0; if (!ok || p_energy(h, &mj) != 0) return -1; return mj / 1000.0; }
};
static Nvml g_nvml;

static double now_s() {
  using namespace std::chrono;
  return duration<double>(steady_clock::now().time_since_epoch()).count();
}

struct Result {
  double ms = -1, watts = -1, joules = -1, mhz = 0;
  size_t smem = 0; int stages = 0, threads = 0;
};

// Runs the config back to back for `seconds`, in chunks of ~20 ms that the
// host waits for (so it never queues far ahead), and reports the steady part:
// everything after `settle` seconds, by which time the limiter has acted.
template <class C>
Result run_cfg(int M, int K, int N, Buffers& buf, double seconds, double settle, float beta) {
  using Gemm = typename C::Gemm;
  using EA = typename C::ElementA::DataType;
  using EB = typename C::ElementB::DataType;
  using SF = cutlass::float_ue8m0_t;
  using StrideA = typename Gemm::GemmKernel::StrideA;
  using StrideB = typename Gemm::GemmKernel::StrideB;
  using StrideC = typename Gemm::GemmKernel::StrideC;
  using StrideD = typename Gemm::GemmKernel::StrideD;
  using SfCfg = typename Gemm::GemmKernel::CollectiveMainloop::Sm1xxBlkScaledConfig;
  constexpr bool has_C = !std::is_void_v<typename C::ElementC>;
  using EC = std::conditional_t<has_C, typename C::ElementC, typename C::ElementD>;

  Result r;
  r.smem = sizeof(typename Gemm::GemmKernel::SharedStorage);
  r.stages = int(C::Mainloop::DispatchPolicy::Stages);
  r.threads = int(Gemm::GemmKernel::MaxThreadsPerBlock);
  if (!has_C && beta != 0.0f) return r;

  StrideA sa{int64_t(K), cute::_1{}, int64_t(M) * K};
  StrideB sb{int64_t(K), cute::_1{}, int64_t(N) * K};
  StrideC sc{int64_t(N), cute::_1{}, int64_t(M) * N};
  StrideD sd{int64_t(N), cute::_1{}, int64_t(M) * N};

  cutlass::KernelHardwareInfo hw_info;
  hw_info.device_id = 0;
  hw_info.sm_count =
      cutlass::KernelHardwareInfo::query_device_multiprocessor_count(hw_info.device_id);
  // The static scheduler's grid is the number of clusters that fit on the
  // device; the dynamic one ignores both fields.
  hw_info.max_active_clusters =
      cutlass::KernelHardwareInfo::query_device_max_active_clusters<typename C::Kernel>();

  auto lA = SfCfg::tile_atom_to_shape_SFA(cute::make_shape(M, N, K, 1));
  auto lB = SfCfg::tile_atom_to_shape_SFB(cute::make_shape(M, N, K, 1));

  typename Gemm::Arguments args{
      cutlass::gemm::GemmUniversalMode::kGemm,
      {M, N, K, 1},
      { static_cast<EA const*>(buf.A), sa,
        static_cast<EB const*>(buf.B), sb,
        static_cast<SF const*>(buf.SFA), lA,
        static_cast<SF const*>(buf.SFB), lB },
      { {1.0f, beta},
        has_C ? static_cast<EC const*>(buf.C) : nullptr, sc,
        static_cast<typename C::ElementD*>(buf.C), sd },
      hw_info
  };

  Gemm gemm;
  if (gemm.can_implement(args) != cutlass::Status::kSuccess) return r;
  if (Gemm::get_workspace_size(args) != 0) return r;      // not expected for these schedulers
  if (gemm.initialize(args, nullptr) != cutlass::Status::kSuccess) return r;

  // An accumulating run adds the product to C every call; start from zeros so
  // the buffer stays finite however long the run is.
  CHECK(cudaMemset(buf.C, 0, (size_t)M * N * 2));
  for (int i = 0; i < 3; i++) if (gemm.run() != cutlass::Status::kSuccess) return r;
  CHECK(cudaDeviceSynchronize());
  double t0 = now_s();
  for (int i = 0; i < 4; i++) gemm.run();
  CHECK(cudaDeviceSynchronize());
  const double per_call = (now_s() - t0) / 4;
  const int k = std::max(1, (int)(0.020 / std::max(per_call, 1e-6)));

  struct Chunk { double t_end, ms, joules; unsigned mhz; };
  std::vector<Chunk> chunks;
  const double start = now_s();
  while (true) {
    double a = now_s();
    for (int i = 0; i < k; i++) gemm.run();
    CHECK(cudaDeviceSynchronize());
    double b = now_s();
    chunks.push_back({b - start, (b - a) * 1e3 / k, g_nvml.joules(), g_nvml.sm_mhz()});
    if (b - start >= seconds) break;
  }
  std::vector<double> ms;
  double mhz = 0; int n = 0;
  const Chunk* first = nullptr; const Chunk* last = nullptr;
  for (auto& c : chunks) {
    if (c.t_end < settle) continue;
    if (!first) first = &c;
    last = &c;
    ms.push_back(c.ms); mhz += c.mhz; n++;
  }
  if (ms.empty()) { for (auto& c : chunks) ms.push_back(c.ms); }
  std::sort(ms.begin(), ms.end());
  r.ms = ms[ms.size() / 2];
  if (n) r.mhz = mhz / n;
  if (first && last && last->t_end > first->t_end && first->joules >= 0) {
    r.watts = (last->joules - first->joules) / (last->t_end - first->t_end);
    r.joules = r.watts * r.ms / 1e3;
  }
  return r;
}

// ---------------------------------------------------------------------------

using Bf16   = cutlass::bfloat16_t;
using Tma    = cutlass::epilogue::collective::EpilogueScheduleAuto;
using Direct = cutlass::epilogue::NoSmemWarpSpecialized2Sm;
using Static = cutlass::gemm::StaticPersistentScheduler;
using C21    = Shape<_2,_1,_1>;
using T256   = Shape<_256,_256,_128>;     // the engine's tile
using T128   = Shape<_256,_128,_128>;     // narrow N: the accumulators do not overlap

struct Shape3 { std::string name; int M, K, N; };

static double env_or(const char* name, double fallback) {
  const char* v = getenv(name);
  return (v && *v) ? atof(v) : fallback;
}

int main() {
  cudaDeviceProp p; CHECK(cudaGetDeviceProperties(&p, 0));
  printf("GPU: %s  sm_%d%d  SMs=%d  nvml=%d\n", p.name, p.major, p.minor,
         p.multiProcessorCount, (int)g_nvml.ok);
  if (p.major != 10) {
    printf("This sweep targets sm_100 (B200): 2-SM clusters, tcgen05 and the\n"
           "direct epilogue's 2Sm schedule do not exist on sm_120.\n");
    return 2;
  }
  const int H = (int)env_or("BENCH_HIDDEN", 8192);
  const int T = (int)env_or("BENCH_TOKENS", 16384);
  const double seconds = env_or("BENCH_SECONDS", 2.0);
  const double settle = env_or("BENCH_SETTLE", 0.5);
  // BENCH_ONLY: keep the configs whose label contains any of these substrings,
  // separated by '|' ("static|[lean8]|[engine default]"). BENCH_SHAPE: the same
  // for shape names ("grad").
  auto matches = [](const char* filter, const char* text) {
    if (!filter || !*filter) return true;
    std::string f(filter);
    size_t start = 0;
    while (start <= f.size()) {
      size_t end = f.find('|', start);
      if (end == std::string::npos) end = f.size();
      if (end > start && strstr(text, f.substr(start, end - start).c_str())) return true;
      start = end + 1;
    }
    return false;
  };
  const char* only = getenv("BENCH_ONLY");
  const char* only_shape = getenv("BENCH_SHAPE");
  printf("H=%d tokens=%d  %.1f s per config (first %.1f s discarded)\n\n", H, T, seconds, settle);

  std::vector<Shape3> shapes = {
    {"fc1 fwd      [T,H]x[4H,H]",   T,     H, 4 * H},
    {"fc1 grad_in  [T,4H]x[H,4H]",  T, 4 * H,     H},
    {"fc1 grad_wt  [4H,T]x[H,T]",   4 * H, T,     H},
    {"o fwd        [T,H]x[H,H]",    T,     H,     H},
  };

  for (auto& s : shapes) {
    if (!matches(only_shape, s.name.c_str())) continue;
    const int M = s.M, K = s.K, N = s.N;
    const double tflop = 2.0 * M * N * K / 1e12;
    printf("=== %s   M=%d K=%d N=%d  (%.2f TFLOP)\n", s.name.c_str(), M, K, N, tflop);
    printf("  %-44s %9s %7s %6s %8s %9s %6s  %s\n", "config", "ms", "PFLOPS", "W", "J", "TFLOP/J",
           "MHz", "smem/stages");

    Buffers buf{};
    CHECK(cudaMalloc(&buf.A, (size_t)M * K / 2));
    CHECK(cudaMalloc(&buf.B, (size_t)N * K / 2));
    CHECK(cudaMalloc(&buf.C, (size_t)M * N * 2));
    CHECK(cudaMalloc(&buf.SFA, (size_t)M * K / 32 + 4096));
    CHECK(cudaMalloc(&buf.SFB, (size_t)N * K / 32 + 4096));
    fill_bytes(buf.A, (size_t)M * K / 2, 0x1234u);
    fill_bytes(buf.B, (size_t)N * K / 2, 0x9abcu);
    fill_scales(buf.SFA, (size_t)M * K / 32, 0x5555u);
    fill_scales(buf.SFB, (size_t)N * K / 32, 0x7777u);
    CHECK(cudaDeviceSynchronize());

    auto report = [&](const char* label, const Result& r) {
      if (r.ms < 0) { printf("  %-44s  unsupported for this shape\n", label); fflush(stdout); return; }
      double pf = tflop / r.ms;
      printf("  %-44s %9.4f %7.2f %6.0f %8.4f %9.2f %6.0f  %zuK/%d\n", label, r.ms, pf,
             r.watts, r.joules, r.joules > 0 ? tflop / r.joules : 0.0, r.mhz,
             r.smem / 1024, r.stages);
      fflush(stdout);
    };
// Variadic: the config is a template-id containing commas. The label is
// printed by report() only after the run; a hang is located with BENCH_ONLY.
#define RUN(label, beta, ...) do { \
      if (matches(only, label)) { \
        Result r_ = run_cfg<Cfg<__VA_ARGS__>>(M, K, N, buf, seconds, settle, beta); \
        report(label, r_); } } while (0)

    RUN("C   tma    auto   [engine default]", 0.0f, T256, C21, Bf16, Tma, 0);
    RUN("--  tma    auto   [nosrc]",          0.0f, T256, C21, void, Tma, 0);
    RUN("--  tma    4",                       0.0f, T256, C21, void, Tma, 4);
    RUN("--  direct auto   [direct]",         0.0f, T256, C21, void, Direct, 0);
    RUN("--  direct 8      [lean8]",          0.0f, T256, C21, void, Direct, 8);
    RUN("--  direct 6",                       0.0f, T256, C21, void, Direct, 6);
    RUN("--  direct 4      [lean4]",          0.0f, T256, C21, void, Direct, 4);
    RUN("--  direct 3",                       0.0f, T256, C21, void, Direct, 3);
    RUN("--  direct 2",                       0.0f, T256, C21, void, Direct, 2);
    RUN("C   direct 4      [lean4 +C]",       0.0f, T256, C21, Bf16, Direct, 4);
    RUN("C   tma    auto   beta=1 [default accumulate]", 1.0f, T256, C21, Bf16, Tma, 0);
    RUN("C   direct 4      beta=1 [lean4 accumulate]",   1.0f, T256, C21, Bf16, Direct, 4);
    RUN("C   direct auto   beta=1 [direct accumulate]",  1.0f, T256, C21, Bf16, Direct, 0);
    RUN("--  tma    auto   N-tile 128",       0.0f, T128, C21, void, Tma, 0);
    RUN("--  direct auto   N-tile 128",       0.0f, T128, C21, void, Direct, 0);
    RUN("--  tma    auto   static",           0.0f, T256, C21, void, Tma, 0, Static);
    RUN("--  direct auto   static [directs]", 0.0f, T256, C21, void, Direct, 0, Static);
    RUN("--  direct 8      static [lean8s]",  0.0f, T256, C21, void, Direct, 8, Static);
    RUN("--  direct 6      static [lean6s]",  0.0f, T256, C21, void, Direct, 6, Static);
    RUN("C   direct 8      static beta=1 [lean8s accumulate]", 1.0f, T256, C21, Bf16, Direct, 8, Static);
#undef RUN
    CHECK(cudaFree(buf.A)); CHECK(cudaFree(buf.B)); CHECK(cudaFree(buf.C));
    CHECK(cudaFree(buf.SFA)); CHECK(cudaFree(buf.SFB));
    printf("\n");
  }

  printf("Columns: 'C' = built with a BF16 source operand (beta = 0 unless noted),\n"
         "'--' = built without one; tma/direct = epilogue; then main-loop stages;\n"
         "'static' = static tile scheduler (default: dynamic, cluster launch control).\n"
         "Registers per thread (x 256 threads; an SM has 65536), from cuobjdump:\n"
         "C tma 255, -- tma 176, C direct 166 (static 160), -- direct 96 (static 93).\n"
         "Each row is a sustained run at the power limit; W is the slope of the\n"
         "device's energy counter over the steady part, J = W x ms.\n");
  return 0;
}
