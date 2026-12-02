// Copyright (c) 2026 Moiz Yousufi
// SPDX-License-Identifier: Apache-2.0
//
// Based on QuTLASS (https://github.com/IST-DASLab/qutlass), Apache-2.0:
//   Copyright (C) 2025 Roberto L. Castro (Roberto.LopezCastro@ist.ac.at). All Rights Reserved.
// Modifications and additions (MXFP4 training variants, fused epilogues,
// tile-order schedules, the sm_103a kernel) by Moiz Yousufi.
//
// Native FP4×FP4 GEMM using Blackwell tensor cores via CUTLASS 4.x
// Implements MXFP4 (E2M1 + E8M0 scales) block-scaled matrix multiplication

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdexcept>
#include <string>
#include <cstdio>
#include <cstdlib>
#include <set>
#include <tuple>
#include <mutex>
#include <type_traits>
#include <cstring>

// CUTLASS 4.x headers
#include <cutlass/cutlass.h>
#include <cutlass/device_kernel.h>
#include <cutlass/numeric_types.h>
#include <cutlass/arch/arch.h>
#include <cutlass/gemm/device/gemm_universal_adapter.h>
#include <cutlass/gemm/kernel/gemm_universal.hpp>
#include <cutlass/gemm/collective/collective_builder.hpp>
#include <cutlass/epilogue/collective/collective_builder.hpp>
#include <cutlass/epilogue/fusion/operations.hpp>
#include <cutlass/epilogue/thread/activation.h>
#include <cutlass/detail/sm100_blockscaled_layout.hpp>
#include <cute/tensor.hpp>

using namespace cute;


// =============================================================================
// CUTLASS GEMM Configuration for MXFP4
// =============================================================================

template <
    typename MmaTileShape,
    typename ClusterShape,
    typename PerSmTileShape_MNK,
    typename ArchTag
>
struct MXFP4Gemm {
    // Input/Output types
    using ElementA = cutlass::mx_float4_t<cutlass::float_e2m1_t>;  // MXFP4 with E8M0 scales
    using ElementB = cutlass::mx_float4_t<cutlass::float_e2m1_t>;
    using ElementC = cutlass::bfloat16_t;
    using ElementD = cutlass::bfloat16_t;
    using ElementAccumulator = float;

    // Layout configuration
    using LayoutATag = cutlass::layout::RowMajor;
    using LayoutBTag = cutlass::layout::ColumnMajor;  // B transposed for matmul
    using LayoutCTag = cutlass::layout::RowMajor;
    using LayoutDTag = cutlass::layout::RowMajor;

    // Alignment
    // sm_120 (RTX 5090) builder requires AlignmentA/B = 32 (confirmed by CUTLASS example 79b).
    // sm_100a (B200) can use larger 128-element alignment for higher throughput.
#if defined(MXFP4_SM_ARCH) && (MXFP4_SM_ARCH >= 1200)
    static constexpr int AlignmentA = 32;
    static constexpr int AlignmentB = 32;
#else
    static constexpr int AlignmentA = 128;
    static constexpr int AlignmentB = 128;
#endif
    static constexpr int AlignmentC = 128 / cutlass::sizeof_bits<ElementC>::value;
    static constexpr int AlignmentD = 128 / cutlass::sizeof_bits<ElementD>::value;

    // Operator class for block-scaled tensor operations
    using OperatorClass = cutlass::arch::OpClassBlockScaledTensorOp;

    // Build epilogue (no fusion operation needed - handled automatically)
    using CollectiveEpilogue =
        typename cutlass::epilogue::collective::CollectiveBuilder<
            ArchTag, OperatorClass,
            PerSmTileShape_MNK, ClusterShape,
            cutlass::epilogue::collective::EpilogueTileAuto,
            ElementAccumulator, ElementAccumulator,
            ElementC, LayoutCTag, AlignmentC,
            ElementD, LayoutDTag, AlignmentD,
            cutlass::epilogue::collective::EpilogueScheduleAuto
        >::CollectiveOp;

    // Build mainloop with scale factor support
    using CollectiveMainloop =
        typename cutlass::gemm::collective::CollectiveBuilder<
            ArchTag, OperatorClass,
            ElementA, LayoutATag, AlignmentA,
            ElementB, LayoutBTag, AlignmentB,
            ElementAccumulator,
            MmaTileShape, ClusterShape,
            cutlass::gemm::collective::StageCountAutoCarveout<
                static_cast<int>(sizeof(typename CollectiveEpilogue::SharedStorage))>,
            cutlass::gemm::collective::KernelScheduleAuto
        >::CollectiveOp;

    // GEMM kernel
    using GemmKernel =
        cutlass::gemm::kernel::GemmUniversal<
            Shape<int, int, int, int>,  // ProblemShape
            CollectiveMainloop,
            CollectiveEpilogue,
            void
        >;

    // Device adapter
    using Gemm = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;
};

#if !(defined(MXFP4_SM_ARCH) && (MXFP4_SM_ARCH >= 1200))
// =============================================================================
// The same B200 GEMM with a different footprint on the SM
//
// What one CTA of the training GEMM above (BF16 C and D, TMA epilogue, auto
// stage count) holds, read from the compiled kernel (cuobjdump
// --dump-resource-usage, sizeof(SharedStorage)); an SM has 65536 registers and
// 232448 bytes of shared memory:
//
//                                   registers x 256 threads   shared memory
//   C + D, TMA epilogue, auto (7)     255  = 65280 (all)        226 KB (all)
//   D only, TMA epilogue, auto (9)    176  = 45056              229 KB
//   C + D, direct epilogue, 4 stages  166  = 42496               72 KB
//   D only, direct epilogue, 4 stages  96  = 24576               72 KB
//
// 100 KB of the first row is the epilogue's staging of C and D tiles and its
// 255 registers are the epilogue's too; neither is the main loop's. Two things
// follow. A product that reads no C (beta = 0: every GEMM except a gradient
// accumulation) carries the C path for nothing. And while the first kernel
// runs, no CTA of any other kernel fits on the SM, so work queued on another
// stream waits for the GEMM to finish; the direct ("NoSmem") epilogue, which
// converts and stores from registers without staging in shared memory, leaves
// most of the SM free.
//
// ElementC_ = void builds the kernel without a source operand; Stages_ = 0
// lets the builder fill shared memory. Selected at run time: fp4_gemm_set_variant.
//
// Scheduler_ is the tile scheduler. The default (void) is CUTLASS's dynamic
// persistent scheduler: the grid is one cluster per output tile, the clusters
// that are running cancel the ones still waiting and take over their tiles
// (cluster launch control). To the GPU that is a kernel with CTAs waiting to be
// launched until its very end, and the GPU launches kernels' CTAs in order:
// nothing queued on another stream starts while an earlier kernel still has
// CTAs to launch. Measured on B200: a kernel on a second stream gained nothing
// from running "beside" any build of this GEMM, the lean ones included
// (LLM_Project benchmarks/20261201_push_past_2p5x.md); and with plain kernels
// on Blackwell, work on a second stream finishes beside a kernel whose whole
// grid is resident and only after one that keeps CTAs queued.
// cutlass::gemm::StaticPersistentScheduler launches exactly as many clusters
// as fit on the device, each working through a fixed share of the tiles, so
// the launch queue is empty from the start.
//
// Measured on B200 with the static builds (same record): bit-identical to the
// default kernel; a second stream's kernel hides 17-37% of its time beside the
// GEMM (the dual quantizer only beside lean6s); two micro-batch lanes beat one
// by 1.1% (lean8s) and 3.0% (lean6s) in the H=8192 step. The builds themselves
// cost 5.1% and 8.8% of that step against nosrc -- the static grid is free at
// three training shapes and 15-17% slower at fc1 forward (N = 4H), and six
// stages starve the main loop -- so one lane with nosrc is still the fastest
// configuration. Raster order and swizzle of the static grid are untried.
// =============================================================================
template <class ElementC_, class EpilogueSchedule_, int Stages_, class Scheduler_ = void>
struct MXFP4GemmSm100Variant {
    using ElementA = cutlass::mx_float4_t<cutlass::float_e2m1_t>;
    using ElementB = cutlass::mx_float4_t<cutlass::float_e2m1_t>;
    using ElementC = ElementC_;
    using ElementD = cutlass::bfloat16_t;
    using ElementAccumulator = float;

    using LayoutATag = cutlass::layout::RowMajor;
    using LayoutBTag = cutlass::layout::ColumnMajor;
    using LayoutCTag = cutlass::layout::RowMajor;
    using LayoutDTag = cutlass::layout::RowMajor;

    static constexpr int AlignmentA = 128;
    static constexpr int AlignmentB = 128;
    static constexpr int AlignmentC = 128 / cutlass::sizeof_bits<ElementD>::value;
    static constexpr int AlignmentD = 128 / cutlass::sizeof_bits<ElementD>::value;

    using ArchTag = cutlass::arch::Sm100;
    using OperatorClass = cutlass::arch::OpClassBlockScaledTensorOp;
    using MmaTileShape = Shape<_256, _256, _128>;
    using ClusterShape = Shape<_2, _1, _1>;

    using CollectiveEpilogue =
        typename cutlass::epilogue::collective::CollectiveBuilder<
            ArchTag, OperatorClass,
            MmaTileShape, ClusterShape,
            cutlass::epilogue::collective::EpilogueTileAuto,
            ElementAccumulator, ElementAccumulator,
            ElementC, LayoutCTag, AlignmentC,
            ElementD, LayoutDTag, AlignmentD,
            EpilogueSchedule_
        >::CollectiveOp;

    using StageCountType = std::conditional_t<
        (Stages_ > 0),
        cutlass::gemm::collective::StageCount<Stages_>,
        cutlass::gemm::collective::StageCountAutoCarveout<
            static_cast<int>(sizeof(typename CollectiveEpilogue::SharedStorage))>>;

    using CollectiveMainloop =
        typename cutlass::gemm::collective::CollectiveBuilder<
            ArchTag, OperatorClass,
            ElementA, LayoutATag, AlignmentA,
            ElementB, LayoutBTag, AlignmentB,
            ElementAccumulator,
            MmaTileShape, ClusterShape,
            StageCountType,
            cutlass::gemm::collective::KernelScheduleAuto
        >::CollectiveOp;

    using GemmKernel =
        cutlass::gemm::kernel::GemmUniversal<
            Shape<int, int, int, int>,
            CollectiveMainloop,
            CollectiveEpilogue,
            Scheduler_
        >;

    using Gemm = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;

    // The static scheduler sizes its launch grid from the device (SM count,
    // clusters that fit); the dynamic one launches a cluster per tile and
    // needs neither. See gemm_hardware_info().
    static constexpr bool StaticGrid = !std::is_void_v<Scheduler_>;
};
#endif

#if defined(MXFP4_SM_ARCH) && (MXFP4_SM_ARCH == 1030)
// =============================================================================
// B300 (Blackwell Ultra, sm_103a): CUTLASS's "ultra" block-scaled FP4 main
// loop, in its MXFP4 form -- 32-element blocks with E8M0 scales, the Vs32
// schedule. It walks K in 768-deep tiles with the B300-only FP4 MMA.
//
// The operands are the ones the quantizers already write: A row-major and B
// column-major (both K-major), and the scale factors in the layout
// Sm103BlockScaledConfig describes. Its atom is spelled ((8,4,4),(32,4))
// with strides ((16,128,4),(0,1)) where sm_100's is ((32,4),(32,4)) with
// ((16,4),(0,1)): row r = r0 + 8 r1 + 32 r2 lands at 16 r0 + 128 r1 + 4 r2
// in both, so the same bytes. The atoms tile K first in both.
//
// Measured on a B300, its outputs equal the sm_100 kernel's bit for bit at
// every shape tested (seven shapes, K from 256 to 8192, an MLP's forward and
// gradients; tests/test_fp4_gemm_ultra.py). A different MMA with 768-deep K
// tiles could in principle sum in another order, so that is a measurement,
// which the test keeps checking, not a guarantee.
//
// Two epilogues, two variants:
//   ultra     the direct epilogue (no shared-memory staging), as CUTLASS's
//             example 89 builds it: shared memory all goes to the main loop
//             (229504 of 232448 bytes). Its kernel gives the epilogue-load
//             pipeline zero producer threads, which a debug assertion in
//             PipelineTransactionAsync::init_barriers rejects
//             ("Producer arrival count must be non-zero") on the first call;
//             CUTLASS's own builds define NDEBUG, and so does the sm_103a
//             build here (backends/blackwell.py). The pipeline is unused with
//             this epilogue. On B300, at width 8192: 1.15-1.18x the sm_100
//             nosrc kernel per layer of GEMMs, 6-9% shorter MXFP4 steps;
//             pretrain.py's default there.
//   ultratma  the TMA epilogue, which has a producer warp and needs no
//             NDEBUG, at the cost of main-loop stages for its staging buffers:
//             1.00-1.02x nosrc, so not worth it.
// =============================================================================
template <class EpilogueSchedule_>
struct MXFP4GemmSm103Ultra {
    using ElementA = cutlass::float_e2m1_t;
    using ElementB = cutlass::float_e2m1_t;
    using ElementSF = cutlass::float_ue8m0_t;
    using ElementC = cutlass::bfloat16_t;
    using ElementD = cutlass::bfloat16_t;
    using ElementAccumulator = float;

    using LayoutATag = cutlass::layout::RowMajor;
    using LayoutBTag = cutlass::layout::ColumnMajor;
    using LayoutCTag = cutlass::layout::RowMajor;
    using LayoutDTag = cutlass::layout::RowMajor;

    static constexpr int AlignmentA = 32;
    static constexpr int AlignmentB = 32;
    static constexpr int AlignmentC = 128 / cutlass::sizeof_bits<ElementC>::value;
    static constexpr int AlignmentD = 128 / cutlass::sizeof_bits<ElementD>::value;

    using ArchTag = cutlass::arch::Sm103;
    using OperatorClass = cutlass::arch::OpClassBlockScaledTensorOp;
    using MmaTileShape = Shape<_256, _256, Int<768>>;
    using ClusterShape = Shape<_2, _1, _1>;

    using CollectiveEpilogue =
        typename cutlass::epilogue::collective::CollectiveBuilder<
            ArchTag, OperatorClass,
            MmaTileShape, ClusterShape,
            cutlass::epilogue::collective::EpilogueTileAuto,
            ElementAccumulator, ElementAccumulator,
            ElementC, LayoutCTag, AlignmentC,
            ElementD, LayoutDTag, AlignmentD,
            EpilogueSchedule_
        >::CollectiveOp;

    using CollectiveMainloop =
        typename cutlass::gemm::collective::CollectiveBuilder<
            ArchTag, OperatorClass,
            cute::tuple<ElementA, ElementSF>, LayoutATag, AlignmentA,
            cute::tuple<ElementB, ElementSF>, LayoutBTag, AlignmentB,
            ElementAccumulator,
            MmaTileShape, ClusterShape,
            cutlass::gemm::collective::StageCountAutoCarveout<
                static_cast<int>(sizeof(typename CollectiveEpilogue::SharedStorage))>,
            cutlass::gemm::KernelTmaWarpSpecialized2SmBlockScaledMxNvf4UltraVs32Sm103
        >::CollectiveOp;

    using GemmKernel =
        cutlass::gemm::kernel::GemmUniversal<
            Shape<int, int, int, int>,
            CollectiveMainloop,
            CollectiveEpilogue,
            void
        >;

    using Gemm = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;
};
#endif  // MXFP4_SM_ARCH == 1030

// Hardware description for the kernels whose launch grid depends on it. The
// sm_100 kernel passes Arguments::hw_info to its tile scheduler untouched; left
// at its default (0 SMs) a static persistent grid comes out empty. Queried once
// per kernel type: the cluster count is an occupancy query on that kernel.
template <class GemmConfig, class = void>
struct gemm_has_static_grid : std::false_type {};
template <class GemmConfig>
struct gemm_has_static_grid<GemmConfig, std::void_t<decltype(GemmConfig::StaticGrid)>>
    : std::bool_constant<GemmConfig::StaticGrid> {};

template <class GemmConfig>
static cutlass::KernelHardwareInfo gemm_hardware_info() {
    cutlass::KernelHardwareInfo hw_info;
    if constexpr (gemm_has_static_grid<GemmConfig>::value) {
        using Kernel = typename GemmConfig::GemmKernel;
        static const int sm_count =
            cutlass::KernelHardwareInfo::query_device_multiprocessor_count(0);
        static const int max_clusters =
            cutlass::KernelHardwareInfo::query_device_max_active_clusters<Kernel>();
        if (sm_count <= 0) {
            throw std::runtime_error("fp4_gemm: could not query the SM count for a static grid");
        }
        hw_info.sm_count = sm_count;
        hw_info.max_active_clusters = max_clusters;
    }
    return hw_info;
}

#if defined(MXFP4_SM_ARCH) && (MXFP4_SM_ARCH >= 1200)
struct MXFP4GemmSm120 {
    using ElementA = cutlass::mx_float4_t<cutlass::float_e2m1_t>;
    using ElementB = cutlass::mx_float4_t<cutlass::float_e2m1_t>;
    using ElementC = cutlass::bfloat16_t;
    using ElementD = cutlass::bfloat16_t;
    using ElementAccumulator = float;

    using LayoutATag = cutlass::layout::RowMajor;
    using LayoutBTag = cutlass::layout::ColumnMajor;
    using LayoutCTag = cutlass::layout::RowMajor;
    using LayoutDTag = cutlass::layout::RowMajor;

    static constexpr int AlignmentA = 32;
    static constexpr int AlignmentB = 32;
    static constexpr int AlignmentC = 128 / cutlass::sizeof_bits<ElementC>::value;
    static constexpr int AlignmentD = 128 / cutlass::sizeof_bits<ElementD>::value;

    using ArchTag = cutlass::arch::Sm120;
    using OperatorClass = cutlass::arch::OpClassBlockScaledTensorOp;
    using ThreadBlockShape = Shape<_128, _128, _128>;
    using ClusterShape = Shape<_1, _1, _1>;

    using CollectiveEpilogue =
        typename cutlass::epilogue::collective::CollectiveBuilder<
            ArchTag, OperatorClass,
            ThreadBlockShape, ClusterShape,
            cutlass::epilogue::collective::EpilogueTileAuto,
            ElementAccumulator, ElementAccumulator,
            ElementC, LayoutCTag, AlignmentC,
            ElementD, LayoutDTag, AlignmentD,
            cutlass::epilogue::collective::EpilogueScheduleAuto
        >::CollectiveOp;

    using CollectiveMainloop =
        typename cutlass::gemm::collective::CollectiveBuilder<
            ArchTag, OperatorClass,
            ElementA, LayoutATag, AlignmentA,
            ElementB, LayoutBTag, AlignmentB,
            ElementAccumulator,
            ThreadBlockShape, ClusterShape,
            cutlass::gemm::collective::StageCountAutoCarveout<
                static_cast<int>(sizeof(typename CollectiveEpilogue::SharedStorage))>,
            cutlass::gemm::collective::KernelScheduleAuto
        >::CollectiveOp;

    using GemmKernel =
        cutlass::gemm::kernel::GemmUniversal<
            Shape<int, int, int, int>,
            CollectiveMainloop,
            CollectiveEpilogue,
            void
        >;

    using Gemm = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;
};
#endif

// =============================================================================
// CUTLASS GEMM Configuration: MXFP4 input → GELU activation → FP4 quantized output
//
// Epilogue fusion: GEMM(A_fp4, B_fp4) + optional_bias → GELU → quantize → FP4
// Eliminates the BF16 HBM round-trips between GEMM, GELU activation, and the
// next layer's quantize step (saves ~2 HBM writes + 1 HBM read per MLP layer).
//
// Uses LinCombPerColBiasEltActBlockScaleFactor<GELU, 32, float_e2m1_t, ...>:
//   - per-column bias (float32 [N]) matches nn.Linear bias layout (stride {0,1})
//   - RowMajor SFD layout — supported on both sm_100a (B200) and sm_120a (RTX 5090)
//   - SFVecSize=32 for MXFP4 (one E8M0 scale per 32-element block)
// =============================================================================

template <
    typename MmaTileShape,
    typename ClusterShape,
    typename PerSmTileShape_MNK,
    typename ArchTag
>
struct MXFP4GeluFP4OutGemm {
    using ElementA = cutlass::mx_float4_t<cutlass::float_e2m1_t>;
    using ElementB = cutlass::mx_float4_t<cutlass::float_e2m1_t>;
    using ElementC = float;                     // Unused (beta=0); needed by builder
    using ElementD = cutlass::float_e2m1_t;    // FP4 E2M1 output
    using ElementSFD = cutlass::float_ue8m0_t; // E8M0 output scales
    using ElementAccumulator = float;
    using ElementCompute = float;
    using ElementBias = float;                  // float32 per-column bias

    using LayoutATag = cutlass::layout::RowMajor;
    using LayoutBTag = cutlass::layout::ColumnMajor;
    using LayoutCTag = cutlass::layout::RowMajor;
    using LayoutDTag = cutlass::layout::RowMajor;

    // B200 (sm_100a): AlignmentA/B=128 for maximum throughput
    static constexpr int AlignmentA = 128;
    static constexpr int AlignmentB = 128;
    static constexpr int AlignmentC = 128 / cutlass::sizeof_bits<ElementC>::value;
    static constexpr int AlignmentD = 128 / cutlass::sizeof_bits<ElementD>::value;

    using OperatorClass = cutlass::arch::OpClassBlockScaledTensorOp;

    // GELU + per-col bias + FP4 output with E8M0 scales
    // RowMajor scale layout is supported on both sm_100a and sm_120a
    using FusionOperation = cutlass::epilogue::fusion::LinCombPerColBiasEltActBlockScaleFactor<
        // GELU_taylor, not GELU: CUTLASS's GELU<float> is erff-based, and this
        // epilogue runs it per output element -- 1.88G of them at 70B. The same
        // swap in quantize_dual_output.cu took the absorbed GELU cost from
        // 1.104 ms to 0.349, and this kernel measured 1961 TFLOPS against the
        // plain GEMM's 4061, which is the signature of an expensive epilogue.
        // GELU_taylor is the tanh form, 1.97e-4 from erf against a 4-bit
        // quantizer whose own noise is ~3e-1.
        cutlass::epilogue::thread::GELU_taylor,  // Activation
        32,                               // SFVecSize = 32 for MXFP4
        cutlass::float_e2m1_t,           // ElementOutput = FP4 E2M1
        float,                            // ElementCompute = float
        cutlass::float_ue8m0_t,          // ElementBlockScaleFactor = E8M0
        cutlass::layout::RowMajor,       // GmemLayoutTagScalefactor (row-major SFD)
        float                             // ElementBias = float32 per-col
    >;

    using CollectiveEpilogue =
        typename cutlass::epilogue::collective::CollectiveBuilder<
            ArchTag, OperatorClass,
            PerSmTileShape_MNK, ClusterShape,
            cutlass::epilogue::collective::EpilogueTileAuto,
            ElementAccumulator, ElementCompute,
            ElementC, LayoutCTag, AlignmentC,
            ElementD, LayoutDTag, AlignmentD,
            cutlass::epilogue::collective::EpilogueScheduleAuto,
            FusionOperation
        >::CollectiveOp;

    using CollectiveMainloop =
        typename cutlass::gemm::collective::CollectiveBuilder<
            ArchTag, OperatorClass,
            ElementA, LayoutATag, AlignmentA,
            ElementB, LayoutBTag, AlignmentB,
            ElementAccumulator,
            MmaTileShape, ClusterShape,
            cutlass::gemm::collective::StageCountAutoCarveout<
                static_cast<int>(sizeof(typename CollectiveEpilogue::SharedStorage))>,
            cutlass::gemm::collective::KernelScheduleAuto
        >::CollectiveOp;

    using GemmKernel =
        cutlass::gemm::kernel::GemmUniversal<
            Shape<int, int, int, int>,
            CollectiveMainloop,
            CollectiveEpilogue,
            void
        >;

    using Gemm = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;
};

// =============================================================================
// CUTLASS GEMM Configuration: MXFP4 input → plain FP4 quantized output (no activation)
//
// C.6: Eliminates the BF16 HBM round-trip at layer boundaries where no activation
// is applied between linear layers (e.g., the second linear in an MLP, attention
// projections). In those cases the current pipeline is:
//   GEMM → BF16 HBM write → BF16 read → quantize → FP4 HBM write
// With fp4_gemm_fp4_out:
//   GEMM → FP4 HBM write (single fused kernel)
//
// Uses LinCombPerColBiasBlockScaleFactor (no activation, per-column bias):
//   same as the GELU epilogue but without the activation function template param.
// =============================================================================

template <
    typename MmaTileShape,
    typename ClusterShape,
    typename PerSmTileShape_MNK,
    typename ArchTag
>
struct MXFP4FP4OutGemm {
    using ElementA = cutlass::mx_float4_t<cutlass::float_e2m1_t>;
    using ElementB = cutlass::mx_float4_t<cutlass::float_e2m1_t>;
    using ElementC = float;                     // Unused (beta=0); needed by builder
    using ElementD = cutlass::float_e2m1_t;    // FP4 E2M1 output
    using ElementSFD = cutlass::float_ue8m0_t; // E8M0 output scales
    using ElementAccumulator = float;
    using ElementCompute = float;
    using ElementBias = float;                  // float32 per-column bias

    using LayoutATag = cutlass::layout::RowMajor;
    using LayoutBTag = cutlass::layout::ColumnMajor;
    using LayoutCTag = cutlass::layout::RowMajor;
    using LayoutDTag = cutlass::layout::RowMajor;

    static constexpr int AlignmentA = 128;
    static constexpr int AlignmentB = 128;
    static constexpr int AlignmentC = 128 / cutlass::sizeof_bits<ElementC>::value;
    static constexpr int AlignmentD = 128 / cutlass::sizeof_bits<ElementD>::value;

    using OperatorClass = cutlass::arch::OpClassBlockScaledTensorOp;

    // Plain (no activation) per-col bias + FP4 output with E8M0 scales
    using FusionOperation = cutlass::epilogue::fusion::LinCombPerColBiasBlockScaleFactor<
        32,                               // SFVecSize = 32 for MXFP4
        cutlass::float_e2m1_t,           // ElementOutput = FP4 E2M1
        float,                            // ElementCompute = float
        cutlass::float_ue8m0_t,          // ElementBlockScaleFactor = E8M0
        cutlass::layout::RowMajor,       // GmemLayoutTagScalefactor
        float                             // ElementBias = float32 per-col
    >;

    using CollectiveEpilogue =
        typename cutlass::epilogue::collective::CollectiveBuilder<
            ArchTag, OperatorClass,
            PerSmTileShape_MNK, ClusterShape,
            cutlass::epilogue::collective::EpilogueTileAuto,
            ElementAccumulator, ElementCompute,
            ElementC, LayoutCTag, AlignmentC,
            ElementD, LayoutDTag, AlignmentD,
            cutlass::epilogue::collective::EpilogueScheduleAuto,
            FusionOperation
        >::CollectiveOp;

    using CollectiveMainloop =
        typename cutlass::gemm::collective::CollectiveBuilder<
            ArchTag, OperatorClass,
            ElementA, LayoutATag, AlignmentA,
            ElementB, LayoutBTag, AlignmentB,
            ElementAccumulator,
            MmaTileShape, ClusterShape,
            cutlass::gemm::collective::StageCountAutoCarveout<
                static_cast<int>(sizeof(typename CollectiveEpilogue::SharedStorage))>,
            cutlass::gemm::collective::KernelScheduleAuto
        >::CollectiveOp;

    using GemmKernel =
        cutlass::gemm::kernel::GemmUniversal<
            Shape<int, int, int, int>,
            CollectiveMainloop,
            CollectiveEpilogue,
            void
        >;

    using Gemm = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;
};

#if defined(MXFP4_SM_ARCH) && (MXFP4_SM_ARCH >= 1200)
struct MXFP4FP4OutGemmSm120 {
    using ElementA = cutlass::mx_float4_t<cutlass::float_e2m1_t>;
    using ElementB = cutlass::mx_float4_t<cutlass::float_e2m1_t>;
    using ElementC = float;
    using ElementD = cutlass::float_e2m1_t;
    using ElementSFD = cutlass::float_ue8m0_t;
    using ElementAccumulator = float;
    using ElementCompute = float;
    using ElementBias = float;

    using LayoutATag = cutlass::layout::RowMajor;
    using LayoutBTag = cutlass::layout::ColumnMajor;
    using LayoutCTag = cutlass::layout::RowMajor;
    using LayoutDTag = cutlass::layout::RowMajor;

    static constexpr int AlignmentA = 32;
    static constexpr int AlignmentB = 32;
    static constexpr int AlignmentC = 128 / cutlass::sizeof_bits<ElementC>::value;
    static constexpr int AlignmentD = 128 / cutlass::sizeof_bits<ElementD>::value;

    using ArchTag = cutlass::arch::Sm120;
    using OperatorClass = cutlass::arch::OpClassBlockScaledTensorOp;
    using ThreadBlockShape = Shape<_128, _128, _128>;
    using ClusterShape = Shape<_1, _1, _1>;

    using FusionOperation = cutlass::epilogue::fusion::LinCombPerColBiasBlockScaleFactor<
        32,
        cutlass::float_e2m1_t,
        float,
        cutlass::float_ue8m0_t,
        cutlass::layout::RowMajor,
        float
    >;

    using CollectiveEpilogue =
        typename cutlass::epilogue::collective::CollectiveBuilder<
            ArchTag, OperatorClass,
            ThreadBlockShape, ClusterShape,
            cutlass::epilogue::collective::EpilogueTileAuto,
            ElementAccumulator, ElementCompute,
            ElementC, LayoutCTag, AlignmentC,
            ElementD, LayoutDTag, AlignmentD,
            cutlass::epilogue::collective::EpilogueScheduleAuto,
            FusionOperation
        >::CollectiveOp;

    using CollectiveMainloop =
        typename cutlass::gemm::collective::CollectiveBuilder<
            ArchTag, OperatorClass,
            ElementA, LayoutATag, AlignmentA,
            ElementB, LayoutBTag, AlignmentB,
            ElementAccumulator,
            ThreadBlockShape, ClusterShape,
            cutlass::gemm::collective::StageCountAutoCarveout<
                static_cast<int>(sizeof(typename CollectiveEpilogue::SharedStorage))>,
            cutlass::gemm::collective::KernelScheduleAuto
        >::CollectiveOp;

    using GemmKernel =
        cutlass::gemm::kernel::GemmUniversal<
            Shape<int, int, int, int>,
            CollectiveMainloop,
            CollectiveEpilogue,
            void
        >;

    using Gemm = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;
};
#endif  // MXFP4_SM_ARCH >= 1200 (MXFP4FP4OutGemmSm120)

#if defined(MXFP4_SM_ARCH) && (MXFP4_SM_ARCH >= 1200)
struct MXFP4GeluFP4OutGemmSm120 {
    using ElementA = cutlass::mx_float4_t<cutlass::float_e2m1_t>;
    using ElementB = cutlass::mx_float4_t<cutlass::float_e2m1_t>;
    using ElementC = float;
    using ElementD = cutlass::float_e2m1_t;
    using ElementSFD = cutlass::float_ue8m0_t;
    using ElementAccumulator = float;
    using ElementCompute = float;
    using ElementBias = float;

    using LayoutATag = cutlass::layout::RowMajor;
    using LayoutBTag = cutlass::layout::ColumnMajor;
    using LayoutCTag = cutlass::layout::RowMajor;
    using LayoutDTag = cutlass::layout::RowMajor;

    static constexpr int AlignmentA = 32;
    static constexpr int AlignmentB = 32;
    static constexpr int AlignmentC = 128 / cutlass::sizeof_bits<ElementC>::value;
    static constexpr int AlignmentD = 128 / cutlass::sizeof_bits<ElementD>::value;

    using ArchTag = cutlass::arch::Sm120;
    using OperatorClass = cutlass::arch::OpClassBlockScaledTensorOp;
    using ThreadBlockShape = Shape<_128, _128, _128>;
    using ClusterShape = Shape<_1, _1, _1>;

    using FusionOperation = cutlass::epilogue::fusion::LinCombPerColBiasEltActBlockScaleFactor<
        cutlass::epilogue::thread::GELU_taylor,
        32,
        cutlass::float_e2m1_t,
        float,
        cutlass::float_ue8m0_t,
        cutlass::layout::RowMajor,
        float
    >;

    using CollectiveEpilogue =
        typename cutlass::epilogue::collective::CollectiveBuilder<
            ArchTag, OperatorClass,
            ThreadBlockShape, ClusterShape,
            cutlass::epilogue::collective::EpilogueTileAuto,
            ElementAccumulator, ElementCompute,
            ElementC, LayoutCTag, AlignmentC,
            ElementD, LayoutDTag, AlignmentD,
            cutlass::epilogue::collective::EpilogueScheduleAuto,
            FusionOperation
        >::CollectiveOp;

    using CollectiveMainloop =
        typename cutlass::gemm::collective::CollectiveBuilder<
            ArchTag, OperatorClass,
            ElementA, LayoutATag, AlignmentA,
            ElementB, LayoutBTag, AlignmentB,
            ElementAccumulator,
            ThreadBlockShape, ClusterShape,
            cutlass::gemm::collective::StageCountAutoCarveout<
                static_cast<int>(sizeof(typename CollectiveEpilogue::SharedStorage))>,
            cutlass::gemm::collective::KernelScheduleAuto
        >::CollectiveOp;

    using GemmKernel =
        cutlass::gemm::kernel::GemmUniversal<
            Shape<int, int, int, int>,
            CollectiveMainloop,
            CollectiveEpilogue,
            void
        >;

    using Gemm = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;
};
#endif  // MXFP4_SM_ARCH >= 1200

// =============================================================================
// Persistent GEMM state
//
// cudaMalloc/cudaFree are synchronizing operations (~200μs each).
// Calling them on every fp4_gemm invocation (6 times per training step)
// adds ~1.2ms per step. We persist the workspace and cache workspace_size
// + the initialized Gemm object per (M, K, N) so that repeated calls with
// the same dimensions only call gemm.run() — no re-initialization overhead.
// =============================================================================

#include <unordered_map>
#include <cstdint>

// Persistent workspace
static void*  g_gemm_workspace      = nullptr;
static size_t g_gemm_workspace_size = 0;

static void* ensure_gemm_workspace(size_t required_size) {
    if (required_size == 0) return nullptr;
    if (required_size <= g_gemm_workspace_size) return g_gemm_workspace;

    if (g_gemm_workspace) cudaFree(g_gemm_workspace);

    cudaError_t err = cudaMalloc(&g_gemm_workspace, required_size);
    if (err != cudaSuccess) {
        g_gemm_workspace      = nullptr;
        g_gemm_workspace_size = 0;
        throw std::runtime_error(
            std::string("cudaMalloc failed for GEMM workspace: ") +
            cudaGetErrorString(err));
    }
    g_gemm_workspace_size = required_size;
    return g_gemm_workspace;
}

// Workspace-size cache: avoids calling Gemm::get_workspace_size() every call.
// Key = packed (M, K, N) — dimensions are bounded well within 21 bits each.
struct MKNHash {
    size_t operator()(uint64_t key) const {
        key = (key ^ (key >> 30)) * 0xbf58476d1ce4e5b9ULL;
        key = (key ^ (key >> 27)) * 0x94d049bb133111ebULL;
        return key ^ (key >> 31);
    }
};

// Workspace bytes per (M, K, N) for fp4_gemm: one table per kernel type (a
// static in fp4_gemm_impl), since two kernels can need different workspace
// for the same shape and a table shared between variants could hand one
// kernel another's, smaller, size. A change of the tile order bumps the
// generation, which retires every table's entries.
static int g_workspace_generation = 0;

static inline uint64_t mkn_key(int M, int K, int N) {
    return ((uint64_t)(uint32_t)M << 42) ^
           ((uint64_t)(uint32_t)K << 21) ^
           ((uint64_t)(uint32_t)N);
}

// =============================================================================
// Tile order (fp4_gemm only)
//
// The persistent tile scheduler hands output tiles to the clusters in raster
// order, along M or along N; CUTLASS's heuristic picks along M when the
// output has more tile columns than rows and along N otherwise. With the
// swizzle at 1 (CUTLASS's default) consecutive tiles walk one whole tile row
// or column, so every operand panel on the other side is read once per row:
// at width 8192 the MLP's up-projection weight is 128 MiB of FP4, and the
// activations of a 32768-row call are as large. A swizzle of S walks S rows
// (or columns) together, so each panel read serves S tiles back to back.
//
// Only the order changes. Each output tile is computed by the same main loop
// over the same K blocks, so the result is bit-identical in every setting
// (tests/test_fp4_gemm_schedule.py).
//
//   raster   0 CUTLASS's heuristic (default), 1 along M, 2 along N
//   swizzle  1 (default), 2, 4, 8 or 16
//
// MXFP4_GEMM_RASTER=heuristic|m|n and MXFP4_GEMM_SWIZZLE=<n> set them at
// start; fp4_gemm_set_schedule at run time. The defaults leave CUTLASS's own
// arguments untouched.
// =============================================================================
static int g_gemm_raster = -1;    // -1: not read from the environment yet
static int g_gemm_swizzle = -1;

static const char* const kGemmRasterNames[] = {"heuristic", "m", "n"};

extern "C" int fp4_gemm_raster_from_name(const char* name) {
    for (int i = 0; i < 3; ++i) {
        if (std::strcmp(name, kGemmRasterNames[i]) == 0) return i;
    }
    return -1;
}

extern "C" const char* fp4_gemm_raster_name(int r) {
    return (r >= 0 && r < 3) ? kGemmRasterNames[r] : "?";
}

static bool gemm_swizzle_valid(int s) {
    return s == 1 || s == 2 || s == 4 || s == 8 || s == 16;
}

extern "C" void fp4_gemm_set_schedule(int raster, int swizzle) {
    if (raster < 0 || raster > 2) {
        throw std::runtime_error("fp4_gemm_set_schedule: raster must be 0 (heuristic), 1 (m) or 2 (n)");
    }
    if (!gemm_swizzle_valid(swizzle)) {
        throw std::runtime_error("fp4_gemm_set_schedule: swizzle must be 1, 2, 4, 8 or 16");
    }
    if (raster != g_gemm_raster || swizzle != g_gemm_swizzle) {
        // The workspace a shape needs is sized from these arguments too.
        ++g_workspace_generation;
    }
    g_gemm_raster = raster;
    g_gemm_swizzle = swizzle;
}

extern "C" void fp4_gemm_schedule(int* raster, int* swizzle) {
    if (g_gemm_raster < 0) {
        const char* r_env = std::getenv("MXFP4_GEMM_RASTER");
        const char* s_env = std::getenv("MXFP4_GEMM_SWIZZLE");
        const int r = (r_env && *r_env) ? fp4_gemm_raster_from_name(r_env) : 0;
        if (r < 0) {
            throw std::runtime_error(std::string("MXFP4_GEMM_RASTER: unknown order '") + r_env +
                                     "' (heuristic, m, n)");
        }
        const int s = (s_env && *s_env) ? std::atoi(s_env) : 1;
        if (!gemm_swizzle_valid(s)) {
            throw std::runtime_error(std::string("MXFP4_GEMM_SWIZZLE: '") + (s_env ? s_env : "") +
                                     "' is not 1, 2, 4, 8 or 16");
        }
        fp4_gemm_set_schedule(r, s);
    }
    *raster = g_gemm_raster;
    *swizzle = g_gemm_swizzle;
}

template <class T, class = void>
struct gemm_scheduler_has_order : std::false_type {};
template <class T>
struct gemm_scheduler_has_order<T, std::void_t<decltype(std::declval<T&>().max_swizzle_size),
                                               decltype(std::declval<T&>().raster_order)>>
    : std::true_type {};

// Writes the selected order into a kernel's scheduler arguments. At the
// defaults it writes nothing, so those kernels run exactly as before.
template <class Arguments>
static void apply_gemm_schedule(Arguments& arguments) {
    int raster = 0, swizzle = 1;
    fp4_gemm_schedule(&raster, &swizzle);
    if (raster == 0 && swizzle == 1) return;
    using SchedulerArguments = std::decay_t<decltype(arguments.scheduler)>;
    if constexpr (gemm_scheduler_has_order<SchedulerArguments>::value) {
        using Order = std::decay_t<decltype(arguments.scheduler.raster_order)>;
        arguments.scheduler.raster_order = raster == 1 ? Order::AlongM
                                         : raster == 2 ? Order::AlongN
                                                       : Order::Heuristic;
        arguments.scheduler.max_swizzle_size = swizzle;
    } else {
        throw std::runtime_error("fp4_gemm: this kernel's tile scheduler takes no raster order or swizzle");
    }
}

// Tile shape is dispatched on K, from a measured sweep at the real training
// shapes (scripts/bench_fp4_gemm_configs.cu, B200, ratio vs cuBLAS BF16 on the
// same shape in-process):
//
//   shape                    K       <256,256,256>  <256,128,256>  <256,256,128>
//   fwd     [65536,8192]      8192      1.84x          2.25x          2.15x
//   grad_in [65536,28672]    28672      2.35x          2.46x          2.88x
//   grad_wt [28672,65536]    65536      2.43x          2.54x          3.03x
//
// <256,256,256> -- what this file used for every shape -- was worst everywhere.
// Deep K prefers the shallower 128-deep K tile; shallow K prefers the narrower
// 128-wide N tile. Narrowing N further to 64 collapses to 0.71x, so there is a
// cliff just past the good config and this is not a "smaller is better" trend.
//
// Also measured and rejected: cluster <2,2,1> and <2,4,1> were monotonically
// worse than <2,1,1> despite <2,4,1> being what NVIDIA's own narrow-precision
// example uses, and KernelScheduleAuto already resolves to the 2SM schedule
// (explicit 2Sm was identical to three decimals). Do not re-litigate those
// without re-running the sweep.
// Companion to the above: how many workspace bytes the shape needs. initialize()
// calls initialize_workspace() on every GEMM, which memsets that buffer, so a
// large number here is a per-call cost the standalone bench does not pay --
// it initializes once and then times run() alone.
static void log_gemm_workspace(int M, int K, int N, size_t bytes) {
    static const bool on = (std::getenv("MXFP4_GEMM_VERBOSE") != nullptr);
    if (!on) return;
    static std::set<std::tuple<int,int,int>> seen;
    static std::mutex mu;
    std::lock_guard<std::mutex> lock(mu);
    if (seen.insert(std::make_tuple(M, K, N)).second) {
        std::fprintf(stderr, "[mxfp4]   workspace = %zu bytes\n", bytes);
        std::fflush(stderr);
    }
}

// CUTLASS returns a status enum and nothing else, so a bare "initialization
// failed" gives no way to distinguish the two things that actually produce
// kErrorInternal there. Both come out of the same cudaFuncSetAttribute call:
//
//   1. the tile needs more shared memory than the device allows, or
//   2. the binary contains no device code for this GPU's architecture, so the
//      kernel symbol exists on the host but cannot be launched.
//
// (2) reports as "invalid device function" from cudaFuncGetAttributes, and is
// invisible from the status alone -- it looks exactly like (1). Query both.
template <class Gemm>
static std::string gemm_error_message(const char* what, cutlass::Status status,
                                      int M, int K, int N) {
    const size_t need_smem = sizeof(typename Gemm::GemmKernel::SharedStorage);
    int device = 0, max_smem = 0;
    cudaGetDevice(&device);
    cudaDeviceGetAttribute(&max_smem, cudaDevAttrMaxSharedMemoryPerBlockOptin,
                           device);

    // Clear first. Every CUDA call returns a *pending* error if one is set, so
    // probing without clearing just reads back whatever CUTLASS already failed
    // with and leaves the output struct untouched -- which reads as "the kernel
    // has no device code" whatever the real cause was.
    cudaGetLastError();

    cudaFuncAttributes attr{};
    const void* kernel_ptr = reinterpret_cast<const void*>(
        &cutlass::device_kernel<typename Gemm::GemmKernel>);
    const cudaError_t ferr = cudaFuncGetAttributes(&attr, kernel_ptr);
    cudaGetLastError();

    // The same call initialize() makes, so its failure is reproduced here rather
    // than inferred: CUTLASS clears the error before returning kErrorInternal.
    const cudaError_t serr = cudaFuncSetAttribute(
        kernel_ptr, cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(need_smem));
    cudaGetLastError();

    char buf[768];
    std::snprintf(buf, sizeof(buf),
                  "CUTLASS GEMM %s (%s) for M=%d K=%d N=%d; "
                  "kernel needs %zu B shared memory, device allows %d B; "
                  "kernel lookup: %s (compiled for sm_%d); "
                  "setSmemAttr: %s%s",
                  what, cutlass::cutlassGetStatusString(status), M, K, N,
                  need_smem, max_smem,
                  cudaGetErrorString(ferr),
                  attr.binaryVersion,
                  cudaGetErrorString(serr),
                  (ferr == cudaErrorInvalidDeviceFunction)
                      ? " -- no device code for this GPU; check the gencode flags"
                      : (need_smem > static_cast<size_t>(max_smem)
                             ? " -- the tile is too large for this GPU" : ""));
    return std::string(buf);
}

// beta != 0 computes D = A*B + beta*C in place (C and D are the same buffer):
// the epilogue loads each output tile's current contents and adds the FP32
// accumulator to it before the single BF16 rounding. With beta == 0 the
// epilogue's runtime check skips that load, so the plain product is unchanged.
// The storage type behind a GEMM operand: mx_float4_t<float_e2m1_t> (the
// sm_100/sm_120 builders' tag) names it as DataType; the sm_103 builder takes
// float_e2m1_t itself.
template <class T, class = void>
struct fp4_operand_storage { using type = T; };
template <class T>
struct fp4_operand_storage<T, std::void_t<typename T::DataType>> { using type = typename T::DataType; };

template <class GemmConfig>
static void fp4_gemm_impl(
    const void* A_fp4, const void* B_fp4,
    const void* scales_A, const void* scales_B,
    void* C_bf16, int M, int K, int N, cudaStream_t stream, float beta = 0.0f
) {
    using Gemm = typename GemmConfig::Gemm;

    // Type aliases
    // mx_float4_t is a tag type; the mainloop Arguments ptr_A/ptr_B use DataType (float_e2m1_t)
    using ElementA   = typename fp4_operand_storage<typename GemmConfig::ElementA>::type;  // float_e2m1_t
    using ElementB   = typename fp4_operand_storage<typename GemmConfig::ElementB>::type;  // float_e2m1_t
    using ElementD   = typename GemmConfig::ElementD;
    // A kernel built without a source operand (ElementC = void) still takes a
    // C pointer in its arguments, typed as D; it is never read.
    constexpr bool has_C = !std::is_void_v<typename GemmConfig::ElementC>;
    using ElementC   = std::conditional_t<has_C, typename GemmConfig::ElementC, ElementD>;
    if (!has_C && beta != 0.0f) {
        throw std::runtime_error("fp4_gemm: this kernel has no source operand (beta must be 0)");
    }
    using ElementSFA = cutlass::float_ue8m0_t;  // E8M0 scales for mx_float4_t
    using ElementSFB = cutlass::float_ue8m0_t;

    using StrideA = typename Gemm::GemmKernel::StrideA;
    using StrideB = typename Gemm::GemmKernel::StrideB;
    using StrideC = typename Gemm::GemmKernel::StrideC;
    using StrideD = typename Gemm::GemmKernel::StrideD;

    using Sm1xxBlkScaledConfig =
        typename Gemm::GemmKernel::CollectiveMainloop::Sm1xxBlkScaledConfig;

    // Row-major A (M×K): stride K across columns, batch stride M*K.
    // Widen before multiplying: M*K in int overflows past ~2.1e9 elements, which
    // a 70B FFN reaches at 131072 tokens (131072 x 28672 = 3.76e9). The wrapped
    // negative value reads as a huge uint64 inside CUTLASS and trips
    // `gmem_prob_stride[2] < (1 << 40)` in the TMA descriptor rather than
    // failing here.
    StrideA stride_A{int64_t(K), cute::_1{}, int64_t(M) * K};
    // Column-major B (K×N): stride K across columns, batch stride N*K
    StrideB stride_B{int64_t(K), cute::_1{}, int64_t(N) * K};
    // Row-major C, D (M×N): stride N across columns, batch stride M*N
    StrideC stride_C{int64_t(N), cute::_1{}, int64_t(M) * N};
    StrideD stride_D{int64_t(N), cute::_1{}, int64_t(M) * N};

    auto layout_SFA = Sm1xxBlkScaledConfig::tile_atom_to_shape_SFA(
        cute::make_shape(M, N, K, 1));
    auto layout_SFB = Sm1xxBlkScaledConfig::tile_atom_to_shape_SFB(
        cute::make_shape(M, N, K, 1));

    // Construct arguments directly — avoids helper-template type indirection
    // that causes "cannot convert Arguments" errors on sm_120 (CUTLASS example 79a pattern)
    typename Gemm::Arguments arguments{
        cutlass::gemm::GemmUniversalMode::kGemm,
        {M, N, K, 1},  // Problem shape
        {   // Mainloop arguments (data + scale factors)
            static_cast<ElementA const*>(A_fp4),      stride_A,
            static_cast<ElementB const*>(B_fp4),      stride_B,
            static_cast<ElementSFA const*>(scales_A), layout_SFA,
            static_cast<ElementSFB const*>(scales_B), layout_SFB
        },
        {   // Epilogue arguments (C input + D output)
            {1.0f, beta},  // D = alpha * (A*B) + beta * C
            has_C ? static_cast<ElementC const*>(C_bf16) : nullptr, stride_C,
            static_cast<ElementD*>(C_bf16),        stride_D
        },
        gemm_hardware_info<GemmConfig>()   // default-constructed except for static grids
    };
    apply_gemm_schedule(arguments);

    // Use persistent workspace — avoids cudaMalloc/cudaFree per call.
    // Cache workspace_size per (M,K,N) — get_workspace_size() involves template
    // instantiation overhead and is not free; cache avoids it on repeated calls.
    // One table per kernel type (this template's instantiation), see above.
    static std::unordered_map<uint64_t, std::pair<size_t, int>, MKNHash> workspace_sizes;
    uint64_t key = mkn_key(M, K, N);
    auto it = workspace_sizes.find(key);
    size_t workspace_size;
    if (it == workspace_sizes.end() || it->second.second != g_workspace_generation) {
        workspace_size = Gemm::get_workspace_size(arguments);
        workspace_sizes[key] = {workspace_size, g_workspace_generation};
    } else {
        workspace_size = it->second.first;
    }
    void* workspace = ensure_gemm_workspace(workspace_size);
    log_gemm_workspace(M, K, N, workspace_size);

    Gemm gemm;
    cutlass::Status status;

    status = gemm.can_implement(arguments);
    if (status != cutlass::Status::kSuccess) {
        throw std::runtime_error(
            gemm_error_message<Gemm>("cannot implement with given parameters",
                                     status, M, K, N));
    }

    // initialize() is where a tile that is too wide for the part fails, and it
    // fails *after* can_implement() has passed: raising the dynamic shared
    // memory cap is a cudaFuncSetAttribute call, and the device limit is not
    // part of what can_implement() checks. Consumer Blackwell has far less
    // shared memory per SM than B200, so a tile tuned on B200 lands here rather
    // than in can_implement(). Report both numbers or the failure is opaque.
    status = gemm.initialize(arguments, workspace, stream);
    if (status != cutlass::Status::kSuccess) {
        throw std::runtime_error(
            gemm_error_message<Gemm>("initialization failed", status, M, K, N));
    }

    status = gemm.run(stream);
    if (status != cutlass::Status::kSuccess) {
        throw std::runtime_error(
            gemm_error_message<Gemm>("execution failed", status, M, K, N));
    }
}

// Reports which tile config a shape actually lands on. The breakdown in
// scripts/profile_layer_breakdown.py measured in-situ GEMM times matching the
// old <256,256,256> numbers rather than the dispatched tiles, so "is the
// dispatch doing what the source says" needed to be observable rather than
// inferred. Once per unique shape, stderr, off unless MXFP4_GEMM_VERBOSE is set.
//
//   MXFP4_GEMM_VERBOSE=1 python scripts/profile_layer_breakdown.py --size 70B
static void log_gemm_config(const char* which, int M, int K, int N) {
    static const bool on = (std::getenv("MXFP4_GEMM_VERBOSE") != nullptr);
    if (!on) return;
    static std::set<std::tuple<int,int,int>> seen;
    static std::mutex mu;
    std::lock_guard<std::mutex> lock(mu);
    if (seen.insert(std::make_tuple(M, K, N)).second) {
        std::fprintf(stderr, "[mxfp4] fp4_gemm M=%d K=%d N=%d -> %s\n", M, K, N, which);
        std::fflush(stderr);
    }
}

extern "C" void fp4_gemm_axpy(
    const void* A_fp4, const void* B_fp4,
    const void* scales_A, const void* scales_B,
    void* C_bf16, int M, int K, int N, float beta, cudaStream_t stream);

// Which build of the B200 GEMM runs (see MXFP4GemmSm100Variant). Same
// arithmetic in every one: the main loop and the FP32 -> BF16 conversion do
// not change, only how the epilogue stages its tiles and how much of the SM
// the kernel holds.
//
//   0 default  C + D, TMA epilogue, as many stages as fit: the kernel every
//              earlier measurement used.
//   1 nosrc    beta == 0 runs a kernel built without the C path (two more
//              main-loop stages, 176 registers); beta != 0 runs default.
//   2 lean4    direct epilogue, 4 main-loop stages: 72 KB of shared memory,
//              96 registers (166 with C). Leaves room on the SM for other
//              kernels' CTAs.
//   3 lean8    the same with 8 stages (144 KB).
//   4 direct   direct epilogue, as many stages as fit (12).
//   5 lean8s   lean8 with the static tile scheduler: no CTA waits to be
//              launched, so other streams' kernels can start beside it, and
//              88 KB of shared memory and 41k registers are free for them.
//              Elementwise kernels overlap with it, the dual quantizer does
//              not.
//   6 lean6s   the same with 6 stages (125 KB free): the quantizer overlaps
//              too, and the main loop starves.
//   7 directs  direct with the static tile scheduler (shared memory full).
//   8 nosrcd   the fastest kernel the sweep measured for each case: nosrc for
//              beta == 0, the direct epilogue (with C) for accumulation. In
//              the step it equals nosrc without gradient sinks (1136.9 vs
//              1135.6 ms): it makes sinks break even, no more.
//   9 ultra    B300 (sm_103a) only: MXFP4GemmSm103Ultra, the B300 FP4 main
//              loop, direct epilogue (see its comment: identical outputs at
//              every shape measured, 1.15-1.18x nosrc on B300).
//  10 ultratma the same main loop with the TMA epilogue (no faster than nosrc).
//
// MXFP4_GEMM_VARIANT=<name> selects one at start; fp4_gemm_set_variant at run
// time. Consumer Blackwell has one kernel and accepts only "default". Variants
// 0-8 are the same sm_100 kernels on B200 and B300.
static const char* const kGemmVariantNames[] = {"default", "nosrc", "lean4", "lean8", "direct",
                                                "lean8s", "lean6s", "directs", "nosrcd", "ultra",
                                                "ultratma"};
static constexpr int kGemmVariants = 11;
static constexpr int kGemmVariantUltra = 9;
static constexpr int kGemmVariantUltraTma = 10;
static int g_gemm_variant = -1;

extern "C" int fp4_gemm_variant_from_name(const char* name) {
    for (int i = 0; i < kGemmVariants; ++i) {
        if (std::strcmp(name, kGemmVariantNames[i]) == 0) return i;
    }
    return -1;
}

extern "C" const char* fp4_gemm_variant_name(int v) {
    return (v >= 0 && v < kGemmVariants) ? kGemmVariantNames[v] : "?";
}

extern "C" void fp4_gemm_set_variant(int v) {
    if (v < 0 || v >= kGemmVariants) {
        throw std::runtime_error("fp4_gemm_set_variant: unknown variant");
    }
#if defined(MXFP4_SM_ARCH) && (MXFP4_SM_ARCH >= 1200)
    if (v != 0) {
        throw std::runtime_error(
            "fp4_gemm_set_variant: only \"default\" exists on consumer Blackwell (sm_120)");
    }
#endif
#if !(defined(MXFP4_SM_ARCH) && (MXFP4_SM_ARCH == 1030))
    if (v == kGemmVariantUltra || v == kGemmVariantUltraTma) {
        throw std::runtime_error(
            std::string("fp4_gemm_set_variant: \"") + kGemmVariantNames[v] +
            "\" is the B300 kernel and needs an sm_103a build");
    }
#endif
    g_gemm_variant = v;
}

extern "C" int fp4_gemm_variant() {
    if (g_gemm_variant < 0) {
        const char* env = std::getenv("MXFP4_GEMM_VARIANT");
        int v = (env && *env) ? fp4_gemm_variant_from_name(env) : 0;
        if (v < 0) {
            throw std::runtime_error(std::string("MXFP4_GEMM_VARIANT: unknown variant '") + env +
                                     "' (default, nosrc, lean4, lean8, direct, lean8s, "
                                     "lean6s, directs, nosrcd, ultra, ultratma)");
        }
        fp4_gemm_set_variant(v);
    }
    return g_gemm_variant;
}

extern "C" void fp4_gemm(
    const void* A_fp4,        // [M×K packed] MXFP4 data
    const void* B_fp4,        // [K×N packed] MXFP4 data
    const void* scales_A,     // [num_blocks_A] E8M0 scales
    const void* scales_B,     // [num_blocks_B] E8M0 scales
    void* C_bf16,             // [M×N] output in BF16
    int M,
    int K,
    int N,
    cudaStream_t stream
) {
    fp4_gemm_axpy(A_fp4, B_fp4, scales_A, scales_B, C_bf16, M, K, N, 0.0f, stream);
}

// C = A*B + beta*C, in place. beta = 1 accumulates a product into an existing
// BF16 buffer -- gradient accumulation across micro-batches without a separate
// read-add-write pass over the weight-sized gradient. beta = 0 is fp4_gemm.
extern "C" void fp4_gemm_axpy(
    const void* A_fp4,
    const void* B_fp4,
    const void* scales_A,
    const void* scales_B,
    void* C_bf16,             // [M×N] BF16, read (beta != 0) and written
    int M,
    int K,
    int N,
    float beta,
    cudaStream_t stream
) {
#if defined(MXFP4_SM_ARCH) && (MXFP4_SM_ARCH >= 1200)
    // sm_120 (RTX 5090): no programmatic multicast, smaller tile for the SMEM
    // budget. The sweep above is sm_100-only, so consumer Blackwell keeps its
    // single config.
    log_gemm_config("Sm120 <128,128,128>", M, K, N);
    fp4_gemm_impl<MXFP4GemmSm120>(A_fp4, B_fp4, scales_A, scales_B,
                                  C_bf16, M, K, N, stream, beta);
#else
    // One tile for every training shape. The K-dispatch that used to live here
    // was chosen off a sweep run on constant operands, which held the part at a
    // boost clock it cannot reach on real data. Re-run with random operands, the
    // ranking changes and <256,256,128> wins everywhere (ms, B200, 65536 tokens):
    //
    //   shape             K       <256,256,256>  <256,128,256>  <256,256,128>
    //   fwd             8192          8.219          7.603          7.527
    //   grad_input     28672          6.700          7.421          6.025
    //   grad_weight    65536          6.588          7.253          5.838
    //
    // <256,128,256> only ever led on the constant-operand sweep. Dispatching on K
    // bought nothing and cost an untestable threshold, so there is no threshold.
    using ArchTag      = cutlass::arch::Sm100;
    using ClusterShape = Shape<_2, _1, _1>;
    using Tile = MXFP4Gemm<Shape<_256, _256, _128>, ClusterShape,
                           Shape<_256, _256, _128>, ArchTag>;
    using Bf16   = cutlass::bfloat16_t;
    using TmaEpi = cutlass::epilogue::collective::EpilogueScheduleAuto;
    using Direct = cutlass::epilogue::NoSmemWarpSpecialized2Sm;
    using Static = cutlass::gemm::StaticPersistentScheduler;
    const int variant = fp4_gemm_variant();
    const bool plain = (beta == 0.0f);
#define MXFP4_RUN_VARIANT(label, ...)                                            \
    do {                                                                         \
        log_gemm_config(label, M, K, N);                                         \
        fp4_gemm_impl<MXFP4GemmSm100Variant<__VA_ARGS__>>(                       \
            A_fp4, B_fp4, scales_A, scales_B, C_bf16, M, K, N, stream, beta);    \
        return;                                                                  \
    } while (0)
    switch (variant) {
        case 1:
            if (plain) MXFP4_RUN_VARIANT("<256,256,128> nosrc", void, TmaEpi, 0);
            break;                                   // beta != 0: the default kernel
        case 2:
            if (plain) MXFP4_RUN_VARIANT("<256,256,128> lean4", void, Direct, 4);
            MXFP4_RUN_VARIANT("<256,256,128> lean4 +C", Bf16, Direct, 4);
        case 3:
            if (plain) MXFP4_RUN_VARIANT("<256,256,128> lean8", void, Direct, 8);
            MXFP4_RUN_VARIANT("<256,256,128> lean8 +C", Bf16, Direct, 8);
        case 4:
            if (plain) MXFP4_RUN_VARIANT("<256,256,128> direct", void, Direct, 0);
            MXFP4_RUN_VARIANT("<256,256,128> direct +C", Bf16, Direct, 0);
        case 5:
            if (plain) MXFP4_RUN_VARIANT("<256,256,128> lean8s", void, Direct, 8, Static);
            MXFP4_RUN_VARIANT("<256,256,128> lean8s +C", Bf16, Direct, 8, Static);
        case 6:
            if (plain) MXFP4_RUN_VARIANT("<256,256,128> lean6s", void, Direct, 6, Static);
            MXFP4_RUN_VARIANT("<256,256,128> lean6s +C", Bf16, Direct, 6, Static);
        case 7:
            if (plain) MXFP4_RUN_VARIANT("<256,256,128> directs", void, Direct, 0, Static);
            MXFP4_RUN_VARIANT("<256,256,128> directs +C", Bf16, Direct, 0, Static);
        case 8:
            if (plain) MXFP4_RUN_VARIANT("<256,256,128> nosrc", void, TmaEpi, 0);
            MXFP4_RUN_VARIANT("<256,256,128> direct +C", Bf16, Direct, 0);
#if defined(MXFP4_SM_ARCH) && (MXFP4_SM_ARCH == 1030)
        // One kernel each, with the C path: beta == 0 skips the load at run time.
        case kGemmVariantUltra:
            log_gemm_config("sm103 ultra <256,256,768> direct", M, K, N);
            fp4_gemm_impl<MXFP4GemmSm103Ultra<cutlass::epilogue::NoSmemWarpSpecialized2Sm>>(
                A_fp4, B_fp4, scales_A, scales_B, C_bf16, M, K, N, stream, beta);
            return;
        case kGemmVariantUltraTma:
            log_gemm_config("sm103 ultra <256,256,768> tma", M, K, N);
            fp4_gemm_impl<MXFP4GemmSm103Ultra<cutlass::epilogue::TmaWarpSpecialized2Sm>>(
                A_fp4, B_fp4, scales_A, scales_B, C_bf16, M, K, N, stream, beta);
            return;
#endif
        default:
            break;
    }
#undef MXFP4_RUN_VARIANT
    log_gemm_config("<256,256,128>", M, K, N);
    fp4_gemm_impl<Tile>(A_fp4, B_fp4, scales_A, scales_B,
                        C_bf16, M, K, N, stream, beta);
#endif
}

extern "C" void fp4_gemm_batched(
    const void* A_fp4,        // [batch×M×K packed]
    const void* B_fp4,        // [batch×K×N packed]
    const void* scales_A,     // [batch×num_blocks_A]
    const void* scales_B,     // [batch×num_blocks_B]
    void* C_bf16,             // [batch×M×N]
    int batch_count,
    int M,
    int K,
    int N,
    cudaStream_t stream
) {
    constexpr int BLOCK_SIZE = 32;

    // Compute sizes
    const uint8_t* A_ptr = static_cast<const uint8_t*>(A_fp4);
    const uint8_t* B_ptr = static_cast<const uint8_t*>(B_fp4);
    const uint8_t* scales_A_ptr = static_cast<const uint8_t*>(scales_A);
    const uint8_t* scales_B_ptr = static_cast<const uint8_t*>(scales_B);
    __nv_bfloat16* C_ptr = static_cast<__nv_bfloat16*>(C_bf16);

    // Note: MXFP4 is packed as 2 elements per byte (4 bits each)
    // But CUTLASS expects unpacked format, so we need to account for that
    int A_packed_size = (M * K + 1) / 2;
    int B_packed_size = (K * N + 1) / 2;
    int num_blocks_A = (M * K + BLOCK_SIZE - 1) / BLOCK_SIZE;
    int num_blocks_B = (K * N + BLOCK_SIZE - 1) / BLOCK_SIZE;

    // Process each batch sequentially
    for (int b = 0; b < batch_count; ++b) {
        fp4_gemm(
            A_ptr + b * A_packed_size,
            B_ptr + b * B_packed_size,
            scales_A_ptr + b * num_blocks_A,
            scales_B_ptr + b * num_blocks_B,
            C_ptr + b * M * N,
            M, K, N,
            stream
        );
    }
}

// =============================================================================
// fp4_gemm_gelu_fp4_out
//
// Fused GEMM + GELU activation + FP4 quantization in a single CUTLASS kernel.
//
// Eliminates BF16 HBM round-trips between GEMM, GELU, and the next layer's
// quantization step. In a standard Transformer MLP block:
//   Before: GEMM→BF16→GELU→BF16→quantize→FP4→GEMM
//   After:  GEMM→GELU→FP4  (single fused kernel)→GEMM
//
// bias: float32 [N] per-column bias (stride {0,1}), or nullptr for no bias.
// D_fp4: packed FP4 output [M*N/2] bytes — 2 FP4 elements per byte.
// scales_D: E8M0 output scales in TMEM swizzle layout (row-major SFD).
//   Buffer size = n_row_blocks * n_col_blocks * 512 bytes where
//   n_row_blocks = (M+127)/128, n_col_blocks = (N/32+3)/4.
//   The output SFD layout is compatible with the next GEMM's SFA layout.
// =============================================================================

// Persistent device scalar {1.0f} required by the epilogue's norm_constant_ptr.
// Avoids cudaMalloc on every call. Lazily allocated on first use.
static float* g_norm_constant_dev = nullptr;

static void ensure_norm_constant() {
    if (g_norm_constant_dev) return;
    float h_one = 1.0f;
    cudaError_t err = cudaMalloc(&g_norm_constant_dev, sizeof(float));
    if (err != cudaSuccess) {
        throw std::runtime_error(
            std::string("cudaMalloc for norm_constant failed: ") +
            cudaGetErrorString(err));
    }
    err = cudaMemcpy(g_norm_constant_dev, &h_one, sizeof(float), cudaMemcpyHostToDevice);
    if (err != cudaSuccess) {
        cudaFree(g_norm_constant_dev);
        g_norm_constant_dev = nullptr;
        throw std::runtime_error(
            std::string("cudaMemcpy for norm_constant failed: ") +
            cudaGetErrorString(err));
    }
}

// Separate workspace-size cache for the GELU+FP4 GEMM variant.
// The GELU epilogue may have a different workspace requirement than the BF16
// epilogue, so we keep a distinct cache to avoid cross-contamination.
static std::unordered_map<uint64_t, size_t, MKNHash> g_gelu_fp4_workspace_size_cache;

extern "C" void fp4_gemm_gelu_fp4_out(
    const void* A_fp4,        // MXFP4 activations [M, K/2 packed] uint8
    const void* B_fp4,        // MXFP4 weights     [N, K/2 packed] uint8 (col-major B)
    const void* scales_A,     // E8M0 scales for A (TMEM swizzle layout)
    const void* scales_B,     // E8M0 scales for B (TMEM swizzle layout)
    void* D_fp4,              // FP4 output [M*N/2] uint8 (packed, 2 per byte)
    void* scales_D,           // E8M0 output scales (TMEM swizzle, row-major SFD)
    const void* bias,         // float32 [N] per-column bias, or nullptr
    int M,
    int K,
    int N,
    cudaStream_t stream
) {
    ensure_norm_constant();

#if defined(MXFP4_SM_ARCH) && (MXFP4_SM_ARCH >= 1200)
    using GemmConfig = MXFP4GeluFP4OutGemmSm120;
#else
    // FP4-output epilogue has ~198KB SharedStorage, leaving no room for a 256^3 mainloop.
    // Use 128^3 + 1x1x1 cluster (same as sm120) to fit within the 256KB SMEM budget.
    using ArchTag            = cutlass::arch::Sm100;
    using ClusterShape       = Shape<_1, _1, _1>;
    using MmaTileShape       = Shape<_128, _128, _128>;
    using PerSmTileShape_MNK = Shape<_128, _128, _128>;
    using GemmConfig = MXFP4GeluFP4OutGemm<MmaTileShape, ClusterShape, PerSmTileShape_MNK, ArchTag>;
#endif
    using Gemm = typename GemmConfig::Gemm;

    using ElementA    = typename GemmConfig::ElementA::DataType;  // float_e2m1_t
    using ElementB    = typename GemmConfig::ElementB::DataType;
    using ElementC    = typename GemmConfig::ElementC;             // float (unused)
    using ElementD    = typename GemmConfig::ElementD;             // float_e2m1_t
    using ElementSFA  = cutlass::float_ue8m0_t;
    using ElementSFB  = cutlass::float_ue8m0_t;
    using ElementSFD  = typename GemmConfig::ElementSFD;           // float_ue8m0_t
    using ElementBias = typename GemmConfig::ElementBias;          // float

    using StrideA = typename Gemm::GemmKernel::StrideA;
    using StrideB = typename Gemm::GemmKernel::StrideB;
    using StrideC = typename Gemm::GemmKernel::StrideC;
    using StrideD = typename Gemm::GemmKernel::StrideD;

    using Sm1xxBlkScaledConfig =
        typename Gemm::GemmKernel::CollectiveMainloop::Sm1xxBlkScaledConfig;

    // Row-major strides (elements, not bytes — CUTLASS handles FP4 packing internally)
    StrideA stride_A{int64_t(K), cute::_1{}, int64_t(M) * K};
    StrideB stride_B{int64_t(K), cute::_1{}, int64_t(N) * K};
    StrideC stride_C{int64_t(N), cute::_1{}, int64_t(M) * N};  // C unused (beta=0)
    StrideD stride_D{int64_t(N), cute::_1{}, int64_t(M) * N};

    auto layout_SFA = Sm1xxBlkScaledConfig::tile_atom_to_shape_SFA(
        cute::make_shape(M, N, K, 1));
    auto layout_SFB = Sm1xxBlkScaledConfig::tile_atom_to_shape_SFB(
        cute::make_shape(M, N, K, 1));

    // Construct GEMM arguments — zero-init epilogue then fill in non-trivial fields.
    // Cannot use brace-list for the full FusionCallbacks::Arguments because it has
    // many named fields; post-hoc member assignment is cleaner and type-safe.
    typename Gemm::Arguments arguments{
        cutlass::gemm::GemmUniversalMode::kGemm,
        {M, N, K, 1},   // Problem shape [M, N, K, L=1]
        {                // Mainloop arguments
            static_cast<ElementA const*>(A_fp4),      stride_A,
            static_cast<ElementB const*>(B_fp4),      stride_B,
            static_cast<ElementSFA const*>(scales_A), layout_SFA,
            static_cast<ElementSFB const*>(scales_B), layout_SFB
        },
        {                // Epilogue arguments (zero-initialized; filled below)
            {},          // FusionCallbacks::Arguments (alpha=1, beta=0, ptrs=null)
            static_cast<ElementC const*>(nullptr), stride_C,
            static_cast<ElementD*>(D_fp4),         stride_D
        }
    };

    // Fill in the epilogue fusion arguments via named member access.
    // alpha=1, beta=0 are already set by default initialization above.
    auto& thr = arguments.epilogue.thread;
    thr.block_scale_factor_ptr = static_cast<ElementSFD*>(scales_D);
    thr.norm_constant_ptr      = g_norm_constant_dev;  // device scalar {1.0f}
    thr.bias_ptr               = static_cast<ElementBias const*>(bias);
    // thr.dBias default = Stride<_0,_1,int64_t>{} = per-column bias (correct for nn.Linear)

    // Persistent workspace — same shared buffer as the BF16 GEMM, grows as needed.
    // Separate size cache to avoid contamination with the BF16 GEMM's workspace size.
    uint64_t key = mkn_key(M, K, N);
    auto it = g_gelu_fp4_workspace_size_cache.find(key);
    size_t workspace_size;
    if (it == g_gelu_fp4_workspace_size_cache.end()) {
        workspace_size = Gemm::get_workspace_size(arguments);
        g_gelu_fp4_workspace_size_cache[key] = workspace_size;
    } else {
        workspace_size = it->second;
    }
    void* workspace = ensure_gemm_workspace(workspace_size);

    Gemm gemm;
    cutlass::Status status;

    status = gemm.can_implement(arguments);
    if (status != cutlass::Status::kSuccess) {
        throw std::runtime_error(
            "CUTLASS GELU+FP4 GEMM cannot implement with given parameters");
    }

    status = gemm.initialize(arguments, workspace, stream);
    if (status != cutlass::Status::kSuccess) {
        throw std::runtime_error("CUTLASS GELU+FP4 GEMM initialization failed");
    }

    status = gemm.run(stream);
    if (status != cutlass::Status::kSuccess) {
        throw std::runtime_error("CUTLASS GELU+FP4 GEMM execution failed");
    }
}

// =============================================================================
// fp4_gemm_fp4_out  (C.6)
//
// Fused FP4×FP4 GEMM + FP4 quantization (no activation) in a single kernel.
//
// Eliminates the BF16 HBM round-trip at layer boundaries where the GEMM output
// is quantized directly without any activation function (e.g., the second MLP
// linear, attention output projection).
//
// Before C.6: GEMM → BF16 HBM write → BF16 read → quantize → FP4 HBM write
// After  C.6: GEMM → FP4 HBM write  (single fused kernel)
//
// bias: float32 [N] per-column bias, or nullptr.
// D_fp4 / scales_D: same layout semantics as fp4_gemm_gelu_fp4_out.
// =============================================================================

static std::unordered_map<uint64_t, size_t, MKNHash> g_fp4_out_workspace_size_cache;

extern "C" void fp4_gemm_fp4_out(
    const void* A_fp4,        // MXFP4 activations [M, K/2 packed] uint8
    const void* B_fp4,        // MXFP4 weights     [N, K/2 packed] uint8 (col-major B)
    const void* scales_A,     // E8M0 scales for A (TMEM swizzle layout)
    const void* scales_B,     // E8M0 scales for B (TMEM swizzle layout)
    void* D_fp4,              // FP4 output [M*N/2] uint8 (packed, 2 per byte)
    void* scales_D,           // E8M0 output scales (TMEM swizzle, row-major SFD)
    const void* bias,         // float32 [N] per-column bias, or nullptr
    int M,
    int K,
    int N,
    cudaStream_t stream
) {
    ensure_norm_constant();

#if defined(MXFP4_SM_ARCH) && (MXFP4_SM_ARCH >= 1200)
    using GemmConfig = MXFP4FP4OutGemmSm120;
#else
    // Same SMEM constraint as GELU: FP4-output epilogue needs ~198KB SharedStorage.
    using ArchTag            = cutlass::arch::Sm100;
    using ClusterShape       = Shape<_1, _1, _1>;
    using MmaTileShape       = Shape<_128, _128, _128>;
    using PerSmTileShape_MNK = Shape<_128, _128, _128>;
    using GemmConfig = MXFP4FP4OutGemm<MmaTileShape, ClusterShape, PerSmTileShape_MNK, ArchTag>;
#endif
    using Gemm = typename GemmConfig::Gemm;

    using ElementA    = typename GemmConfig::ElementA::DataType;
    using ElementB    = typename GemmConfig::ElementB::DataType;
    using ElementC    = typename GemmConfig::ElementC;
    using ElementD    = typename GemmConfig::ElementD;
    using ElementSFA  = cutlass::float_ue8m0_t;
    using ElementSFB  = cutlass::float_ue8m0_t;
    using ElementSFD  = typename GemmConfig::ElementSFD;
    using ElementBias = typename GemmConfig::ElementBias;

    using StrideA = typename Gemm::GemmKernel::StrideA;
    using StrideB = typename Gemm::GemmKernel::StrideB;
    using StrideC = typename Gemm::GemmKernel::StrideC;
    using StrideD = typename Gemm::GemmKernel::StrideD;

    using Sm1xxBlkScaledConfig =
        typename Gemm::GemmKernel::CollectiveMainloop::Sm1xxBlkScaledConfig;

    StrideA stride_A{int64_t(K), cute::_1{}, int64_t(M) * K};
    StrideB stride_B{int64_t(K), cute::_1{}, int64_t(N) * K};
    StrideC stride_C{int64_t(N), cute::_1{}, int64_t(M) * N};
    StrideD stride_D{int64_t(N), cute::_1{}, int64_t(M) * N};

    auto layout_SFA = Sm1xxBlkScaledConfig::tile_atom_to_shape_SFA(
        cute::make_shape(M, N, K, 1));
    auto layout_SFB = Sm1xxBlkScaledConfig::tile_atom_to_shape_SFB(
        cute::make_shape(M, N, K, 1));

    typename Gemm::Arguments arguments{
        cutlass::gemm::GemmUniversalMode::kGemm,
        {M, N, K, 1},
        {
            static_cast<ElementA const*>(A_fp4),      stride_A,
            static_cast<ElementB const*>(B_fp4),      stride_B,
            static_cast<ElementSFA const*>(scales_A), layout_SFA,
            static_cast<ElementSFB const*>(scales_B), layout_SFB
        },
        {
            {},
            static_cast<ElementC const*>(nullptr), stride_C,
            static_cast<ElementD*>(D_fp4),         stride_D
        }
    };

    auto& thr = arguments.epilogue.thread;
    thr.block_scale_factor_ptr = static_cast<ElementSFD*>(scales_D);
    thr.norm_constant_ptr      = g_norm_constant_dev;
    thr.bias_ptr               = static_cast<ElementBias const*>(bias);

    uint64_t key = mkn_key(M, K, N);
    auto it = g_fp4_out_workspace_size_cache.find(key);
    size_t workspace_size;
    if (it == g_fp4_out_workspace_size_cache.end()) {
        workspace_size = Gemm::get_workspace_size(arguments);
        g_fp4_out_workspace_size_cache[key] = workspace_size;
    } else {
        workspace_size = it->second;
    }
    void* workspace = ensure_gemm_workspace(workspace_size);

    Gemm gemm;
    cutlass::Status status;

    status = gemm.can_implement(arguments);
    if (status != cutlass::Status::kSuccess) {
        throw std::runtime_error(
            "CUTLASS FP4-out GEMM cannot implement with given parameters");
    }

    status = gemm.initialize(arguments, workspace, stream);
    if (status != cutlass::Status::kSuccess) {
        throw std::runtime_error("CUTLASS FP4-out GEMM initialization failed");
    }

    status = gemm.run(stream);
    if (status != cutlass::Status::kSuccess) {
        throw std::runtime_error("CUTLASS FP4-out GEMM execution failed");
    }
}
