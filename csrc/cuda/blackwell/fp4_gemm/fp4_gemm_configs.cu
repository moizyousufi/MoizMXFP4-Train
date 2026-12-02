// Copyright (c) 2026 Moiz Yousufi
// SPDX-License-Identifier: Apache-2.0

// Different CUTLASS configurations to test for optimal FP4 GEMM performance
// This file contains multiple configuration variants to benchmark

// Current config (45.7% efficiency):
// MmaTileShape: 256x128x256
// ClusterShape: 2x2x1
// KernelSchedule: Auto
// StageCount: Auto

// Configuration 1: Larger tiles + 2x1 cluster
// Hypothesis: 2x2 cluster might have too much synchronization overhead
#ifdef CONFIG_1
using MmaTileShape = Shape<_256, _256, _256>;  // Larger N tile
using ClusterShape = Shape<_2, _1, _1>;  // Less cluster overhead
using PerSmTileShape_MNK = Shape<_256, _256, _256>;
#endif

// Configuration 2: Explicit 3-stage pipeline
// Hypothesis: Auto might be selecting suboptimal stage count
#ifdef CONFIG_2
using MmaTileShape = Shape<_256, _128, _256>;
using ClusterShape = Shape<_2, _2, _1>;
using PerSmTileShape_MNK = Shape<_256, _128, _256>;
// In CollectiveMainloop, replace:
// cutlass::gemm::collective::StageCountAutoCarveout<...>
// with:
// cute::Int<3>  // 3-stage pipeline
#endif

// Configuration 3: Cooperative kernel schedule
// Hypothesis: KernelScheduleAuto might not select cooperative
#ifdef CONFIG_3
using MmaTileShape = Shape<_256, _128, _256>;
using ClusterShape = Shape<_2, _2, _1>;
using PerSmTileShape_MNK = Shape<_256, _128, _256>;
// In CollectiveMainloop, replace:
// cutlass::gemm::collective::KernelScheduleAuto
// with:
// cutlass::gemm::KernelTmaWarpSpecializedCooperative
#endif

// Configuration 4: No clustering, larger tiles
// Hypothesis: Maybe clustering isn't helping for this problem size
#ifdef CONFIG_4
using MmaTileShape = Shape<_256, _256, _256>;
using ClusterShape = Shape<_1, _1, _1>;
using PerSmTileShape_MNK = Shape<_256, _256, _256>;
#endif

// Configuration 5: Maximum cluster (if supported)
// Hypothesis: More clustering might help
#ifdef CONFIG_5
using MmaTileShape = Shape<_128, _128, _256>;
using ClusterShape = Shape<_2, _2, _1>;  // or _4, _2, _1 if supported
using PerSmTileShape_MNK = Shape<_128, _128, _256>;
#endif

// Configuration 6: Match older working config more closely
// Hypothesis: Maybe smaller tiles with clustering works better
#ifdef CONFIG_6
using MmaTileShape = Shape<_128, _256, _256>;  // Swap M and N
using ClusterShape = Shape<_1, _2, _1>;  // Cluster in N dimension
using PerSmTileShape_MNK = Shape<_128, _256, _256>;
#endif
