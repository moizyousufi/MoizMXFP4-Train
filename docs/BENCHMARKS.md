# Benchmark results

Measured kernel and training-step numbers for the engine, newest first. The
analysis that goes with them is in
[`TRAINING_PERFORMANCE.md`](TRAINING_PERFORMANCE.md).

How to read the records:
- **Each section is a record as of its date.** Where a later result supersedes
  an earlier one, the later section is above it. Words such as "estimated",
  "pending" and "unmeasured" describe that date.
- **The hardware is in each heading**: B200, B300 or an RTX 5090 Laptop GPU.
  Numbers do not transfer between them.
- **Whole-model sections** (those that name 114M, 808M or a model class) were
  measured with an internal, unreleased training project built on this engine.
  Paths that start with `LLM_Project/`, the `b200_*` / `b300_*` archive names
  and commit hashes refer to that project's records and to this engine's
  private development history. They are not in this repository.
- **FFN-block and kernel sections** come from this repository's scripts:
  [`scripts/README.md`](../scripts/README.md) lists them.

## MXFP4 against 8-bit training, part 2: seeds, 0.35B, Transformer Engine, corrected FP8 GEMMs (B200, 2026-12-05)

Record `LLM_Project/benchmarks/20261205_fp8_vs_mxfp4_followup.md`. It checks
the 2026-12-03 comparison below, and three of the checks move its numbers.

**FP8 GEMMs, corrected** (`scripts/bench_gemm_8bit.py`, one layer's GEMMs at
16,384 tokens, each sustained 2.5 s, one B200). The 2026-12-03 numbers cast
unscaled tensors to FP8: ~1e-3 gradients became 67% zeros (8 distinct codes)
and width-8192 weights 14 codes, which a power-capped GPU runs faster than
real data. Scaled into E4M3's range per tensor, per row or per 32-element
block, as the formats' quantizers do, every operand uses 248-254 codes:

| Width 8192, ms (fwd / grad-input / grad-weight) | Scaled operands | vs BF16 | Unscaled cast | vs BF16 |
|---|---:|---:|---:|---:|
| BF16 | 43.32 (14.55 / 14.30 / 14.47) | 1.00x | 43.45 | 1.00x |
| MXFP4 | 13.50 (4.50 / 4.46 / 4.54) | **3.21x** | 13.50 | 3.22x |
| FP8 per tensor | 22.41 (7.48 / 7.44 / 7.50) | 1.93x | 20.26 (7.19 / 6.32 / 6.75) | 2.14x |
| MXFP8 | 23.28 (7.85 / 7.63 / 7.80) | 1.86x | 20.88 (7.39 / 6.55 / 6.94) | 2.08x |
| FP8 per row | 29.92 (9.95 / 9.93 / 10.04) | 1.45x | 27.55 (9.57 / 8.60 / 9.38) | 1.58x |

At width 4096, scaled: MXFP4 3.31x, FP8 per tensor 1.89x, MXFP8 1.80x, FP8 per
row 1.44x. FP4 GEMMs are 1.66x / 1.75x faster than the fastest 8-bit ones, not
1.50-1.59x. The unscaled column reproduces the 2026-12-03 numbers on this box;
its backward GEMMs ran faster than its forward at equal FLOPs, which scaled
operands do not show.

**Transformer Engine** 2.21, `te.TransformerLayer` (RMSNorm, GQA attention on
cuDNN, GELU MLP), one 8 x 2048-token micro-batch forward and backward:

| Layer, ms | Width 4096 | Width 8192 |
|---|---:|---:|
| BF16, this engine's trainer (per-layer fit / 8) | 15.31 | 56.04 |
| TE BF16 | 16.00 | 58.95 |
| TE FP8, delayed scaling | 9.64 (1.66x TE BF16) | 33.75 (1.75x) |
| TE FP8, current scaling | 10.43 (1.53x) | 34.79 (1.69x) |
| TE MXFP8 | 10.77 (1.49x) | 36.40 (1.62x) |
| MXFP4, this engine (per-layer fit / 8) | 6.86 | 20.79 |

Applied to the per-layer fits with the head and fixed costs in BF16, TE's
delayed scaling comes to an estimated 1.56-1.62x (7B class) and 1.65-1.74x
(70B class) whole-model, against MXFP4's 2.24x / 2.70x.

**Quality, three seeds at 114M** (same protocol as below; each recipe against
the BF16 run of its own seed): held-out loss vs BF16 +0.005 (MXFP8 everywhere,
0.001-0.011), +0.040 (MXFP4 MLPs with MXFP8 elsewhere, 0.020-0.051), +0.128
(MXFP4 everywhere, 0.122-0.132). The 2026-12-03 run of the mixed recipe was
its best seed.

**Quality at 0.35B over 1.7B tokens** (one B200, `pretrain.py`, 13,000 steps
of 131k tokens, seed 1234, 1M held-out C4 validation tokens): +0.008 (MXFP8),
+0.062 (mixed), +0.127 (MXFP4 everywhere). Token values fell from 114M: mixed
0.85 -> 0.74, MXFP4 everywhere 0.69 -> 0.61, MXFP8 0.98 -> 0.94. The 4-bit
gaps were still growing at the last step.

**To equal loss** (speed x token value; 0.35B / 114M token values):

| Recipe | 7B class | 70B class |
|---|---:|---:|
| MXFP4 MLPs, MXFP8 attention and head | **1.44-1.66x** | **1.71-1.97x** |
| MXFP4, every linear layer | 1.36-1.55x | 1.63-1.87x |
| Transformer Engine FP8, delayed (estimated; FP8 per tensor's token value) | 1.39-1.44x | 1.47-1.55x |
| Transformer Engine MXFP8 (estimated) | 1.31-1.43x | 1.43-1.57x |
| MXFP8 (torchao), every linear layer | 1.26-1.32x | 1.42-1.48x |

The mixed recipe is 0-15% ahead of Transformer Engine's FP8 at the 7B class
and 10-25% at the 70B class; at 0.35B on the B200 nothing beats BF16
(0.91-0.94x). Whether the 4-bit token values keep falling at larger sizes and
longer training is the open question.

## MXFP4 against 8-bit training, B200 and RTX 5090 Laptop (2026-12-03)

> Revised by part 2 above: the 8-bit GEMM numbers in this section were
> measured on unscaled FP8 operands and are 9-12% too fast, the token values
> are one seed, and the "FP8 with free conversions" estimate is replaced by a
> measurement of Transformer Engine.

Record `LLM_Project/benchmarks/20261203_fp8_vs_mxfp4.md`. Every recipe on the
same trainer (compiled, the whole step a CUDA graph, FP32 master weights, real
C4 tokens), chosen per layer group: the MLPs, attention's projections, the LM
head. The 8-bit recipes are torchao 0.18's: MXFP8 is NVIDIA's (E4M3
everywhere, 32-element blocks, scales rounded up); FP8 has one scale per tensor
(E5M2 gradients) or per row. "Mixed" is MXFP4 in the MLPs with MXFP8 attention
and head.

**Speed, B200** (8 x 2048-token micro-batches, 8 per step; the 7B and 70B
classes fitted from two depths each, as the scaling tables are):

| Recipe | 0.35B | 7B class | 70B class |
|---|---:|---:|---:|
| MXFP4, every linear layer | 1.44x | 2.24x | 2.70x |
| Mixed | 1.25x | 1.94x | 2.31x |
| MXFP4 MLPs and head | 1.35x | 1.78x | 1.95x |
| MXFP8, every linear layer | 0.99x | 1.35x | 1.51x |
| MXFP8, head in BF16 | 0.98x | 1.34x | 1.51x |
| FP8 per tensor, head in BF16 | 0.90x | 1.27x | 1.51x |
| FP8 per row, head in BF16 | 0.70x | 0.94x | 1.13x |

One layer's GEMMs on the same B200 (16384 tokens, random operands) run 3.20x /
3.32x faster than BF16 in MXFP4 at widths 8192 / 4096, against 2.14x / 2.08x
for FP8 per tensor, 2.07x / 2.00x for MXFP8 (cuBLAS) and 1.57x / 1.54x per
row (8-bit figures too high: unscaled operands; corrected in part 2 above).
torchao's conversions take the rest of the 8-bit gain. Taking the BF16 step
and removing only the matmul time FP8 saves gives an estimated 1.70-1.94x (70B
class) and 1.58-1.66x (7B class) for an FP8 whose conversions cost nothing
(superseded: 1.59-1.78x and 1.47-1.56x with the corrected GEMMs, and
Transformer Engine was measured instead).

**Quality**: a 114M model, 10,000 single-epoch steps of 8 x 1024 C4 tokens,
identical seed and data order, scored on 1M held-out tokens of C4's
validation split (RTX 5090 Laptop). The token value is how many BF16 tokens
one of the recipe's tokens is worth. It is an upper bound: BF16 at the
crossing point has not finished its schedule.

| Recipe | Held-out loss vs BF16 | Token value |
|---|---:|---:|
| MXFP8, every linear layer | +0.001 | 0.99 |
| MXFP8, head in BF16 | +0.006 | 0.97 |
| FP8 per row | +0.010 | 0.95 |
| Mixed | +0.020 | 0.90 |
| FP8 per tensor | +0.024 | 0.89 |
| MXFP4, BF16 for the last 20% of steps | +0.056 | 0.81 |
| MXFP4, MXFP8 for the last 20% | +0.067 | 0.79 |
| NVFP4 format, every linear layer (emulated) | +0.071 | 0.78 |
| MXFP4 MLPs and head | +0.075 | 0.77 |
| MXFP4, every linear layer | +0.132 | 0.68 |

The emulated MXFP4 (the same recipe in PyTorch) ended at +0.130, within 0.01
of the engine at every evaluation, which is what makes the NVFP4 line
comparable. Each recipe ran once. The finishing arms repeat their main recipe
until step 8,000, and those repeats differed by 0.002-0.011 at the same
evaluation, so differences under about 0.01 (among the first three rows, for
instance) are not resolved.

**To equal loss, B200** (speed x token value):

| Recipe | 0.35B | 7B class | 70B class |
|---|---:|---:|---:|
| Mixed | **1.13x** | **1.75x** | **2.08x** |
| MXFP4, every linear layer | 0.98x | 1.52x | 1.83x |
| MXFP4, MXFP8 for the last 20% | 1.04x | 1.56x | 1.84x |
| MXFP4 MLPs and head | 1.04x | 1.38x | 1.50x |
| MXFP8, every linear layer | 0.98x | 1.34x | 1.50x |
| FP8 per tensor, head in BF16 | 0.80x | 1.13x | 1.34x |
| (an FP8 with free conversions, estimated; superseded in part 2) | | 1.53-1.61x | 1.65-1.88x |

At 114M on the B200 nothing beats BF16: an 8192-token step takes 10 ms, and
MXFP4 gains 13-16% in speed while every 8-bit recipe loses. On the RTX 5090
Laptop the mixed recipe leads at every shape, at 114M by a hair (to equal loss
1.645x, against 1.638x for MXFP4 with an MXFP8 finish, 1.55x for MXFP4 and
1.51x for MXFP8). The token values were measured at 114M over 82M tokens; carrying
them to the 7B and 70B classes is an assumption. Transformer Engine's FP8 was
not measured.

## The software E2M1 codec, RTX 5090 Laptop (2026-12-03)

A correctness fix to the software path, measured before and after.
`dequantize()` decoded E2M1 code `0b001` as 0.25 instead of 0.5, the software
encoder followed a format with half of E2M1's magnitudes, and the software
stochastic kernels rounded to integers. The native training path (hardware
`cvt`, tensor-core decode) was not involved, so no speedup or accuracy number
above changes. The account is in
[`TRAINING_PERFORMANCE.md`](TRAINING_PERFORMANCE.md#the-software-e2m1-codec-disagreed-with-the-hardware-2026-12-03).

Codes decoded with OCP E2M1, as the tensor cores read them:

| | Before | After |
|---|---:|---:|
| Software nearest, Gaussian data: codes that differ from `cvt.rn.satfinite` | 37.9% | 0% |
| Software nearest SQNR (hardware: 18.76 dB) | 11.88 dB | 18.76 dB |
| Software stochastic, E[q(4.41)] / E[q(5.19)] | 6.000 / 6.000 | 4.406 / 5.185 |
| `dither_scale` after the 4/3 scale-back, E[q(4.41)] / E[q(5.19)] | 5.222 / 7.565 | 4.407 / 5.188 |

`tests/test_e2m1_codec.py` (14 tests) pins all of it; 13 fail on the code
before the fix. Engine suite on the laptop: 293 passed, 62 skipped.

## B300 (Blackwell Ultra, sm_103a), first run (2026-12-02)

Record `LLM_Project/benchmarks/20261202_b300_port.md`, archive
`b300_port_20261202`. B300 SXM6 AC: 268 GiB, 148 SMs, 126 MiB L2, 1100 W. The
`sm_100` kernels built for `sm_103a`; engine suite 326 passed, 1 skipped.

Width-8192 layer, every FP4 GEMM, variant `nosrc`, ms per 32768 rows:

| Rows per call | B300, default order | B300, m:8 | B200, default order | B200, m:8 |
|---:|---:|---:|---:|---:|
| 8192 | 26.82 | 26.59 | 27.67 | 27.31 |
| 32768 | 30.19 | 26.22 | 30.97 | 27.08 |
| 131072 | 30.26 | 26.59 | 31.93 | 27.54 |

One MLP (`mxfp4_gelu_mlp`, forward + backward, `nosrc`, `m:8`): 22.67 / 22.41 /
23.14 ms at 8192 / 32768 / 131072 rows against BF16 79.93 / 79.84 / 82.67
(3.53-3.57x; B200 3.39-3.51x). The dual quantizers are 3-7% faster than on
B200. The B300-specific main loop (variants `ultra`, `ultratma`) first tripped
a CUTLASS debug assertion (zero producers in an unused epilogue pipeline);
`sm_103a` builds now define `NDEBUG`, and on a second B300 (archive
`b300_ultra_20261202`, 2-2.6% faster than the first in both arms):

| Rows per call | nosrc, m:8 | ultra, m:8 | ultratma, m:8 |
|---:|---:|---:|---:|
| 8192 | 25.88 | 22.45 | 25.91 |
| 32768 | 25.20 | 21.44 | 25.64 |

`ultra` outputs equal `nosrc`'s bit for bit at every shape tested, and the
weight-gradient GEMMs gain most (1.21x). Whole MXFP4 steps are 6-9% shorter
with it: 70B-class dense attention 3.03x / 3.07x at 2 / 6 layers on one box,
3.10x at full depth.

## FP4 GEMM tile order on B200 (2026-12-01): swizzle 8 along M

`fp4_gemm_set_schedule(raster, swizzle)` / `MXFP4_GEMM_RASTER`,
`MXFP4_GEMM_SWIZZLE`; record `LLM_Project/benchmarks/20261201_fp4_gemm_tile_order.md`,
archive `b200_gemm_schedule_20261201`. Bit-identical in every order: 84 engine
tests on B200 (`tests/test_fp4_gemm_schedule.py` with the variant tests), and
60 training shapes checked bit for bit.

Width-8192 layer, every FP4 GEMM of q/k/v, o, fc1, fc2 in every direction,
variant `nosrc`, ms per 32768 rows:

| Rows per call | heuristic:1 (CUTLASS default) | heuristic:2 | heuristic:4 | heuristic:8 | m:8 | n:8 |
|---:|---:|---:|---:|---:|---:|---:|
| 8192 | 27.67 | 27.82 | 27.41 | 27.61 | 27.31 | 27.86 |
| 16384 | 29.20 | 28.84 | 27.77 | 27.11 | 27.20 | 27.46 |
| 32768 | 30.97 | 29.33 | 27.49 | 27.10 | 27.08 | 27.07 |
| 131072 | 31.93 | 30.42 | 27.40 | 27.75 | 27.54 | 27.15 |

The default order walks one tile row at a time and re-reads operand panels
bigger than the 126 MiB L2 (fc1/fc2 weights 128 MiB of FP4, the head's 196),
so fc1, fc2 and the head lost 17-29% at 32768-131072 rows. One MLP
(`mxfp4_gelu_mlp`, forward + backward) is 24.18 / 28.74 / 30.02 ms at 8192 /
32768 / 131072 rows in the default order and 23.88 / 23.53 / 24.17 in `m:8`.
Whole steps on the same box (LLM_Project, MXFP4): -10.7% width-8192 hybrid
at 32k, -5.3% width-8192 attention at 2k (16384-row micro-batches), -2.1%
width-4096 hybrid. The engine default is unchanged; LLM_Project's
`pretrain.py` selects `m:8` on sm_100a.

## Dual-output quantizer v4 on B200 (2026-09-24): default from now

Archive `b200_v4_20260924_094344`, engine `5e8f304`, project `ab0c4aa`,
torch 2.13.0+cu130. Engine suites pass under v3 and v4 (215 / 1 skipped each,
including hardware-SR unbiasedness).

ABBA micro (ms):

| Shape / mode | v3 profiled | v4 hardware SR | v4 fast GELU | v4 software SR |
|---|---:|---:|---:|---:|
| 8192x2048 nearest | 0.0355 | **0.0125** | 0.0125 | 0.0125 |
| 8192x2048 stochastic | 0.0452 | **0.0145** | 0.0145 | 0.0288 |
| 8192x8192 GELU | 0.1538 | 0.0821 | **0.0678** | 0.0821 |
| 8192x8192 GELU backward | 0.2031 | 0.1106 | **0.0934** | 0.1641 |
| 8192x50304 stochastic | 1.0135 | **0.2784** | 0.2783 | 0.5964 |

Whole step, 808M / 4x2048 FP4: 41.22 (v3) -> 36.21 ms (v4 only). With fused
Q/K/V, fused clip and a CUDA graph it is 30.64 ms, against BF16 48.85 ms
graphed (1.59x).

## Dual-output quantizer v4, RTX 5090 Laptop screen (2026-09-24)

`MXFP4_DUAL_KERNEL=v4` against v3 with `MXFP4_DUAL_TILE_POLICY=profiled`.
`scripts/bench_dual_quantization.py`, 30 steps x 5 repeats, alternating
v3/v4/v3/v4 fresh processes. Medians in ms:

| Shape / mode | v3 | v4 |
|---|---:|---:|
| 8192x2048 nearest | 0.0472 / 0.0473 | **0.0172 / 0.0173** |
| 8192x2048 stochastic (software SR) | 0.0567 / 0.0565 | **0.0389 / 0.0389** |
| 8192x8192 fused GELU | 0.2729 / 0.2807 | **0.2610 / 0.2610** |
| 8192x8192 GELU backward (software SR) | 0.4269 / 0.4259 | 0.4322 / 0.4303 |
| 8192x50304 stochastic (software SR) | 1.8996 / 1.9000 | **1.7645 / 1.7602** |

Engine suite: 204 passed / 1 skipped both with v4 forced and at the v3
default. The v3-specific tile tests now pin `MXFP4_DUAL_KERNEL=v3` in their
subprocesses. B200 uses the hardware `cvt.rs` path, which this machine cannot
execute (`sm_120a` rejects `.rs`). The B200 result is the section above;
`TRAINING_PERFORMANCE.md` has the counter-based rationale and the v3
stochastic-rounding bias.

## Wide-stream B200 sweep: narrow policy remains best (2026-09-24)

Archive `b200_wide_load_20260924_034046.tar.gz`, project `cca331d`, engine
`6ab678b`, torch 2.13.0+cu130, all 18 stages succeeded and **20 B200 targeted
tests passed**. Same-instance unprofiled 808M / 4×2048 whole-step means of two
run medians: BF16 **47.9998 ms**, profiled narrow FP4 policy **43.0258 ms**,
all-wide preload **43.7559 ms**, all-wide streamed **43.2085 ms**, hybrid narrow
policy + streaming remaining wide **42.9789 ms**. Hybrid's ~0.047 ms apparent
advantage is below run-to-run variation; its GPU quantization activity rises
~13.322 → 13.642 ms, chiefly because streaming fused GELU forward is ~16%
slower (0.153747 → 0.178273 ms isolated; ~2.50 → 2.86 ms across 16 whole-step
calls). **Do not enable `MXFP4_DUAL_WIDE_LOADS=stream` on this B200 workload.**
Wide-stream still wins over the old *all-wide preload* arm, but loses to the
already-proven narrow policy. RTX 5090 screening did not transfer. A 70B-shaped
isolated quantizer micro also favors narrow over both wide variants; that is
not a 70B whole-model dispatch validation. Full matched timings and the 2–3×
target's remaining gap: `LLM_Project/benchmarks/20260923_wide_stream.md`.

## Experimental wide-tile streaming loads (2026-09-23)

`MXFP4_DUAL_WIDE_LOADS=stream` opts the 64×128 dual-output quantizer into
one-input-chunk-at-a-time staging instead of its default two-load preload.
Tile geometry, FP4 packing and scale layout are unchanged. Offline CUDA 13.1
`sm_100a` codegen: wide nearest stack **48→0 B** and static local LDL/STL
**2/4→0/0** (registers 37→40); wide stochastic 48→0 B (registers 56→58);
wide fused GELU-backward 80→0 B (registers 56→59, LDL/STL 3/6→0/0).
Shared memory remains 33,024 B; removing local stack traffic does **not**
prove higher occupancy or throughput on B200.

Exact outputs and scales match the preload variant across nearest, stochastic,
mixed orientations, RHT and fused GELU forward/backward. Forced-stream local
engine suite: **188 passed / 1 skipped**. RTX 5090 Laptop paired 8192×2048
stochastic micro medians **0.06797→0.05666 ms**, fused GELU-backward
8192×8192 **0.50568→0.42882 ms**; compiled local 808M whole step **235.55→
230.24 ms**, near the local narrow policy's **229.95 ms**. These numbers are
**not B200 predictions**. Keep the default `preload` and compare against both
preload and the current profile-backed narrow policy on B200. The automated
comparison is in `LLM_Project/scripts/b200_wide_load_ab.sh`; details and
70B-shaped micro control are in `LLM_Project/benchmarks/20260923_wide_stream.md`.

## B200 whole-model tile-policy validation (2026-09-23)

Same-instance project `33a1f95` / engine `8f34c20` archive
`b200_tile_20260923_011659.tar.gz`: compiled full-coverage 808M / 4×2048,
Triton FP32-master optimizer, opaque native boundaries, reusable FP4 caches.
BF16 mean of two run medians **49.0006 ms**; FP4 old tile **41.8974 ms**;
FP4 `MXFP4_DUAL_TILE_POLICY=profiled` **41.2423 ms**. The policy saves **0.6551
ms / 1.56% of FP4 step time**, improving BF16/FP4 **1.1695× → 1.1881×**.
GPU quantization activity falls ~13.726 → 13.325 ms across 259 unchanged
quantization kernel calls; these activity sums are not wall-time breakdowns.
All 11 B200 tile tests passed. The policy remains opt-in and limited to exact
measured modes/shapes; do not extrapolate to 70B. This validates synthetic
throughput, not long-horizon quality or the 2–3× whole-model target. Details:
`LLM_Project/benchmarks/20260923_quant_counters.md`.

## B200 counters: opt-in profiled tile policy (2026-09-23)

Archive `b200_quant_counters_20260923_003853.tar.gz`: all 37 collection stages
succeeded, including source-correlated counters and ABBA tile timings. At
8192 rows, 64×64 reduces isolated kernel time by **5.1% nearest / 4.4%
stochastic** (N=2048), **9.4% fused GELU backward** (N=8192), and **5.7% LM-head
stochastic** (N=50304). 64×128 remains **5.3% faster for fused GELU forward**.
Stochastic 64×128 → 64×64 at N=2048 raises active warps from 46.6% to 68.5%;
fused backward raises them from 47.6% to 70.3%. The 64×64 variants have no
local-stack traffic in the SASS, while the 64×128 variants have 48 or 80 bytes
per thread. DRAM active cycles are well below peak; this is not evidence for
an HBM-bandwidth fix. See `LLM_Project/benchmarks/20260923_quant_counters.md`.

`MXFP4_DUAL_TILE_POLICY=profiled` opts into 64×64 **only** for those measured
8192-row modes/shapes, leaving GELU forward and all other shapes at the original
architecture default; `MXFP4_DUAL_TN_MULT=1/2` still forces an explicit tile.
Older 65,536-token B200 measurements favored the wider tile: this policy does
not apply there. Exact packed-byte equality across tile variants was already
verified, and policy dispatch has a separate test. **No whole-model speedup is
claimed until the paired B200 sweep runs.** (It ran: the section above.)

## B200 quantization codegen and counter collection (2026-09-23)

Offline `sm_100a` compilation of the production dual kernel at CUDA 13.1.115,
`-O3 --use_fast_math -lineinfo`, exposed thread-local **stack** traffic that
is easy to miss when looking only at ptxas's *zero register-spill* count:

| Variant, bit scale off | Tile | Registers/thread | Shared/CTA | Stack/thread | Static SASS LDL / STL |
|---|---:|---:|---:|---:|---:|
| nearest | 64×64 | 31 | 16,640 B | 0 B | 0 / 0 |
| nearest | 64×128 | 37 | 33,024 B | 48 B | 2 / 4 |
| stochastic (both orientations) | 64×64 | 40 | 16,640 B | 0 B | 0 / 0 |
| stochastic (both orientations) | 64×128 | 56 | 33,024 B | 48 B | 2 / 4 |
| fused GELU | 64×128 | 38 | 33,024 B | 48 B | 2 / 4 |
| fused GELU backward + stochastic | 64×64 | 40 | 16,640 B | 0 B | 0 / 0 |
| fused GELU backward + stochastic | 64×128 | 56 | 33,024 B | 80 B | 3 / 6 |

The 64×128 tile carries two 16-byte chunks per thread and ptxas places parts
of that working set in local memory. These are **static instruction counts**,
not measured executed instructions, bytes, or stalls. Larger tiles also improve
load parallelism and scale-write grouping; existing B200 timing preferred 64×128.
Neither stack traffic nor shared size alone establishes the performance limit.
Compare Nsight Compute's actual local transactions, DRAM/L2 throughput, shared
bank conflicts, achieved occupancy and warp stalls before changing tiling.

`python scripts/collect_quantization_diagnostics.py --arch 100a --compare-tile
--output <fresh-path>` collects source-correlated NCU counter reports for five
training modes and two 64×64 controls, plus standalone PTX, SASS, and ptxas
resource summaries. See `LLM_Project/benchmarks/20260923_quant_counters.md` for
reproduction and interpretation. GPU counters are **not** available to this
workspace's RTX 5090 user (`ERR_NVGPUCTRPERM`); only the offline B200-targeted
codegen has been inspected so far. No new speedup is claimed.

## Bit-based dual scale selection (2026-09-21, no B200 gain)

B200 archive `b200_quant_20260921_095400.tar.gz` confirms **no benefit**:
808M / 4×2048 opaque+reuse whole-step means of two run medians are **43.5836 ms
legacy versus 43.6863 ms candidate**. Quantization activity remains ~13.73 ms;
all five microbenchmark differences are below 0.2%. Candidate kernels are
confirmed in the profiler and 177 tests passed / 1 skipped on B200. Keep the
default `MXFP4_DUAL_BIT_SCALE=0`. This arithmetic rewrite is not a useful lever
at the tested shapes; it does not establish the kernel's hardware bottleneck.

`MXFP4_DUAL_BIT_SCALE=1` replaces normal-range log2/exp2/division scale selection
with exponent/mantissa bit operations in a separately compiled kernel variant.
Default is 0. Tiny values retain legacy arithmetic. Exact-byte comparisons cover
every BF16 encoding, both tile widths and fused/stochastic/RHT paths. Candidate
engine suite: 177 passed / 1 skipped on RTX 5090 Laptop.

Local 808M compiled opaque+reuse whole-step A/B: **230.389 → 230.339 ms**; no
established throughput gain. The later B200 comparison is above. Run
`scripts/bench_dual_quantization.py --output result.json` in a fresh process per
setting for profile-backed shapes. Whole-model collection and details are in
`LLM_Project/benchmarks/20260921_gpu_quantization.md`. A hardware subgroup-max
variant regressed locally and was discarded.

## Shared Projection Input (2026-09-09)

`mxfp4_parallel_linears(input, layers)` quantizes a common input once for
independent native linears such as Q/K/V. It reuses both packed orientations
and their scales; it does not concatenate weights, change reduction axes, or
alter the backward GEMMs. Reuse is invocation-local, never across steps.

The LLM_Project GQA path uses this when all three projections are MXFP4 and
eligible for the dual-output path. Ordinary linears, partial batches, transforms,
and forward hooks retain independent execution. The private prequantized-input
argument is for this helper, not an independently maintained cache API.

Initial local 808M / batch 4 x 2048 compiled measurements on the RTX 5090 Laptop
show roughly **1%** whole-step improvement and approximately **0.30 GB** lower
peak allocated memory. This is a small bandwidth/allocation saving, not another
large GEMM speedup. LLM_Project's `benchmarks/20260909_qkv_*.json` records the
controls and repeat measurements. **B200 impact remains unmeasured.**

Correctness tests compare outputs and input/weight/bias gradients exactly against
independent linears, with matched backward stochastic seeds. Fewer unused
nearest-mode RNG draws mean a whole training trajectory is not bit-identical
under the same initial seed alone. The existing stochastic backward is retained.
Both the training-engine and LLM_Project checkouts must be updated together.

## RTX 5090 Laptop GPU — 2026-09-06 (scale-buffer zero-fill predicate; custom-op experiment)

Whole-model numbers, not the FFN harness: 114M GELU transformer from LLM_Project,
`torch.compile`d, batch 8 × seq 1024, vocab 50304, MXFP4 on MLP + attention
projections + LM head. One shape per process (see LLM_Project/CLAUDE.md).

### Zero the TMEM scale buffers only when padding exists

`quantize_dual_output` zeroed `scales_A`/`scales_B` unconditionally since the
E8M0-NaN fix. Padding exists only when `M % 128 != 0` or `(N/32) % 4 != 0`;
training shapes have neither, and the fills were 486 launches per step.

| | MXFP4 step |
|---|---|
| unconditional `torch::zeros` | 45.00 ms |
| zero only when padded | **44.70 ms** |

~0.7%. The 64-token case that found the NaN keeps the old behaviour byte for
byte. 143 tests.

### Custom-op registration: measured, reverted

`torch._dynamo.explain` on the MXFP4 model: **15 graphs, 14 breaks**, all at the
pybind11 kernel entry points; the BF16 model is 1 graph. Registering
`quantize_dual_output` and `fp4_gemm` as `torch.library.custom_op` with fake
impls gives **1 graph, 0 breaks** — and **45.61 ms** against the 44.70 ms
baseline. Within-subgraph fusion was already sufficient; the op dispatch adds
per-call overhead across ~70 kernel calls a step. Graph breaks are not a lever
for this model. Not kept. The `.item()` in the stochastic-rounding seed is the
*first* break dynamo reports and never the real one; `capture_scalar_outputs`
leaves the count at 14.

## B200 — 2026-08-19 (FFN block: input gradient, GELU fused into the quantizers)

`scripts/profile_full_training_step.py`: one FFN block built with
`mxfp4_gelu_mlp()`, its input carrying a gradient, 65536 tokens. These are the
block-level numbers to quote; the 2026-08-06 table below predates both changes.

| Model | BF16 | FP4-native | Speedup |
|---|---:|---:|---:|
| 7B (H=4096, FFN=11008) | 28.56 ms | 13.14 ms | **2.17x** |
| 13B (H=5120, FFN=13824) | 43.74 ms | 18.60 ms | **2.35x** |
| 30B (H=6656, FFN=17920) | 72.36 ms | 29.54 ms | **2.45x** |
| 70B (H=8192, FFN=28672) | 140.64 ms | 56.80 ms | **2.48x** |

One instance, three configurations:

| Model | Input without a gradient | Input carries a gradient | + GELU fusion |
|---|---:|---:|---:|
| 7B | 1.60x | 2.12x | **2.17x** |
| 13B | 1.84x | 2.28x | **2.35x** |
| 30B | 1.99x | 2.42x | **2.45x** |
| 70B | 2.02x | 2.42x | **2.48x** |

An MLP inside a transformer always gets an input with a gradient, so the first
column is what the earlier harness measured, not what a model sees.
`MXFP4_PROFILE_INPUT_GRAD=0` reproduces it. The analysis is in
`TRAINING_PERFORMANCE.md`, "All sizes clear 2x".

## B200 — 2026-08-06 (128-bit-load quantize kernels, dual-output rewrite, gate removed)

Kernels: native quantize v6/v7 (per-arch dispatch) + `quantize_dual_output` v3 (64x64 tile).
`sync_weights()` and the forward P0c cache both routed through `quantize_dual_output`.
FP4 grad_weight gate floor removed (`_FP4_GRADW_MIN_PARAMS` default 0).

### Full Training Step — `profile_full_training_step.py` (batch=16, seq=4096, 50 iters)

| Model | BF16 | FP4-software | FP4-native | nat/BF16 | FP4+8bit |
|-------|------|-------------|------------|----------|----------|
| 7B  (H=4096, FFN=11008) | 0.49s | 0.40s (1.22x) | 0.33s | **1.47x** | 0.37s (1.33x) |
| 13B (H=5120, FFN=13824) | 0.74s | 0.57s (1.29x) | 0.45s | **1.66x** | 0.50s (1.47x) |
| 30B (H=6656, FFN=17920) | 1.26s | 0.90s (1.39x) | 0.68s | **1.84x** | 0.76s (1.65x) |
| 70B (H=8192, FFN=28672) | 2.34s | 1.87s (1.25x) | 1.32s | **1.78x** | 1.44s (1.63x) |

Component breakdown at 70B (FP4-native): Forward 0.43s (2.02x), Backward 0.78s (1.76x), Optimizer 0.10s (0.80x).

FP4 tensor cores are **4x** BF16 dense on B200 (rates double per precision halving), not 2x
as an earlier revision of this file claimed. At 70B the FP4 GEMM reaches ~42% of its 9.0 PF
dense peak while cuBLAS BF16 reaches ~60% of its 2.25 PF peak, so there is real GEMM headroom
— see the correction block in TRAINING_PERFORMANCE.md and
`scripts/bench_fp4_gemm_configs.cu`.

**FP4+8bit is a regression, not an improvement** — `bnb.optim.AdamW8bit` is ~2.3x slower
than `torch.optim.AdamW` at every scale on B200. See P1 in TRAINING_PERFORMANCE.md.

Run-to-run noise on a single box is about +/-0.04x (two consecutive runs of an identical
build). Cross-instance comparison is worse: two B200 boxes moved both arms by ~3.7%.

### Quantization Kernel — `profile_quantization.py`

| Tensor | nearest | stochastic | Bandwidth | % B200 peak |
|--------|---------|------------|-----------|-------------|
| Grad [65536, 28672] 1879M | 1.97ms | 2.76ms | 1604 GB/s | 20.0% |
| Activation [65536, 8192] 537M | 0.57ms | 0.80ms | 1584 GB/s | 19.8% |
| Weight [28672, 8192] 235M | 0.25ms | 0.36ms | 1551 GB/s | 19.4% |

This script only exercises the native `.so` path. Once the grad_weight gate is on — which is
now always — forward and backward quantization runs through `quantize_dual_output` instead,
which this table does not measure. The empirical B200 copy ceiling is ~6205 GB/s, not the
8000 GB/s the percentage column divides by.

### Quantize Kernel A/B — `scripts/bench_quantize_mlp.cu` (1879M elements)

Self-contained, same-process comparison, so it is immune to cross-instance drift.

| Variant | B/thread | in flight | nearest | stochastic |
|---------|----------|-----------|---------|------------|
| v5 (uint2, 2x 1B stores) | 8  | 2.42 MB | 1643 GB/s | 1296 GB/s |
| v6 (uint4, 1x 4B store)  | 16 | 4.85 MB | 2211 GB/s (1.35x) | 1598 GB/s (1.23x) |
| v7 (2x uint4, ILP=2)     | 32 | 7.27 MB | **2426 GB/s (1.48x)** | **1674 GB/s (1.29x)** |

Empirical copy ceiling 6205 GB/s. Even v7 reaches only 39%, so memory-level parallelism is
a real limiter but not the dominant one — the remaining gap is the dependent compute chain
(load -> shuffles -> log2f/exp2f -> divide -> cvt -> store).

---

## RTX 5090 Laptop GPU — 2026-08-06 (dual-output rewrite)

### `quantize_dual_output` — scalar -> v2 (uint4) -> v3 (64x64 tile)

| Tensor | mode | original | v2 | v3 | total |
|--------|------|----------|----|----|-------|
| [65536, 8192]  | nearest | 178 GB/s | 330 | **746** | 4.19x |
| [65536, 8192]  | stoch   | 165 GB/s | 332 | **580** | 3.52x |
| [65536, 28672] | nearest | 143 GB/s | 307 | **665** | 4.65x |
| [65536, 28672] | stoch   | 108 GB/s | 306 | **564** | 5.22x |

The last row is the 70B backward grad_output path, previously the slowest quantization in the
entire training step. Nearest at 746 GB/s now exceeds the single-output native path (684) and
sits at ~97% of this GPU's 767 GB/s copy ceiling. Stochastic trails because splitmix32 per
element makes it compute-bound, not bandwidth-bound.

**The v3 tile change gave nothing on B200** (30B 0.66 -> 0.69s, 70B 1.27 -> 1.29s: neutral to
-2%, inside noise). See P2c in TRAINING_PERFORMANCE.md.

### `sync_weights()` — two-pass + transpose + 2x to_blocked -> one dual-output pass

| weight [out, in] | before | after | speedup |
|------------------|--------|-------|---------|
| [11008,  4096] | 0.888ms | 0.242ms | 3.68x |
| [13824,  5120] | 1.995ms | 0.422ms | 4.73x |
| [17920,  6656] | 3.406ms | 0.718ms | 4.74x |
| [28672,  8192] | 6.908ms | 1.363ms | 5.07x |

### Native quantize path (production `quantize()`), v5 -> v6

| Tensor | nearest | stochastic |
|--------|---------|------------|
| Weight [28672, 8192] 235M | 553 -> 663 GB/s | 454 -> 652 GB/s |
| Activation [65536, 8192] 537M | 545 -> 684 GB/s | 448 -> 657 GB/s |
| Grad [65536, 28672] 1879M | 540 -> 684 GB/s | 443 -> 605 GB/s |

---

## B200 — 2026-04-30 (optimized backward pass)

Kernels: native quantize v3 + fused TMEM swizzle + C.6 fp4_gemm_fp4_out.
Backward optimization: grad_weight switched from `matmul_native(.t().contiguous())` to `torch.mm(.t())`.

### Full Training Step — `profile_full_training_step.py` (batch=16, seq=4096, 50 iters)

| Model | BF16 | FP4-software | FP4-native | nat/BF16 |
|-------|------|-------------|------------|----------|
| 7B  (H=4096, FFN=11008) | 0.49s | 0.46s (1.08x) | 0.36s | **1.36x** |
| 13B (H=5120, FFN=13824) | 0.77s | 0.68s (1.13x) | 0.58s | **1.33x** |
| 30B (H=6656, FFN=17920) | 1.26s | 1.09s (1.15x) | 0.91s | **1.38x** |
| 70B (H=8192, FFN=28672) | 2.40s | 2.12s (1.13x) | 1.75s | **1.37x** |

Component breakdown at 70B (FP4-native): Forward 0.47s (1.83x), Backward 1.05s (1.33x), Optimizer 0.22s (0.59x).

### Forward-Only Speedup — `profile_performance.py`, since removed (nearest mode)

| Model | BF16 | FP4-native | Speedup |
|-------|------|------------|---------|
| 7B  | 3.82ms | 1.72ms | 2.22x |
| 13B | 6.36ms | 2.78ms | 2.28x |
| 30B | 10.81ms | 4.92ms | 2.20x |
| 70B | 21.53ms | 10.62ms | 2.03x |

### Quantization Kernel — `profile_quantization.py`

| Tensor | nearest | stochastic | Bandwidth | % B200 peak |
|--------|---------|------------|-----------|-------------|
| Grad [65536, 28672] 1879M | 2.57ms | 3.51ms | 1281 GB/s | 16.0% |
| Activation [65536, 8192] 537M | 0.74ms | 1.01ms | 1269 GB/s | 15.9% |
| Weight [28672, 8192] 235M | 0.33ms | 0.45ms | 1249 GB/s | 15.6% |

---

## RTX 5090 Laptop GPU — 2026-03-12 (v3 + fused LN, full benchmark)

This section and the March sections below compare software and native FP4
quantization with `scripts/compare_software_vs_native_fp4.py`. Rows marked
"estimated" are the software row minus the measured quantization saving,
not a training run.

Kernel versions: `quantize_native_fp4.cu` v3 (`BLOCKS_PER_WARP=4` pipeline) + `layernorm_quantize_fused.cu`.

### Microbenchmark — Single Quantization Operation

| Tensor | Elements | Software | Native | Speedup |
|---|---|---|---|---|
| Input [65536, 8192] | 536.9M | 4.61 ms (295 GB/s, 22.7%) | 3.03 ms | 1.52x |
| Weight [11008, 4096] | 45.1M | 0.44 ms (259 GB/s, 19.9%) | 0.25 ms | 1.75x |
| Grad [65536, 11008] | 721.4M | 8.53 ms (214 GB/s, 16.5%) | 4.99 ms | 1.71x |
| **Average** | | **4.53 ms** | **2.76 ms** | **1.66x** |

### Microbenchmark — Fused LayerNorm + Quantize vs Separate

| Shape | Separate (LN → BF16 HBM → quant) | Fused (on-chip) | Speedup | HBM Eliminated |
|---|---|---|---|---|
| [65536, 8192] | 17.482 ms | 4.104 ms | **4.26x** | 1073.7 MB |
| [65536, 4096] | 8.442 ms | 2.217 ms | **3.81x** | 536.9 MB |
| **Average** | | | **4.03x** | |

### End-to-End Training Step — 7B Config (bs=16, seq=4096), 100 steps

| Mode | Time/step | Speedup vs BF16 | Peak Memory |
|---|---|---|---|
| BF16 baseline | 339.82 ms | 1.00x | 9.24 GB |
| FP4 software quant | 142.48 ms | 2.39x | 11.84 GB |
| FP4 native quant (estimated) | 128.33 ms | **2.65x** | — |
| FP4 + separate LN | 167.79 ms | 2.03x | 13.45 GB |
| FP4 + fused LN+Quant | 159.83 ms | 2.13x | 11.84 GB |

Quantization overhead savings (software → native): **14.15 ms/step**.
Fused LN savings vs separate LN: **7.96 ms/step** + **1.61 GB** memory.

Note: FP4 + fused LN uses a model with LayerNorm before each linear layer, inherently heavier than the no-LN FP4 baseline. The apples-to-apples comparison is separate LN (167.79 ms) vs fused LN (159.83 ms).

---

## B200 — 2026-03-12 (v3 + fused LN, full benchmark)

Kernel versions: `quantize_native_fp4.cu` v3 + `layernorm_quantize_fused.cu`.

### Microbenchmark — Single Quantization Operation

| Tensor | Elements | Software | Native | Speedup |
|---|---|---|---|---|
| Input [65536, 8192] | 536.9M | 2.59 ms (524 GB/s, 6.5%) | 1.52 ms | 1.70x |
| Weight [11008, 4096] | 45.1M | 0.23 ms (505 GB/s, 6.3%) | 0.14 ms | 1.64x |
| Grad [65536, 11008] | 721.4M | 3.48 ms (525 GB/s, 6.6%) | 2.04 ms | 1.70x |
| **Average** | | **2.10 ms** | **1.23 ms** | **1.68x** |

Expected bandwidth: 8000 GB/s. Effective bandwidth ~6.5% of peak — software kernel is *heavily* compute-bound on B200, not memory-bound. Native quantization (1–2 cycles/element) achieves the full 1.68x ratio.

### Microbenchmark — Fused LayerNorm + Quantize vs Separate

| Shape | Separate (LN → BF16 HBM → quant) | Fused (on-chip) | Speedup | HBM Eliminated |
|---|---|---|---|---|
| [65536, 8192] | 4.097 ms | 1.672 ms | **2.45x** | 1073.7 MB |
| [65536, 4096] | 2.073 ms | 0.883 ms | **2.35x** | 536.9 MB |
| **Average** | | | **2.40x** | |

### End-to-End Training Step — 7B Config (bs=16, seq=4096), 100 steps

| Mode | Time/step | Speedup vs BF16 | Peak Memory |
|---|---|---|---|
| BF16 baseline | 24.54 ms | 1.00x | 9.26 GB |
| FP4 software quant | 28.22 ms | 0.87x (slower!) | 11.84 GB |
| FP4 native quant (estimated) | 21.29 ms | **1.15x** | — |
| FP4 + separate LN | 34.13 ms | 0.72x | 13.45 GB |
| FP4 + fused LN+Quant | 31.86 ms | 0.77x | 11.84 GB |

Quantization overhead savings (software → native): **6.93 ms/step**.
Fused LN savings vs separate LN: **2.27 ms/step** + **1.61 GB** memory.

**B200 paradox (persists)**: FP4 software is still 0.87x (slower than BF16) because software quantization (~50 cycles/element) dominates the step time. Native quantization (1–2 cycles) brings the estimated step to 21.29 ms — **crossing BF16 parity** at 1.15x. The fused LN kernel saves 2.27 ms/step on top but the LN model is inherently heavier so it lands at 31.86 ms vs BF16's 24.54 ms.

**Why B200 native-vs-software ratio (~1.68x) matches RTX 5090 (~1.66x)**: Both GPUs see the same ratio because both kernels are compute-bound and scale proportionally with SM count. The ratio is intrinsic to the per-element computation cost (50 cycles software vs 1–2 cycles native). B200's advantage is in absolute speed (1.52 ms input vs 3.03 ms on RTX 5090), not in the ratio.

**Path to BF16 parity on B200**: Native quantization gets estimated step to 21.29 ms (1.15x). The remaining gap could close with:
1. Actual wired-up native training run (estimated may be optimistic/pessimistic)
2. Fused LN on top of native (saves another ~2 ms per LN layer)
3. Larger batch sizes — FP4's 4× memory reduction enables bs=64 where BF16 OOMs

---

## RTX 5090 Laptop GPU — 2026-03-12 (v3: pipelined 4 blocks/warp)

Kernel version: `quantize_native_fp4.cu` v3 (`BLOCKS_PER_WARP=4` software pipeline).

### Microbenchmark — Single Quantization Operation

| Tensor | Elements | Software | Native | Speedup |
|---|---|---|---|---|
| Input [65536, 8192] | 536.9M | 4.63 ms (294 GB/s, 22.6%) | 3.01 ms | 1.53x |
| Weight [11008, 4096] | 45.1M | 0.44 ms (258 GB/s, 19.8%) | 0.25 ms | 1.76x |
| Grad [65536, 11008] | 721.4M | 7.32 ms (250 GB/s, 19.2%) | 4.99 ms | 1.47x |
| **Average** | | **4.13 ms** | **2.75 ms** | **1.59x** |

### End-to-End Training Step — 7B Config (bs=16, seq=4096)

| Mode | Time/step | Speedup vs BF16 |
|---|---|---|
| BF16 baseline | 340.13 ms | 1.00x |
| FP4 software quant | 142.27 ms | 2.39x |
| FP4 native quant (estimated) | 131.27 ms | 2.59x |

Quantization overhead savings per step: ~11.01 ms.

---

## RTX 5090 Laptop GPU — 2026-03-12 (Option 2: Fused LayerNorm + Quantize)

Kernel version: `layernorm_quantize_fused.cu` (single kernel: LN stats in shared memory → FP4 output, no BF16 HBM write).

### End-to-End Training Step — 7B Config (bs=16, seq=4096), 20 steps

| Mode | Time/step | Peak Memory | Notes |
|---|---|---|---|
| FP4 (no LN, software) | 142.24 ms | — | baseline, no LayerNorm |
| FP4 + separate LN | 168.08 ms | 11.99 GB | `nn.LayerNorm` + `MXFP4Linear` |
| FP4 + fused LN | 159.22 ms | 10.38 GB | `MXFP4FusedLNLinear` |

**Savings vs separate LN**: **8.9ms** faster (5.3% step speedup) + **1.61 GB** less memory.

---

## RTX 5090 Laptop GPU — 2026-03-11 (v2: warp broadcast, single block/warp)

Kernel version: `quantize_native_fp4.cu` v2 (all-32-threads-active + warp broadcast for both deterministic and stochastic kernels).

### Microbenchmark — Single Quantization Operation

| Tensor | Elements | Software | Native | Speedup |
|---|---|---|---|---|
| Input [65536, 8192] | 536.9M | 4.60 ms (295 GB/s, 22.7%) | 4.15 ms | 1.11x |
| Weight [11008, 4096] | 45.1M | 0.38 ms (302 GB/s, 23.2%) | 0.35 ms | 1.07x |
| Grad [65536, 11008] | 721.4M | 7.34 ms (249 GB/s, 19.1%) | 6.05 ms | 1.21x |
| **Average** | | **4.11 ms** | **3.52 ms** | **1.13x** |

### End-to-End Training Step — 7B Config (bs=16, seq=4096)

| Mode | Time/step | Speedup vs BF16 |
|---|---|---|
| BF16 baseline | 339.24 ms | 1.00x |
| FP4 software quant | 149.30 ms | 2.27x |
| FP4 native quant (estimated) | 144.61 ms | 2.35x |

Quantization overhead savings per step: ~4.69 ms.

---

## B200 — 2026-03-11 (partial — before stochastic kernel warp broadcast fix)

Kernel version: `quantize_native_fp4.cu` v2 (all-32-threads-active; deterministic kernel had warp broadcast, stochastic kernel still used `__shared__` + `__syncwarp()`).

### Microbenchmark

| Tensor | Software | Native | Speedup |
|---|---|---|---|
| Input [65536, 8192] | ~8.2 ms | ~6.5 ms | ~1.26x |
| Weight [11008, 4096] | ~0.69 ms | ~0.55 ms | ~1.25x |

### End-to-End Training Step — 7B Config

| Mode | Time/step | Speedup vs BF16 |
|---|---|---|
| BF16 baseline | 24.43 ms | 1.00x |
| FP4 software quant | 51.xx ms | 0.48x (slower!) |
| FP4 native quant | 31.60 ms | 0.77x |

---

## Kernel History

### v1 (original) — 87.5% warp waste
```
if (lane_id < 4) {
    // Only 4/32 threads do FP4 conversion — 28 threads idle!
}
```
Result: Native 2x **slower** than software on RTX 5090.

### v2 — all 32 threads active
- All 32 lanes load, reduce max, normalize
- `__shfl_down_sync` to get adjacent lane's value
- Even lanes pack and write via `pack_two_fp4_native`
- Scale broadcast via `__shfl_sync(0xffffffff, block_scale, 0)` — no shared memory, no `__syncwarp()`

PTX workaround for `.b8` output constraint (no 8-bit inline asm in nvcc):
```cuda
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
```

### v3 — software pipeline (BLOCKS_PER_WARP=4)
Each warp loads 4 MXFP4 blocks into registers before any computation, hiding the ~150-cycle HBM latency behind the `warpReduceMax` chain. Grid shrinks 4× (32 blocks/CTA). Adds ~12 registers/thread; 8 blocks causes register spill (regression on large tensors).

Result: RTX 5090 1.66x avg speedup; B200 1.68x avg speedup (same ratio — both compute-bound).

### layernorm_quantize_fused.cu — fused LN + quantize
One CTA per input row; dynamic shared memory holds H floats of normalized values on-chip. Eliminates the BF16 LayerNorm output HBM round-trip entirely.

Result: RTX 5090 4.03x faster than separate; B200 2.40x faster than separate. Training step savings: 8ms (RTX 5090), 2.3ms (B200).

### v6 / v7 — 128-bit loads, per-architecture dispatch
v5 issued one 64-bit load per thread and then blocked on it (the absmax reduction depends on
it), so bytes in flight = SMs x threads/SM x 8. That saturates consumer Blackwell but supplies
about half what Little's Law needs on B200, which has ~9x the bandwidth but only ~1.8x the SMs.
The same kernel measured 104% of copy ceiling on an RTX 5090 laptop and 26% on B200.

- **v6**: 4 lanes/block, 8 blocks/warp, one `uint4` (16 B) load, one 4-byte store (v5 issued
  two 1-byte stores). 30-33 registers, so B200 keeps full 2048-thread occupancy.
- **v7**: v6 with ILP=2 — two independent `uint4` loads issued before either is consumed,
  32 B/thread in flight, 40 registers.

Dispatch picks per architecture because the tradeoff inverts: on sm_100 v7's extra bytes in
flight beat its occupancy loss, while sm_120 is already bandwidth-saturated and v7's larger
register footprint is a net loss.

Result: B200 nearest 1.48x, stochastic 1.29x. RTX 5090 nearest unchanged (already at ceiling),
stochastic 1.22x.

### quantize_dual_output — scalar -> v2 -> v3
The original used 1024 threads each loading one scalar BF16: 2 bytes in flight per thread, 4x
worse than v5. It went unnoticed because `profile_quantization.py` only measures the native
`.so` path, so the v6/v7 work showed 1.25x there while 70B end-to-end did not move at all.

- **v2**: 128 threads per 32x32 tile, `uint4` loads, single 32-bit stores in both phases,
  three near-duplicate kernels collapsed into one `<STOCH_A, STOCH_B>` template. Phase A runs
  from registers so the barrier defers to Phase B, the only phase needing the transpose.
- **v3**: 64x64 tile. v2 capped *both* phases' contiguous store runs at 16 bytes — half a
  32-byte sector — because a warp spans 8 different rows in Phase A and 8 different columns in
  Phase B. The phases pull opposite ways (A wants wide tiles, B wants tall), so a square tile
  serves both and doubles each run to a full sector.

Result: RTX 5090 4.2-5.2x cumulative. **B200 gained from v2 (70B 1.48x -> 1.77x) but nothing
from v3** — its larger L2 and write-combining appear to absorb the half-sector writes that
stall consumer Blackwell.

### Lesson: pattern fixes do not transfer between Blackwell parts
Seen twice, in opposite directions. v6/v7's load-width fix was worth 1.48x on B200 and nothing
on the RTX 5090 (already saturated). v3's store-pattern fix was worth 2.26x on the RTX 5090 and
nothing on B200. Neither part predicts the other. Use `scripts/bench_quantize_mlp.cu` or a
same-box before/after on the part you actually care about.
