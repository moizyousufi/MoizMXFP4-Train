# Training performance: where an MXFP4 step's time goes

What limits the speedup of MXFP4 training on Blackwell, what was built to raise
it, and what was tried and did not work. The measured tables are in
[`BENCHMARKS.md`](BENCHMARKS.md); this document is the analysis that goes with
them.

## Summary (as of 2026-12-03)

- **One FFN block** on B200 runs 2.17x / 2.35x / 2.45x / 2.48x faster than BF16
  at the 7B / 13B / 30B / 70B shapes (65536 tokens, 2026-08-19), when the MLP is
  built with `mxfp4_gelu_mlp()` and its input carries a gradient. Built the
  obvious way, the 70B block runs at 2.02x: see
  [All sizes clear 2x](#all-sizes-clear-2x--but-read-the-harness-note-first-2026-08-19).
  The block harness has no later run recorded. With the kernels since, one
  width-8192 MLP's forward and backward measured 3.39-3.51x on B200 and
  3.53-3.57x on B300 (`BENCHMARKS.md`, 2026-12-02).
- **Whole models** are slower than the block suggests, because attention, norms,
  the loss and the optimizer cost both precisions the same: 2.69x at the
  70B-class width and 2.24x at the 7B class on B200, 3.10x on B300. The tables
  and how they were measured are in the [README](../README.md#results).
- **Against 8-bit training** (2026-12-03 to 12-05), counted as speed to the
  same loss on B200: MXFP4 in the MLPs with MXFP8 attention and LM head
  (torchao) reaches a given loss 1.44-1.66x / 1.71-1.97x faster than BF16 at
  the 7B / 70B class (token values from 0.35B and 114M). That is ahead of
  MXFP4 everywhere (1.36-1.55x / 1.63-1.87x), ahead of Transformer Engine's
  FP8 by 0-15% / 10-25% (TE estimated from its layer), and ahead of torchao's
  MXFP8 (1.26-1.32x / 1.42-1.48x). The 4-bit quality cost grew from 114M to
  0.35B:
  [`BENCHMARKS.md`](BENCHMARKS.md#mxfp4-against-8-bit-training-part-2-seeds-035b-transformer-engine-corrected-fp8-gemms-b200-2026-12-05).
- **The limit is power, not kernel quality.** Under sustained load the FP4 GEMMs
  run against the GPU's power limit with the clock pulled down, so the 4x that
  FP4 has over BF16 at peak rate is not available to training:
  [Sustained dense FP4 cannot reach the 4x rate](#sustained-dense-fp4-cannot-reach-the-4x-rate-and-the-reason-is-current-2026-08-17).
  In whole-model steps both precisions run at the limit, and the FP4 matmuls
  are 3.2-3.4x faster than BF16's there (2026-11-30, in the training project's
  records).
- **Quantization** was 17% of a 70B block step with the v3 kernel. The v4
  dual-output quantizer cut an 808M step's quantization activity from 13.39 to
  5.68 ms on B200:
  [Dual-output quantizer v4](#dual-output-quantizer-v4-and-corrected-stochastic-rounding-2026-09-24-now-default).
- **The order in which a GEMM visits its tiles** matters at width 8192 on B200.
  A swizzle of 8 along M keeps the cost per row flat from 8192 to 131072 rows
  per call, with bit-identical output:
  [FP4 GEMM tile order](#fp4-gemm-tile-order-2026-12-01-flat-cost-per-token-with-rows-on-b200).
- **B300** runs the B200 kernels unchanged and has its own FP4 main loop
  (variant `ultra`), which is 15-21% faster per GEMM and makes MXFP4 steps
  6-9% shorter: [B300](#b300-2026-12-02-same-kernels-3-8-faster-its-own-fp4-kernel-6-9-more).
- **Numerics.** Until 2026-08-19 every quantizer computed a block scale 4x too
  large, which confined FP4 to five of its eight magnitudes. Fixing it took the
  FP4 / BF16 final loss on the engine's teacher-fit harness from 1.59-1.90x to
  1.03-1.07x:
  [The block scale was 4x too large](#the-block-scale-was-4x-too-large--fp4-was-using-3-bits-of-4-2026-08-19).
  RHT is off by default: [RHT: leave it off](#rht-leave-it-off). Stochastic
  rounding of gradients is unbiased at every magnitude since v4:
  [`STOCHASTIC_ROUNDING.md`](STOCHASTIC_ROUNDING.md). Until 2026-12-03 the
  software codec (`dequantize()`, the software quantize kernels, `dither_scale`)
  used the wrong E2M1 values; the training path converts in hardware and was
  not affected, except in an install without the pre-built extension:
  [The software E2M1 codec](#the-software-e2m1-codec-disagreed-with-the-hardware-2026-12-03).
- **Measured and not kept:**
  - an 8-bit optimizer, 2.3x slower than AdamW on B200
    ([P1](#p1--8-bit-optimizer-implemented-measured-do-not-use-on-b200));
  - a row-major B operand for the weight gradient, which is not a valid
    quantization ([P2b](#p2b--row-major-b-for-grad_weight-not-feasible));
  - a 128x128 tile for the v3 quantizer
    ([reverted](#128x128-dual-output-tile-measured-regressed-reverted-2026-08-19));
  - bit-based scale selection and streamed wide loads, neither of which gained
    on B200 ([host results](#b200-host-results-and-gpu-follow-up-2026-09-21),
    [wide load-stream](#wide-load-stream-b200-follow-up-2026-09-24-no-gain-vs-narrow-policy));
  - registering the kernels as custom ops to remove graph breaks, which was
    slower ([whole-model speedup](#whole-model-speedup--what-the-block-number-becomes-in-a-transformer-2026-09-06)).

## How to read this document

- **Each section is a record as of its date.** Sections say what was known and
  measured then. A section that later work superseded starts with a *Status*
  note saying what replaced it.
- **Parts 1 to 3 are newest first; Part 4 is the first round,** kept as the
  record of where the engine started.
- **Compare absolute FP4 step time on one box, not ratios across boxes.** Two
  runs of one binary moved the 70B BF16 baseline by 3.3% while FP4 moved under
  1%, and two B200 instances differ by about 3.7% on both arms.
- **Whole-model numbers come from an internal, unreleased training project**
  built on this engine. Paths that start with `LLM_Project/`, the `b200_*` /
  `b300_*` archive names and commit hashes refer to that project's records and
  to this engine's private development history. They are not in this
  repository.

## Part 1: Whole steps and kernels (September to December 2026)

Newest first.

### B300 (2026-12-02): same kernels 3-8% faster; its own FP4 kernel 6-9% more

The engine builds for `sm_103a`, and its `sm_100` kernels run unchanged on
a B300 (1100 W, 126 MiB L2, 268 GiB). In whole steps at width 8192, MXFP4 is
5-8% shorter than on B200 and BF16 2-4% shorter: 2.78x for the 70B class at
full depth (B200 2.69x), and 2.43x for the 70B-class bounded hybrid at full
depth: the first two-depth fit of that hybrid, whose 8-layer model does not
fit a B200. CUTLASS's `Sm103` kernel (variant `ultra`, bit-identical outputs
at every shape tested) makes each GEMM 15-21% faster and MXFP4 steps 6-9%
shorter: 3.10x for the 70B class at full depth. B300's rated 1.5x FP4 does
not reach these shapes under its 1100 W limit. Numbers in `BENCHMARKS.md`.

### FP4 GEMM tile order (2026-12-01): flat cost per token with rows on B200

On B200, at width 8192, an FP4 call cost 14% more per token at 32768 rows
than at 8192. CUTLASS's default tile order walks one output tile row at a
time, and each row re-reads operand panels larger than the 126 MiB L2:
fc1's and fc2's weights are 128 MiB of FP4 and the head's 196 MiB.
`fp4_gemm_set_schedule("m", 8)` (raster along M, swizzle 8) serves 8 tiles
from each panel read. A layer's GEMMs then cost 27.1-27.5 ms per 32768 rows
from 8192 to 131072 rows, against 27.7-31.9, with bit-identical output. In
whole MXFP4 steps that is -10.7% / -5.3% / -2.1% (width-8192 hybrid at 32k,
width-8192 attention at 2k, width-4096 hybrid). Numbers are in
`BENCHMARKS.md`. The order is a launch argument, not a new kernel: every
variant takes it, and the defaults leave CUTLASS's arguments untouched.

### Dual-output quantizer v4 and corrected stochastic rounding (2026-09-24, now default)

**B200 validation** (`LLM_Project/benchmarks/20260924_v4_quantizer.md`,
archive `b200_v4_20260924_094344`): 215 engine tests pass under both kernels,
including the hardware `cvt.rs` unbiasedness and independence tests
(calibrated MSB-first).

Same-instance 808M / 4x2048 full coverage:
- FP4 step 41.22 -> 36.21 ms from v4 alone; quantization activity 13.39 ->
  5.68 ms.
- 30.64 ms together with fused Q/K/V, fused clipping and a CUDA-graphed step,
  against BF16 48.85 ms (**1.59x**).
- 4.43B eager: 1.97x.

B200 micro (ms, v3 -> v4):

| Shape | v3 | v4 | Speedup |
|---|---:|---:|---:|
| Nearest 8192x2048 | 0.0355 | 0.0125 | 2.8x |
| Stochastic 8192x2048 | 0.0452 | 0.0145 | 3.1x |
| GELU | 0.154 | 0.082 | 1.9x |
| GELU backward | 0.203 | 0.111 | 1.8x |
| LM-head gradient | 1.014 | 0.278 | 3.6x |

v4 is now the default; `MXFP4_DUAL_KERNEL=v3` restores v3.

#### The rationale, as recorded before the B200 run

The rest of this section was written before the validation above and is
kept as written. Where it says the B200 A/B is still needed, that A/B has
run: v4 is the default.

**Why the tile experiments stopped paying.** B200 Nsight Compute (archive
`b200_quant_counters_20260923_003853`) puts v3 at **51** (nearest) and **64**
(stochastic, fused GELU) executed thread-instructions per element, with 68-78%
of issue slots busy and "not selected" as the top stall. That instruction count
explains the kernel time (instructions / issue rate predicts ~44 µs against a
measured 45.2 µs on stochastic 8192x2048). At ~6.3 TB/s and 3.06 bytes per
element, B200 allows ~12-17 instructions per element before memory becomes the
limit. Tile shape, streaming loads and bit scales left the per-element count
alone, so each returned <=5%. Across the 808M step the 259 dual-quantize calls
move ~17.9 GB in 13.3 ms: ~1.34 TB/s, ~21% of the copy ceiling. The BF16 arm's
Triton GELU kernels reach 53-71% on the same instance.

`MXFP4_DUAL_KERNEL=v4` (`csrc/cuda/blackwell/quantize_dual_output_v4.cu`):
- one thread owns a whole 32-element block in both phases, so there are no
  shuffles or leader-only branches;
- branch-free exponent-bit scales, with a byte-exact out-of-line copy of v3 for
  subnormal/Inf/NaN blocks;
- packed BF16x2 absmax, scaling and `cvt.e2m1x2.bf16x2` for plain tensors;
- a cp.async tile in an XOR-swizzled buffer that is conflict-free for both row
  and column passes;
- scales staged and written as whole 512-byte swizzle blocks.

It covers whole 128x128 (plain) and 64x128 (GELU) tiles without RHT; other
calls use v3. Nearest, fused-GELU and GELU-backward outputs are
**byte-identical to v3**.

Static fast-path instruction estimates from offline `sm_100a` SASS (not B200
measurements):

| Path | Instructions per element |
|---|---:|
| Nearest | ~10 |
| Stochastic, hardware SR | ~15 |
| GELU forward | ~28 |
| GELU backward, hardware SR | ~40 |

The projected step total is ~13.3 -> ~5 ms of quantization activity. It needs
the B200 A/B.

**v3's stochastic rounding is biased above |x/scale| = 2.** It adds fixed
+-0.25 noise in scaled units and then rounds to nearest. E2M1 spacing is 0.5
below 2, 1 in [2,4) and 2 in [4,6].

| Scaled value range | v3 result, measured over 2,000 seeds |
|---|---|
| [0, 2) | unbiased |
| [2, 4) | +-0.203 bias (2.297 -> mean 2.094; 2.703 -> 2.906) |
| [4, 6] | identical to round-to-nearest (4.594 -> 4.000) |

That covers 15-30% of gradient elements, the largest in each block. The same
fixed-width noise is in `quantize_native_fp4.cu`. The bias is odd in x, so
`test_stochastic_dual_output_unbiased` could not see it: it averages signed
error over a symmetric distribution. Every MXFP4 loss delta recorded before
2026-09-24 used this rounding. Re-measured with v4 at 114M over 10k steps, the
loss moved within noise.

v4 rounds between the true neighbours:
- on `sm_100a` (and on `sm_103a` since the B300 port), the hardware
  `cvt.rs.satfinite.e2m1x4.f32` with 32 random bits
  per four elements; its nibble order is calibrated once at runtime;
- elsewhere, or with `MXFP4_SR_IMPL=sw`, exact software rounding in the E2M1
  code domain, floor(c(a) + U) with c(a) = min(2a, a+2, a/2+4).

`tests/test_dual_output_v4.py` checks:
- byte identity with v3 for nearest, GELU and GELU-backward outputs;
- identical scales between nearest and stochastic modes;
- that every stochastic code is a true E2M1 neighbour of the scaled value;
- per-value unbiasedness in both orientations;
- zero rounding correlation across neighbours and between A and B.

RTX 5090 Laptop, alternating fresh processes (ms, v3 -> v4, software SR):

| Shape | v3 | v4 |
|---|---:|---:|
| Nearest 8192x2048 | 0.0472 | **0.0172** |
| Stochastic 8192x2048 | 0.0565 | **0.0389** |
| GELU 8192x8192 | 0.273-0.281 | **0.261** |
| GELU backward 8192x8192 | 0.426 | 0.430 |
| Stochastic 8192x50304 | 1.900 | **1.762** |

Local 808M whole step: 230.53 -> 226.47 ms, with quantization activity
24.49 -> 20.54 ms. The 5090 is GEMM- and DRAM-bound at this shape, so these are
**not B200 predictions**. v4 stays opt-in until the same-instance B200 A/B
(`LLM_Project/scripts/b200_v4_ab.sh`).

### Wide load-stream B200 follow-up (2026-09-24, no gain vs narrow policy)

Same-instance 808M / 4×2048 BF16 **47.9998 ms**, best established FP4 narrow
policy **43.0258 ms**, all-wide streamed **43.2085 ms**, and hybrid
**42.9789 ms** (two run medians each). Hybrid's ~0.047 ms difference is beneath
the control's run variation and worsens GPU quantization activity by ~0.32 ms.
Keep `MXFP4_DUAL_WIDE_LOADS` unset for this B200 shape; source-level stack
removal alone did not overcome lost load overlap, especially in fused GELU
forward. The 20 B200 targeted tests pass. See `BENCHMARKS.md` for all controls.

The opt-in `MXFP4_DUAL_WIDE_LOADS=stream` retains the 64×128 dual-quantizer
tile but reads one per-thread BF16 input chunk at a time. B200-targeted codegen
eliminates its 48-byte local frame (80 B fused backward) without changing
packing or rounding. RTX 5090 local micro and whole-model screening improve
versus wide preload; they did **not** predict a B200 gain over the existing
narrow policy. Narrow 64×64 still wins or ties locally. See `BENCHMARKS.md` and
`LLM_Project/benchmarks/20260923_wide_stream.md` for exact tests and the paired
B200 A/B. The profile-backed policy remains the faster repeatable choice on the
new instance (43.0258 ms, matched 1.116× BF16); earlier instance absolute
times (41.2423 ms) are not a before/after baseline.

### Counter-backed 808M tile candidate (2026-09-23)

**B200 whole-step follow-up:** same-instance 808M / 4×2048 FP4 default
**41.8974 ms** versus `MXFP4_DUAL_TILE_POLICY=profiled` **41.2423 ms**
(two reversed pairs, 1.56% less step time). Matched BF16 **49.0006 ms**:
the ratio improves **1.1695× → 1.1881×**. Quantization GPU activity drops
~0.40 ms; 11 B200 tile tests pass. The policy remains opt-in for exactly the
profiled modes/shapes. See `BENCHMARKS.md` for the control details.

B200 Nsight Compute reports and ABBA kernel timings at 8192 rows show a
mode-dependent optimum: 64×64 reduces nearest/stochastic 2048-column and
50304-column stochastic times by ~4–6%, and fused GELU-backward 8192-column
time by 9.4%; fused GELU forward is 5.3% **slower** with 64×64. Stochastic
active warps improve from 46.6% to 68.5%; fused backward from 47.6% to 70.3%.
The smaller tile avoids a 48/80-byte thread-local stack frame, but these counters
do not attribute all speed gains to that memory alone. DRAM is not near peak.

`MXFP4_DUAL_TILE_POLICY=profiled` opts into 64×64 only for those measured
8192-row modes/shapes; all other shapes retain their prior tile, including the
65,536-token workload that favored 64×128. The matched B200 whole-model step
is measured above; the paired control is
`LLM_Project/scripts/b200_tile_policy_ab.sh`. Do not use a cross-instance comparison.
See `BENCHMARKS.md` and `LLM_Project/benchmarks/20260923_quant_counters.md`.

### B200 host results and GPU follow-up (2026-09-21)

The new B200 archive validates opaque boundaries + reuse at **43.61 ms** versus
BF16 **48.91 ms** and FP4 trace **56.24 ms** (averages of two run medians, 808M
4×2048). Quantization still occupies ~13.73 ms of ~40.48 ms summed GPU activity.
The opt-in candidate `MXFP4_DUAL_BIT_SCALE=1` replaces normal-range scale
selection with bit operations; default stays 0. Subsequent B200 validation found
no benefit: **43.58 ms legacy versus 43.69 ms candidate**, ~13.73 ms quantization
in both, and microbenchmark changes below 0.2%. The candidate passed 177 tests /
1 skipped on B200. Keep it disabled. See `BENCHMARKS.md` and
`LLM_Project/benchmarks/20260921_gpu_quantization.md` for validation and B200 A/B.

### Native host-overhead candidates (2026-09-21)

*Status: the B200 measurement this section asks for is the section above.
Opaque boundaries with cache reuse run the 808M step in 43.61 ms, against
56.24 ms traced.*

Nearest quantization no longer draws unused RNG seeds. Backward stochastic
rounding is retained; removing unused draws changes the subsequent RNG stream
relative to older runs with the same initial seed.

Two controls are opt-in:

- Set `MXFP4_COMPILE_BOUNDARY=opaque` **before importing the engine** to keep
  native linears/shared projections and native backward out of Dynamo. The
  surrounding model can still compile; default is `trace`.
- Construct `MXFP4Linear(..., reuse_weight_cache=True)` (or set the attribute
  before cache refresh) to reuse native packed-weight and scale storage. Call
  `sync_weights()` after optimizer updates, after **all** backwards using the
  previous cache. Buffer mutations increment autograd versions, so backwards
  using overwritten caches raise. The default remains fresh allocation.

Local RTX 5090 Laptop compiled full-model buffer-reuse A/B with opaque boundaries,
FP32 masters/moments and the Triton optimizer: 114M 8×1024 **45.86 → 45.88 ms**;
808M 4×2048 **229.96 → 230.70 ms**. No demonstrated throughput improvement.
114M allocation calls drop **1183 → 891**. B200 impact is unmeasured; neither
option establishes the 2–3× whole-model target. Raw benchmark metadata and B200
commands are documented in `LLM_Project/benchmarks/20260921_native_overhead.md`.

Reuse tests cover exact bytes including padding, seeded stochastic/RHT output,
eager/compiled training-update equivalence, buffer validation and stale-cache
backward detection. Full opaque engine suite: **175 passed / 1 skipped** locally.

### Whole-model speedup — what the block number becomes in a transformer (2026-09-06)

*Status: the B200 projection in this section was later measured. On the real
training path the 808M model runs at 1.74x and a 4.4B model at 2.12x
(2026-11-30), below the ~2.1x projected here for 808M; the tables by model
size are in the [README](../README.md#results).*

Everything in Part 2 is one FFN block. LLM_Project wires this engine into a full
GELU transformer (MLP and LM head as `MXFP4Linear`; the attention projections
are available but cost more loss than they return — see the coverage table in
`LLM_Project/MXFP4_STACK.md`),
and the whole-model ratio is governed by the GEMM share `g` of the BF16 step:
attention scores, norms, loss and optimizer are untouched by FP4, and FP4 adds
its own quantize on top. With ~2.5x GEMMs on B200, Amdahl gives **`g ≥ 83%`
for 2x end-to-end**.

RTX 5090, `torch.compile`d, one shape per process (running several shapes in
one process let dynamo's cache carry state between them and produced numbers
wrong by ~2x — recorded in LLM_Project/CLAUDE.md):

| shape | BF16 | MXFP4 | ratio | `g` |
|---|---|---|---|---|
| H=768, 12 L, 8×1024 (114M) | 93.9 ms | 45.0 ms | 2.09x | ~46% |
| H=2048, 16 L, 2×2048 (808M) | 293.7 ms | 120.7 ms | **2.43x** | **88%** |

At 808M the FP4 step is 63% GEMM, 26% attention, 15% quantize, 12% optimizer.
Projected to B200, treating GEMM+quantize as behaving like the block (2.5x,
quantize included) and the rest unchanged: `0.116 + 0.884/2.5` → **~2.1x**, no
margin; B200's higher compute-to-bandwidth ratio will push the bandwidth-bound
share up somewhat. Unmeasured on B200.

What moved the whole-model number on the 5090, in order: `torch.compile`
(1.48x → 1.88x at 8×512 — MXFP4 gains more from fusion than BF16 because its
step is more elementwise-heavy); cross-entropy on BF16 logits instead of a
1.65 GB FP32 upcast (1.92x → 2.08x at 8×1024; gradient error 7e-4, and the loss
*value* must then be reduced in fp32 or it is quantised to 0.03); the
scale-buffer zero-fill predicate (0.7%). What did not: registering the kernels
as `torch.library.custom_op` (15 graphs → 1, 45.61 vs 44.70 ms — reverted; the
`.item()` in the stochastic-rounding seed is the first break dynamo reports and
never the real one).

Sparse attention (QSA, LLM_Project) is numerically free with RoPE and a stage-1
warmup and lifts the compiled 8K ratio 1.56x → 1.78x; QSA+MXFP4 is 2.24x over
dense BF16 at H=768. The remaining levers are all kernel projects: FP4 attention
scores (six batched block-scaled GEMMs with per-axis quantization — the
dual-output constraint per head), RMSNorm + dual-output quantize fusion (the
existing `layernorm_quantize_fused.cu` is single-output and its autograd
function takes the `.t().contiguous()` path this document warns against), and a
fused optimizer + `sync_weights`. Ranked with costs in `LLM_Project/ISSUES.md`.

## Part 2: One FFN block on B200 (August 2026)

Everything in this part is one FFN block (two linear layers and a GELU) at the
7B / 13B / 30B / 70B shapes with 65536 tokens per step, measured with
`scripts/profile_full_training_step.py` and
`scripts/profile_layer_breakdown.py`. Newest first. These runs used the v3
dual-output quantizer and CUTLASS's default tile order; no later run of the
block harness is recorded here.

### Getting these numbers in your own model (2026-08-21)

The speedups below need the MLP wired specifically: `mxfp4_gelu_mlp()` rather
than two `MXFP4Linear`s around an `F.gelu`, an input that carries a gradient
(automatic inside a transformer), `AdamW(fused=True)`, and `sync_weights()` after
every optimizer step. Built the obvious way instead, a 70B block runs 2.02x
against 2.48x wired correctly — and none of that gap is kernel quality.

**[`CLAUDE.md`](../CLAUDE.md), "Building a model on this package"** has the details and the
reasoning. The failure mode worth knowing: the GELU fusion's two flags are halves
of one decision, and setting them inconsistently produces a silently wrong
gradient rather than an error.

### All sizes clear 2x — but read the harness note first (2026-08-19)

B200, 65536 tokens, one instance, three configurations:

| | old harness | input carries grad | + GELU fusion |
|---|---|---|---|
| 7B | 1.60x | 2.12x | **2.17x** |
| 13B | 1.84x | 2.28x | **2.35x** |
| 30B | 1.99x | 2.42x | **2.45x** |
| 70B | 2.02x | 2.42x | **2.48x** |

**Most of that jump is the harness, not the kernels.** The benchmark used to feed
the FFN block a `torch.randn` with `requires_grad=False`. No MLP inside a
transformer sees that — attention and a LayerNorm sit upstream — and the
difference is not cosmetic. With no input gradient, `fc1` skips `grad_input`
entirely and then materialises `grad_output.t().contiguous()`, 3.76 GB at 70B,
to get the col-major operand `grad_weight` needs. With one, it takes both
orientations from the single `quantize_dual_output` this library is built
around.

At 70B the gradient costs BF16 **+22.0 ms** (118.15 → 140.21) and FP4 **−0.45 ms**
(58.42 → 57.97). That asymmetry is the point and it is worth checking rather
than enjoying: both arms gain fc1's grad_input GEMM — 30.79 TFLOP, ~16 ms at
BF16's 1900 TFLOPS against ~6 ms at FP4's 5100 — and FP4's is more than offset by
dropping the transpose materialisation it was only doing because the dual path
was unavailable. BF16 never needed that transpose, so it has no offset.

So: **2.42x is the representative number and 2.02x is what the old harness
measured.** Both are in this file deliberately. `MXFP4_PROFILE_INPUT_GRAD=0`
reproduces the old configuration.

The GELU fusion adds the last 0.03-0.07x on top, and only fires here because the
input carries a gradient — its backward half needs the dual-output path. On the
old harness it was a 13B regression; the fusion did not change, the path it
needed was simply absent.

### 70B reaches 2.00x by fusing GELU into the quantize (2026-08-19)

*Status: followed by the section above. With an input that carries a
gradient, the backward half of the fusion applies too, and 70B reads 2.48x.*

The MLP wrote its hidden tensor, read it back to apply GELU, wrote it again, and
then read it a third time to quantize. `quantize_dual_output` was already
positioned to do the activation between its load and its store, so
`MXFP4Linear(gelu_input=True)` folds it in and the separate launch disappears.
Forward at 70B: 20.27 -> 18.35 ms.

| Model | BF16 | FP4-native | before | now |
|---|---|---|---|---|
| 7B | 24.20 ms | 15.60 ms | 1.52x | **1.55x** |
| 13B | 37.59 ms | 20.71 ms | 1.73x | **1.82x** |
| 30B | 61.33 ms | 31.76 ms | 1.90x | **1.93x** |
| 70B | 119.87 ms | 60.01 ms | 1.96x | **2.00x** |

Two things made it work that were not obvious going in:

**The tanh form, not erf.** The erf GELU is what torch defaults to and it only
absorbed half the launch: 1.104 ms on B200 against 2.072 standalone, because at
~20 ops per element the fusion was ALU-bound rather than bandwidth-bound. The
tanh form differs by 1.97e-4 relative against a quantizer whose own noise is
~3e-1 — 1519x below the floor — and absorbs to 0.349 ms. Precision the format
cannot represent is not worth paying for.

**aten::gelu_backward, not the formula.** Fusing the forward means the layer owes
a gradient w.r.t. the pre-activation. Written out as ~10 elementwise torch ops
that derivative measured 117.9 ms against the fused primitive's 3.9 — 30x — because
each op materialises a 7.5 GB fp32 temporary at 70B. It took backward from
36.8 ms to 88.4 and turned 1.96x into 1.10x before it was caught. In a CUDA
kernel those intermediates are registers; in torch they are HBM.

Accuracy is unchanged: 10.40 dB against an fp32 reference either way. The two
paths differ on ~0.4% of elements because the explicit one rounds to BF16
between GELU and quantize and the fused one does not.

Confirmed by a second run on the same instance: 1.56x / 1.79x / 1.94x / **2.00x**,
with 70B at 119.65 -> 59.88 ms. Run-to-run spread on one box is ~0.03x.

**2.00x is the line, not clear of it.** Cross-instance drift is ~3.7%, so this
demonstrates 70B *at* the target rather than reliably past it, and 30B is short
at 1.94x.

The backward half of the same fusion is built, tested and **not enabled here**,
because this benchmark cannot exercise it. It fuses into the dual-output
quantize, which a layer only takes when grad w.r.t. its input is required, and
`profile_full_training_step.py` feeds the block a plain `torch.randn` with no
`requires_grad`. Measured both ways on an RTX 5090:

| | unfused | fused | |
|---|---|---|---|
| input `requires_grad=False` | 4.525 ms | 5.347 ms | **-18%** |
| input `requires_grad=True` | 4.485 ms | 3.972 ms | **+11%** |

Enabled blind it took 13B from 1.82x to 1.69x. `mxfp4_gelu_mlp()` wires it for
real models, where an MLP has attention upstream and its input always carries
grad. **Profiling one FFN block fed directly by data exercises a backward path no
MLP inside a transformer takes** — making `x` require grad would be the more
representative harness, and is worth doing as its own change, evaluated on both
arms, rather than folded into a commit that needs it to look good.

### 128x128 dual-output tile: measured, regressed, reverted (2026-08-19)

The 64x128 tile fixed Phase A's scale-write runs (2 bytes -> 4) and was worth 5%.
Phase B's contiguous axis spans the tile's *rows*, so squaring the tile to
128x128 should have fixed that half too, and raised bytes-in-flight per thread
from 32 to 64 along the way. It needed BF16 staging to fit shared memory —
128x128 as float is 66 KB and B200 drops from 4 blocks per SM to 3.

It made things worse. Measured with `quantize_native` as an untouched control,
which read 2.681 ms on both instances and so makes them directly comparable:

| tile | dual_output(hidden) | vs 64x64 |
|---|---|---|
| 64x64 | 3.873 ms | — |
| 64x128 | **3.678 ms** | **−5.0%** |
| 128x128 + BF16 staging | 3.892 ms | +0.5% |

The square tile gave back the entire 64x128 gain. Reverted to 64x128.

Two candidates, not separated because the change was reverted as a unit: BF16
column reads in Phase B (a 260-byte row stride puts two elements per bank word,
and the +2 padding chosen to keep the stride odd in 4-byte banks may not survive
the narrower element), or ILP=4's register pressure costing occupancy on a
kernel whose whole problem is memory-level parallelism.

**Do not retry the square tile without separating those two first** — BF16
staging and the wider tile are independent changes and were made together, which
is why this measurement cannot say which one cost the 5%.

### Full step accounting, 70B, 65536 tokens (2026-08-18)

*Status: this is the v3 quantizer. v4 later cut an 808M step's quantization
activity from 13.39 to 5.68 ms on B200 (Part 1).*

| | forward | backward | total | share of step |
|---|---|---|---|---|
| GEMM | 13.83 ms | 26.34 ms | 40.16 ms | **64%** |
| quantize | 4.75 ms | 6.26 ms | 11.01 ms | **17%** |
| unaccounted | 1.40 ms | 2.97 ms | 4.37 ms | 7% |
| total | 19.98 ms | 35.56 ms | 55.54 ms | |

Plus ~4.96 ms of optimizer, against a ~63 ms step.

Backward is 1.78x forward, 74% GEMM and 18% quantize (forward: 69% and 24%).
Parts sum to within 8% of the composed whole on both halves.

So quantize is **17% of a step, not 8%**, and at 25-29% of the copy ceiling it
is the one large component still far from its hardware limit. Reaching 60% of
ceiling would take it from 11.0 ms to about 5 ms — **9% of the step**, which is
the largest single win still identified. Two things account for most of the gap,
both now measured rather than guessed:

| | cost | worth |
|---|---|---|
| swizzled scale write | 19% of quantize | ~3.3% of step |
| stochastic rounding | 31-35% on grad quantizes | ~2.4% of step |

The GEMMs, by contrast, are 64% of the step and clock-limited: the backward
GEMMs sample 1170-1361 MHz against a 1965 MHz boost at 913-1008 W, hard against
the power ceiling. That is where the time is, and it is not recoverable by
tuning.

### Stochastic rounding costs 35% on B200, not the ~25% long quoted (2026-08-18)

*Status: this is the v3 kernel. With v4's hardware rounding the stochastic
8192x2048 quantize takes 0.0145 ms against 0.0125 for nearest on B200, 16%
more (`BENCHMARKS.md`, 2026-09-24).*

Measured by running the identical grad tensor through both modes:

| tensor | stochastic | nearest | cost |
|---|---|---|---|
| grad_out fc2 [65536, 8192] | 1.428 ms | 1.060 ms | +35% |
| grad_out fc1 [65536, 28672] | 4.829 ms | 3.678 ms | +31% |

1.52 ms per step, ~2.4%. The ~25% figure came from an old single-output
measurement and had never been rechecked on the dual path; on an RTX 5090 the
same measurement reads 10%, so this is another number that does not transfer
between parts.

It is required for unbiased gradients and is not up for removal — that is the
paper's central claim. But `noise_run8_dual` runs two splitmix32 per 8 elements,
and BENCHMARKS.md already records that this makes the stochastic path
compute-bound rather than bandwidth-bound. A cheaper unbiased noise source is a
real 2.4% and does not touch the math that makes the estimator unbiased.

### Quantize: where it actually goes, and what the wider tile bought (2026-08-18)

*Status: this is the v3 kernel. The 128x128 tile proposed at the end of this
section regressed when tried on v3 ("128x128 dual-output tile" above); v4
uses one, with its scales written as whole 512-byte blocks (Part 1).*

Quantize is 24% of the 70B forward. Measured against a per-run copy ceiling
(~6300 GB/s on B200), the kernels are far from it, and the reason splits in two:

| | ms | GB/s | % ceiling |
|---|---|---|---|
| quantize_native, flat unswizzled scales | 2.247 | 2117 | 34% |
| quantize_native, swizzled scales | 2.681 | 1774 | 28% |
| quantize_dual_output | 3.680 | 1564 | 25% |

The swizzled scale write costs 19%. `write_scale_swizzle`'s only contiguous
dimension is `c%4`, so a tile spanning W columns emits its E8M0 bytes in runs of
`min(W/32, 4)` — 2-byte runs at TN=64.

Widening the dual-output tile to TN=128 makes those 4-byte runs and, since
threads stay at 512, puts 32 B in flight per thread instead of 16. Same-instance,
with `quantize_native` as an untouched control:

| | before | after | |
|---|---|---|---|
| dual_output(hidden) [65536, 28672] | 3.873 ms | 3.680 ms | −5.0% |
| dual_output(input) [65536, 8192] | 1.111 ms | 1.061 ms | −4.5% |
| quantize_native (control) | 2.688 ms | 2.681 ms | unchanged |

**5%, against a projection of 15-20%.** The projection was wrong because a
4-byte run still fills only an eighth of a 32-byte sector — halving the number
of runs does not halve the cost of writing them. Worth keeping (it is free and
bit-identical) but it is not the fix.

The fix that would work is a 128x128 tile. At TM=128 a tile's scales occupy a
complete 512-byte swizzle block rather than half of one, so they can be staged
in shared memory and written as 512 contiguous bytes. That needs BF16 staging to
fit the shared-memory budget (`smem` is currently `float`, which is 2x larger
than the BF16 it holds and therefore lossless to narrow).

An earlier revision of this section concluded "quantize is under 8% of a step,
so it is not where the remaining time is." **That was wrong**, and wrong in the
characteristic way: it reasoned from forward alone, because forward was all that
had been profiled. Backward quantizes too, on larger tensors and in the more
expensive rounding mode. The corrected figure is in "Full step accounting"
above.

### Why the GEMM benchmark disagreed with the training path — RESOLVED (2026-08-17)

`scripts/bench_fp4_gemm_configs.cu` measured the same configs on the same shapes
~1.24x faster than `scripts/profile_layer_breakdown.py` measured them in situ.
Six structural explanations were eliminated by measurement, none of them the
cause: dispatch selection (the verbose log shows the intended config), workspace
memset (0 bytes), output allocation (0.004 ms for 3.76 GB), cluster shape (both
`<2,1,1>`), `hw_info` (SM100 ignores user SM counts outright), and per-call
`can_implement()` + `initialize()` (+0.0% to +0.5%).

The cause was the benchmark's operands. It memset A and B to a constant `0x42`
and every E8M0 scale to 127, so every FP4 multiply in the array computed the
same product on every cycle. Switching activity drives current and current
drives the clock:

| | clock sampled during the loop | time |
|---|---|---|
| bench, constant operands | 1965/1965 MHz | 6.150 ms |
| training path, same config and shape | 1196/1200 MHz | 7.581 ms |

At 467 W the training path is nowhere near a power limit, and the tight mean/max
spread rules out an average of idle and boost — it is genuinely clock-capped
where the benchmark is not.

*Later readings disagree with the 467 W: the benchmark itself, on random
operands, sampled 940-1010 W ("Sustained dense FP4" below), the backward
GEMMs 913-1008 W ("Full step accounting" above), and whole-model steps run
at the 1000 W limit. Read this section for the operands and the clock, not
for the power figure.*

With random operands the two agree:

| shape | bench | in situ | gap |
|---|---|---|---|
| fc1 | 7.603 ms | 7.581 ms | 0.3% |
| fc2 | 6.025 ms | 5.941 ms | 1.4% |

**This is what the retracted 1:8 transfer rate actually was.** The K-dispatched
tiles measured 22-25% faster in isolation and 2-4% end-to-end because the
isolated number was taken at a clock the training path never reaches. There is
no general rule about GEMM wins transferring at some ratio; there was a
benchmark measuring under conditions the real workload does not have.

The cuBLAS BF16 reference is affected too — 13.801 -> 16.326 ms on the forward
shape — so every FP4:BF16 ratio this benchmark printed was also wrong, in the
conservative direction.

### The corrected benchmark predicts in-situ deltas, not just absolutes (2026-08-17)

Same-instance A/B of the single-tile change against the K-dispatch it replaced,
with the BF16 arm holding at 119.61 -> 119.53 ms to confirm the box was stable:

| | K-dispatch | single tile | benchmark predicted |
|---|---|---|---|
| fc1 | 7.581 ms @ 1196 MHz | 7.499 ms @ 1469 MHz | 7.603 -> 7.527 ms |
| delta | | **-1.1%** | **-1.0%** |

The benchmark called the change to within 0.1 points. It is now usable both for
absolute GEMM time (within 1.4% in situ) and for deciding whether a config
change is worth making — neither of which was true while it ran on constant
operands.

End-to-end that is worth 62.21 -> 61.75 ms at 70B, about 0.7%. fc1 is roughly
12% of the step, so a 1.1% win there cannot be more than about 0.13% of it; the
rest is noise. **This is what a GEMM config win actually looks like end to end.**
Not the 1:8 rule that was retracted, and not the 15% the 68% GEMM share might
suggest — the share bounds what *all* GEMM work could ever be worth, not what
re-picking a tile near the optimum returns.

### Sustained dense FP4 cannot reach the 4x rate, and the reason is current (2026-08-17)

Every FP4 config throttles under sustained load. The benchmark samples 1424-1639
MHz on random operands against a 1965 MHz boost, at 940-1010 W — hard against
the power limit, unlike the constant-operand run which sat at 1965 MHz on 604 W.

That caps what the ratio can be. On the forward shape the best config reaches
4090 TFLOPS against cuBLAS BF16's 1886, so 2.17x — 54% of the 4x the hardware
allows. Roughly three quarters of the shortfall is the clock itself (1500/1965 =
76%), which no tile shape, schedule, or epilogue recovers.

So **4x is a peak-rate figure and not a target for sustained training.** Plans
built on closing the gap to 4x are budgeting for headroom that the power limit
has already spent.

### The tile ranking changed with the operands (2026-08-17)

Re-run on random data, `<256,256,128>` wins every training shape (ms, B200,
65536 tokens):

| shape | K | `<256,256,256>` | `<256,128,256>` | `<256,256,128>` |
|---|---|---|---|---|
| fwd | 8192 | 8.219 | 7.603 | **7.527** |
| grad_input | 28672 | 6.700 | 7.421 | **6.025** |
| grad_weight | 65536 | 6.588 | 7.253 | **5.838** |

`<256,128,256>` led only on the constant-operand sweep. The K-dispatch it
motivated has been removed: one tile wins everywhere, so there is no threshold
to defend. Against the original `<256,256,256>` the change is worth 8.4% / 10.1%
/ 11.4% — a real win, an order smaller than the 22-25% first claimed.

### End-to-end step on the old harness (2026-08-19)

*Status: superseded as the representative number by "All sizes clear 2x"
above. This table feeds the block an input without a gradient, which no MLP
inside a transformer sees.*

Measured with `scripts/profile_full_training_step.py`.
Single FFN block, batch=16, seq=4096 (65536 tokens), 50 iterations, AdamW optimizer.

| Model       | BF16  | FP4-sw  | sw/BF16 | FP4-native | nat/BF16 | FP4+8bit |
|-------------|-------|---------|---------|------------|----------|----------|
| 7B  (H=4096, FFN=11008) |  24.20 ms |  18.17 ms | 1.33x |  15.60 ms | **1.55x** | 18.28 ms (1.32x) |
| 13B (H=5120, FFN=13824) |  37.59 ms |  27.20 ms | 1.38x |  20.71 ms | **1.82x** | 23.41 ms (1.61x) |
| 30B (H=6656, FFN=17920) |  61.33 ms |  43.90 ms | 1.40x |  31.76 ms | **1.93x** | 36.29 ms (1.69x) |
| 70B (H=8192, FFN=28672) | 119.87 ms |  84.14 ms | 1.42x |  60.01 ms | **2.00x** | 69.03 ms (1.74x) |

These are real per-step milliseconds. Every absolute figure in earlier revisions of this file
was produced by the broken profiler and was roughly 1/50th of a step mislabelled as seconds;
the ratios were unaffected.

Progression on B200 across this round of work: 7B 1.36x -> 1.51x, 13B 1.41x -> 1.71x,
30B 1.30x -> 1.84x, 70B 1.47x -> 1.87x.

**Correction (2026-08-13): the 4x figure below replaces an earlier claim that FP4 is
2x BF16 dense on B200, which was wrong.** Blackwell tensor-core rates double per precision
halving, so BF16 -> FP8 -> FP4 is 4x. The earlier claim led to the conclusion that ~1.87x was
"~94% of the structural ceiling" and that further GEMM work was single-digit. Measured at 70B
(M=65536, K=8192, N=28672, 30.78 TFLOP):

    cuBLAS BF16    22.66 ms -> 1.36 PF   ~60% of the 2.25 PF dense peak
    our FP4 GEMM   ~8.14 ms -> 3.78 PF   ~42% of the 9.00 PF dense peak

The FP4 kernel is *less* efficient than cuBLAS's BF16 on hardware giving it 4x the headroom,
so the GEMM config is worth sweeping rather than assumed optimal. Use
`scripts/bench_fp4_gemm_configs.cu`, which measures cuBLAS BF16 in-process on the same shape
and reports the achieved fraction of 4x, so no datasheet peak is assumed.

The 30B jump came in two parts. Vectorizing `quantize_dual_output` lifted 70B (the only size
then above the gate) from 1.48x to 1.77x. Dropping the gate back to 100M then brought 30B
from 1.42x to 1.82x — and revealed that the gate no longer costs forward time at all
(30B forward 0.21 -> 0.20s while backward fell 0.56 -> 0.41s). Emitting both orientations
is now nearly as cheap as emitting one, so the only remaining argument for a floor is
grad_weight GEMM efficiency at small tile counts. See P0.

The FP4+8bit column is a regression at every scale — see P1.

**Compare FP4 absolute step time, not the ratio.** Two runs of an identical binary on the
same B200 moved the 70B BF16 baseline 2.40s -> 2.48s (+3.3%) while FP4 moved 1.22s -> 1.21s
(<1%). The headline ratio swung 1.97x -> 2.05x on noise alone. The BF16 arm is the unstable
one, so ratio deltas below ~0.08x mean nothing; FP4 absolute time is stable to under 1% and is
the number to compare. Cross-instance is worse still (~3.7% on both arms).

### Component breakdown, 70B, old harness (2026-08-19)

*Status: the table is the 2026-08-19 run on the old harness. The paragraphs
under it are older: they predate the GELU fusion, when the forward took
19.98 ms.*

| Component  | BF16     | FP4-native | Speedup |
|------------|----------|------------|---------|
| Forward    | 45.72 ms | 18.35 ms   | 2.49x   |
| Backward   | 69.23 ms | 36.11 ms   | 1.92x   |
| Optimizer  |  4.17 ms |  4.80 ms   | 0.87x   |

Forward at 19.98 ms is independently confirmed by `scripts/profile_layer_breakdown.py`, which
measures the same computation at 19.99 ms by a different method. Two instruments agreeing is
what makes these the first trustworthy absolute numbers in this file.

Forward recovered to ~2.2x once `quantize_dual_output` was vectorized (it had fallen to 1.36x
because the dual-orientation emit ran on the slow scalar kernel).

The optimizer was the last component losing to BF16 (0.57x). `sync_weights()` runs inside
that measurement and had the same three anti-patterns forward did — two quantize passes, a
BF16 transpose, two `to_blocked()` launches — so routing it through `quantize_dual_output`
took it to 0.89x, near parity. It will not reach 1.0x: AdamW over BF16 masters plus two FP4
caches is inherently more traffic than BF16 alone.

Optimizer is slower than BF16 due to the dual weight cache (extra memory pressure).

### Forward-only speedup, single layer (recorded by 2026-08-06)

Measured with `profile_performance.py`, a script since removed.

| Model | BF16 GEMM | FP4 nearest | FP4 stochastic | GEMM% | Quant% |
|-------|-----------|-------------|----------------|-------|--------|
| 7B    | 4.02ms    | 1.75ms (2.29x) | 2.29ms (1.81x) | 49.4% | 48.9% |
| 13B   | 6.66ms    | 2.99ms (2.22x) | 3.28ms (2.01x) | 54.4% | 44.2% |
| 30B   | 11.37ms   | 5.01ms (2.27x) | 5.28ms (2.15x) | 62.2% | 36.7% |
| 70B   | 22.66ms   | 10.97ms (2.06x) | 11.54ms (1.96x) | 74.2% | 25.2% |

### Quantization kernel performance, `profile_quantization.py` (2026-08-06)

| Tensor                     | nearest | stochastic | BW (GB/s) | % of B200 peak |
|----------------------------|---------|------------|-----------|----------------|
| Weight [28672, 8192] 235M  | 0.25ms  | 0.36ms     | 1551      | 19.4%          |
| Activation [65536, 8192] 537M | 0.57ms | 0.80ms   | 1584      | 19.8%          |
| Grad [65536, 28672] 1879M  | 1.97ms  | 2.76ms     | 1604      | 20.0%          |

Stochastic rounding adds ~26% overhead vs nearest uniformly across all tensor sizes.
TMEM swizzle (`to_blocked`) overhead: ~7% on top of quantization.

**This table only measures the native `.so` path.** Once the FP4 grad_weight gate is on,
every quantization in forward and backward goes through `quantize_dual_output` instead, which
this script never exercises — which is why v6/v7 showed 1.25x here while 70B end-to-end did
not move at all. The empirical B200 copy ceiling is ~6205 GB/s, not the 8000 GB/s the
percentages above are computed against, so real utilization is ~25%.

## Part 3: Numerics (August to December 2026)

What MXFP4 costs in accuracy on the engine's own harness, a fixed FFN teacher
fit (`scripts/train_comparison.py`), and the bugs that explained most of it.
Newest first. What MXFP4 costs a language model is measured in the training
project: see the [README](../README.md#results).

### The software E2M1 codec disagreed with the hardware (2026-12-03)

The software quantize kernels and `dequantize()` encode and decode E2M1 with
two functions in `csrc/common/mxfp4_format.h`. Both followed a format with
half of E2M1's magnitudes, the 3.0-maximum picture that the
[block-scale fix](#the-block-scale-was-4x-too-large--fp4-was-using-3-bits-of-4-2026-08-19)
corrected everywhere else:

- `fp4_e2m1_to_float` decoded code `0b001` as 0.25. E2M1's one subnormal is 0.5.
- `float_to_fp4_e2m1` encoded [0.5, 1) as 1.0 or 1.5 and everything from 4 up
  as 6, and never carried a mantissa round-up into the next exponent.
- The software stochastic kernels rounded to integers before encoding. That
  skips 0.5 and 1.5, and reaches 5, which E2M1 does not have; with the encoder
  above, 4 and 5 became 6.

**What it affected**: `dequantize()` / `dequantize_mxfp4()`, the software
`matmul()`, the `dither_scale` mode, and `quantize()` with `use_native=False`
or without the pre-built extension. **What it did not**: the training path as
installed. `quantize_dual_output` (v3 and v4) and `quantize_native()` convert
with the hardware `cvt`, and the FP4 GEMM decodes in the tensor cores, so every
published speedup and every accuracy result, all measured on the native path,
stands. The exception is an install without the pre-built extension:
`blackwell.py` warns at import, and `MXFP4Linear` then quantizes its weight
cache, and the gradients of its single-output branch, with the software
kernels, so a model trained that way before the fix trained on wrong values.
None of the training project's 45 run logs that record the import shows that
warning. The software path's published numbers (the "FP4-sw" column above) are
timings.

Measured on the RTX 5090 Laptop, codes decoded with OCP E2M1 (what the tensor
cores read), before and after the fix:

| | Before | After |
|---|---:|---:|
| Software nearest, Gaussian data: elements whose code differs from `cvt.rn.satfinite` | 37.9% | 0% |
| Software nearest SQNR (hardware: 18.76 dB) | 11.88 dB | 18.76 dB |
| Software stochastic, E[q(4.41)] / E[q(5.19)] (block scale 1) | 6.000 / 6.000 | 4.406 / 5.185 |
| `dither_scale` after the 4/3 scale-back, E[q(4.41)] / E[q(5.19)] | 5.222 / 7.565 | 4.407 / 5.188 |

Below 2 the old stochastic paths were unbiased; the error was in the encoding
and above 4. The encoder now rounds to the nearest E2M1 value with ties to the
even code and saturates at 6, which is `cvt.rn.satfinite`'s behaviour code for
code, and one helper, `float_to_fp4_e2m1_stochastic`, rounds between true E2M1
neighbours for every software stochastic path. `tests/test_e2m1_codec.py` holds
the decoder to the OCP values, software nearest to the hardware byte for byte
(ties included), and all five software stochastic paths to unbiasedness on
[0, 6]; on the code before the fix 13 of its 14 tests fail.

### The block scale was 4x too large — FP4 was using 3 bits of 4 (2026-08-19)

Chasing the convergence gap led to the cause. Every quantize kernel computed the
E8M0 block scale as `2^floor(log2(absmax))`, which puts a block's absmax in
`[1, 2)` — so the quantizer only ever reached the magnitudes `{0, .5, 1, 1.5, 2}`,
five of E2M1's eight. The codes 3, 4 and 6 were never emitted. A four-bit format
was delivering about three bits.

Two mistakes reinforced each other. `FP4_MAX_NORMAL` was `3.0f` when E2M1's
largest magnitude is `6.0` (1.5 × 2²), and the guard meant to catch an
overlarge absmax (`if absmax/2^exp > FP4_MAX_NORMAL`) could never fire, because
`absmax / 2^floor(log2(absmax))` is in `[1, 2)` by construction. A dead guard
hid a scale that was 4x too large.

The OCP MX spec sets `X = 2^(floor(log2(absmax)) - emax_elem)`, and `emax_elem`
is 2 for E2M1. Applying that and correcting the constant, SQNR against fp32 over
32-element blocks:

| distribution | before | after |
|---|---|---|
| gaussian | 11.59 dB | **18.75 dB** |
| uniform | 18.06 dB | **20.11 dB** |
| 1% x20 heavy | 12.20 dB | **15.32 dB** |
| lognormal | 10.46 dB | **16.10 dB** |

Better on every distribution — this is not a trade. Through the real layer,
`accuracy_report.py` forward SQNR on Gaussian input goes **10.41 dB -> 16.36 dB**.

#### What it fixes downstream

**Convergence.** On the teacher fit, FP4/BF16 final loss goes **1.25x -> 1.04x**,
and the split shows why: representation cost 1.33x -> **1.07x**, optimization
cost 1.09x -> **1.01x**. The forward floor that was the entire convergence gap
is largely gone.

**RHT.** It now helps where it should. On heavy-tailed input, forward SQNR with
RHT goes 14.07 -> **16.01 dB**, a 1.94 dB *gain*; before the fix RHT *lost* 1.0 dB
on the same data. With values confined to `[1, 2)` there was no range for a
flatter distribution to exploit, so the rotation could only add its own error.
The earlier conclusion that "RHT is applied to a uniform weight and moves the
wrong way" was measuring this bug, not RHT.

**The long-standing test failure.** `test_matmul_stochastic_unbiased` had failed
for the whole of this work. It passes now. Averaging 2000 stochastic trials used
to plateau at 0.588 mean abs error instead of falling as 1/sqrt(n) — a real bias,
caused by the quantizer being confined to a coarse five-level grid.

#### If you change a quantize kernel, rebuild the pre-built extension

`quantize_native_fp4.cu` and `layernorm_quantize_fused.cu` live in the pre-built
`.so`, not the JIT set. Changing the scale in both places and rebuilding only the
JIT half made five cross-path consistency tests fail, correctly — they compare
the two paths against each other. `pip install -e .` after touching either file.

### Why FP4 shows 1.6-1.9x the final loss (2026-08-19)

*Status: the tables in this section were measured before the block-scale
fix. After it the same split reads 1.07x for representation and 1.01x for
optimization (above). The method and the conclusion about the ratio stand.*

`scripts/why_fp4_loses.py`. Two questions the convergence table cannot answer,
because it only ever trains a mode and scores it against itself.

#### It is representation, not optimization

Train in one precision, evaluate the same weights in both:

| weights | forward | loss | vs ref |
|---|---|---|---|
| bf16 | bf16 | 0.1189 | 1.00x |
| bf16 | **fp4** | 0.1581 | **1.33x** |
| **fp4** | bf16 | 0.1299 | **1.09x** |
| fp4 | fp4 | 0.1491 | 1.25x |

FP4 training finds weights only **9%** worse than BF16's — the optimizer is
working. The forward pass's noise floor is essentially the whole cost. Note also
that fp4/fp4 (1.25x) beats bf16-weights/fp4-forward (1.33x): FP4 training
partially adapts to its own quantization, which is quantization-aware training
doing what it should.

**This is why stochastic rounding buys nothing measurable.** SR only reaches
`grad_output`; `MXFP4Linear` hard-codes `nearest` for activations and cached
weights. A gradient-side fix cannot move a floor set by the forward. Anything
that improves FP4 convergence has to improve forward numerics.

#### The ratio is mostly a property of the task

FP4/BF16 final loss is the added error divided by whatever the task bottoms out
at. Sweeping an irreducible noise floor into the targets:

| target noise | BF16 | FP4 | added | ratio |
|---|---|---|---|---|
| 0.00 | 0.1189 | 0.1491 | 0.0302 | 1.25x |
| 0.05 | 0.1213 | 0.1514 | 0.0301 | 1.25x |
| 0.10 | 0.1289 | 0.1590 | 0.0301 | 1.23x |
| 0.20 | 0.1589 | 0.1892 | 0.0303 | 1.19x |
| 0.40 | 0.2800 | 0.3101 | 0.0301 | 1.11x |

**The added error is constant to three decimal places.** Only the denominator
moves. A noiseless teacher fit bottoms out near zero, which is the extreme end
of that sweep — and it is exactly what the convergence table measures.

So **"MXFP4 costs 1.6-1.9x" is not a claim this harness supports.** It measures a
fixed absolute degradation against a task engineered to have no floor. Real
training data carries irreducible entropy and LM cross-entropy settles around 2-4
nats, where the same absolute cost reads far smaller.

What would settle it is real LM training, which the training project does
(10k steps of C4: the accuracy figures in the [README](../README.md#results)).
A fixed-FFN teacher fit cannot stand in for it, and the convergence numbers below should be read as a regression guard on
numerics changes rather than as an estimate of what MXFP4 costs a language model.

### Convergence baseline (2026-08-19, B200): 3-7% from BF16 after the scale fix

`scripts/train_comparison.py`, 1000 steps, AdamW lr=1e-4, fixed FFN teacher,
65536 tokens.

| Model | BF16 | FP4-nearest | FP4-stochastic | FP4/BF16 | before the scale fix |
|-------|------|-------------|----------------|----------|---------------------|
| 7B | 0.605 | 0.641 | 0.641 | **1.06x** | 1.85x |
| 13B | 0.930 | 0.992 | 0.988 | **1.07x** | 1.86x |
| 30B | 1.563 | 1.641 | 1.641 | **1.05x** | 1.90x |
| 70B | 2.953 | 3.031 | 3.016 | **1.03x** | 1.59x |

**3-7% from BF16, and the plateau is gone.** Every FP4 curve now descends
monotonically to step 900 (7B: 2.64 -> 0.641) where they used to bottom out
around step 300-400 and climb. That shape was never a property of MXFP4 — it was
the quantizer confined to five of E2M1's eight magnitudes, so the error floor sat
where a three-bit format's would.

Everything the old baseline concluded from these numbers should be read as
describing that bug. In particular the note that FP4 "plateaus and then
regresses" and the search for a gradient-side explanation: the cause was in the
forward, in the scale.

#### Stochastic rounding still shows no measurable benefit, and that is expected

+0.0% / +0.4% / +0.0% / +0.5% across the four sizes. `MXFP4Linear` hard-codes
`nearest` for activations and cached weights, so SR only ever reaches
`grad_output`, and `scripts/why_fp4_loses.py` shows the remaining gap is
representation (1.07x) rather than optimization (1.01x). A gradient-side
technique cannot move a floor set by the forward. This is not evidence against
stochastic rounding; it is evidence that this task is not sensitive to the thing
SR fixes.

#### RHT: leave it off

**Recommendation: use MXFP4+SR (mode 4 of the paper's reference implementation),
not MXFP4+RHT+SR (its mode 3).**
RHT is off by default on every layer class and should stay off. It costs ~8% of
step time and, on the convergence harness, 1.35 against nearest's 0.64 at 7B.
There is no measured configuration in this repo where turning it on helps.

That contradicts the paper, which recommends mode 3, so the reasoning matters:

7B 1.351 against nearest's 0.641, and worse with scale. But per-tensor it now
behaves as theory predicts — on heavy-tailed input `accuracy_report.py` shows
forward SQNR **14.06 -> 16.01 dB with RHT**, a gain, where before the scale fix
it lost 1.0 dB.

The teacher task feeds Gaussian inputs (absmax/std 2.37), which is what RHT
drives blocks toward, so a loss there is the documented expectation. What is not
explained is the size: 0.7 dB of per-tensor SQNR against 2.1x of final loss. That
gap is the remaining open question on RHT, and it is now a much smaller problem
than it looked.

### RHT does not fix the plateau (2026-08-18, B200)

*Status: measured before the block-scale fix above, which changed these
numbers. After the fix RHT gains 1.94 dB on heavy-tailed input where it lost
1.0 dB here, and the diagnosis below ("applied to a uniform weight") turned
out to be measuring the scale bug. The current position is "RHT: leave it
off" above. This section is kept for its method and its retractions.*

The hypothesis recorded in the convergence baseline of the time — that RHT
attacks the error floor and should close the 1.6-1.9x convergence gap — **is
not supported**. Adding the paper's
mode 3 (MXFP4+RHT+SR) as a fourth arm, 1000 steps, same harness:

| Model | BF16 | nearest | stochastic | RHT+SR |
|-------|------|---------|------------|--------|
| 7B  | 0.605 | 1.117 | 1.109 | **2.094** |
| 13B | 0.930 | 1.711 | 1.680 | **3.391** |
| 30B | 1.563 | 2.969 | 3.000 | **5.938** |
| 70B | 2.969 | 4.688 | 4.719 | **11.563** |

RHT is 1.9-2.5x *worse* than plain FP4, and the penalty grows with model size.

#### It is not a numerics bug

Per-tensor accuracy under RHT is only mildly worse, and the penalty is flat in
both the contraction depth and the batch size — measured on an RTX 5090, layer
`in x 512`:

| in_features | K blocks | fwd SQNR no-RHT | fwd SQNR RHT | penalty |
|---|---|---|---|---|
| 512 | 16 | 9.99 dB | 8.79 dB | 1.20 dB |
| 2048 | 64 | 9.74 dB | 8.51 dB | 1.23 dB |
| 8192 | 256 | 9.73 dB | 8.50 dB | 1.23 dB |

grad_input is a constant 1.14 dB worse from batch 2048 to 65536; grad_weight is
unchanged (within ±0.03 dB). A 1.2 dB penalty that does not grow cannot produce
a 2.5x training gap that does. Whatever is happening is in the dynamics, not the
arithmetic — so the rotation is cancelling correctly and this is not a
`_require_rht_shapes` style mismatch.

#### The comparison is confounded by run length

Every RHT arm is still descending monotonically at step 900, while nearest and
stochastic plateau by step 300-400 and then climb:

    7B RHT:      3.687 -> 3.109 -> 2.750 -> 2.531 -> ... -> 2.109 -> 2.094
    7B nearest:  3.187 -> 1.625 -> 1.234 -> 1.133 -> ... -> 1.102 -> 1.117

At step 1000 this compares a converged run against an unconverged one, which
measures the step budget as much as the mode. The size dependence is consistent
with that reading: larger models need more steps, so a fixed 1000 leaves the
slower arm further from its floor. At H=512 with 1500 steps the RHT penalty is
only 1.14x, against 1.9x at 7B.

#### Answered: RHT converges to a floor 2x worse, and does not cross

7B, 4000 steps, nearest against RHT+SR:

| step | nearest | RHT+SR |
|---|---|---|
| 1000 | 1.109 | 2.094 |
| 2100 | 1.039 | 2.016 |
| 3900 | **1.016** | **2.031** |

RHT is fully converged by step 2100 and flat thereafter, so the run-length
confound is resolved: its floor is genuinely about 2x worse, not merely reached
more slowly. That 2x is consistent with the per-tensor measurements rather than
mysterious — a 1.2-1.8 dB SQNR penalty is 1.3-1.5x in noise power, compounding
across two quantized layers.

Two corrections fall out of the same run. **nearest does not regress at 7B**:
over 4000 steps it goes 1.109 -> 1.016, wobbling in a 1.02-1.16 band rather than
climbing. The "plateaus and then regresses" claim in that baseline was read off a 1000-step
window; the clear rise is visible at 30B but not at 7B, so it is size-dependent
and not the universal behaviour it was written up as.

#### RESOLVED: RHT is not buggy — it is being applied to a uniform weight

Two earlier revisions of this section claimed the fused RHT had a bug. **They
were wrong**, and the evidence that retracts them is worth keeping.

Matched against a from-scratch PyTorch reference at identical shapes
(K=1024, 32 blocks, heavy activation, Gaussian weight):

| | no-RHT | RHT | delta |
|---|---|---|---|
| reference | 13.66 dB | 15.98 dB | **+2.33 dB** |
| fused kernel | 9.33 dB | 10.34 dB | **+1.01 dB** |

The fused kernel *gains* from RHT, in the same direction as the reference. The
rotation also demonstrably flattens blocks — mean E8M0 exponent drops 0.387 on
heavy data and 0.002 on Gaussian — and the FWHT is correct on inspection.

What made `accuracy_report.py` show RHT losing is the **weight distribution**:

| tensor | absmax/std per 32-block |
|---|---|
| `MXFP4Linear` weight (`kaiming_uniform_`) | **1.70** |
| uniform reference | 1.69 |
| Gaussian reference | 2.37 |

RHT drives blocks *toward* Gaussian. A kaiming-uniform weight sits at 1.70 —
already flatter than Gaussian, and close to the best case for MXFP4 block
scaling. Rotating it moves it the wrong way and costs real precision. Since the
rotation has to be applied to both operands or it stops cancelling, RHT cannot
be applied to the heavy activation without also being applied to the flat
weight, and on these layers the weight loses more than the activation gains.

That is the whole explanation for the convergence results:

- Gaussian activations (2.37) — no gain available — plus uniform weights (1.70)
  — a real loss — gives a pure loss, which is the 2.00x seen at 7B.
- Heavy activations (3.11) buy some gain back, but the weight loss is unchanged,
  which is the 1.91x. The near-invariance across distributions that looked so
  damning is explained by the weight term dominating and being identical in both.

**This is a property, not a defect**, and it points at something real: per-block
32-point RHT is a much weaker transform than the full-hidden-dim Hadamard that
QuaRot and SpinQuant use. A 32-point rotation only mixes within a block and
Gaussianizes it; a full-dimension rotation spreads an outlier across thousands
of elements. The paper's reference implementation takes `HBS` (Hadamard block size, default
64) as a parameter, so the block size is a knob that has never been swept here.

Before any further RHT work: sweep the block size, and measure against a weight
distribution that reflects trained weights rather than kaiming-uniform init.

#### Why this harness cannot show RHT in a good light

The teacher task draws inputs from `torch.randn`. A Gaussian has absmax/std
~2.37 per 32-element block, which is already what RHT drives blocks *toward* —
so on this data the rotation has nothing to flatten and can only contribute its
own quantization error. That is not a defect in RHT; it is the harness asking a
question RHT is not the answer to.

Real transformer activations are not Gaussian. They carry a small set of feature
channels that are consistently orders of magnitude larger than the rest, and
that is the regime RHT — and QuaRot, and SpinQuant — exists to fix.
`MXFP4_TRAIN_HEAVY=1` gives the harness that shape: per-channel outliers, fixed
across steps rather than sampled iid, because the real phenomenon is that the
*same* dimensions are large in every token. Measured, it moves blocks from
absmax/std 2.37 to 3.11.

    MXFP4_TRAIN_HEAVY=1 MXFP4_TRAIN_SIZES=7B MXFP4_TRAIN_STEPS=4000 \
    MXFP4_TRAIN_MODES=blackwell_nearest,blackwell_rht_stochastic \
    python scripts/train_comparison.py

If RHT wins there and loses on Gaussian, the mode is correct and the default
should be data-dependent. If it loses in both, the implementation is suspect in
a way the per-tensor SQNR numbers have not caught.

Either way, **this synthetic harness cannot settle whether RHT belongs on for
real training.** The paper's claim is about LM pretraining, which the
training project measures (10k steps of C4), and a fixed-FFN teacher fit is
not a substitute for it.

## Part 4: The first round (March to August 2026)

The state of the engine before the work in Parts 1 to 3: why the first
end-to-end numbers were 1.35-1.50x, the roadmap that followed, and what each
step returned.

An earlier revision also compared these numbers with FP8 training in
TransformerEngine. That table is removed: its FP8 column was an estimate, and
FP8 was never measured in this project.

### Why the speedup was 1.35-1.50x in May 2026

*Status: all three causes below were removed later. The weight gradient runs
as an FP4 GEMM at every size (P0; the size floor went on 2026-08-06), the
quantizers were rewritten twice (the vectorized dual-output kernel, then v4),
and `sync_weights()` became one dual-output pass, which took the optimizer
from 0.57x to 0.89x of BF16's.*

At that point the forward pass achieved 2.0–2.3x on single-layer microbenchmarks but end-to-end training was 1.32–1.50x. Three reasons:

#### 1. Backward grad_weight uses BF16

`grad_weight = grad_output.T @ input` must be a full BF16×BF16 GEMM.

The original code tried to use FP4 here via:
```python
matmul_native(grad_output_2d.t().contiguous(), input_2d, round_mode=bwd_mode)
```
This was **slower** than BF16 because:
- `.t().contiguous()` copies a ~4GB tensor to get the right memory layout
- Two quantize passes on top of that copy
- FP4 GEMM savings (~13ms at 70B) couldn't overcome the ~4ms copy + ~4ms quantize overhead

**Fix applied**: Switched to `torch.mm(grad_output_2d.t(), input_2d)` — cuBLAS handles the
non-contiguous transpose natively, no copy needed. This brought backward from being *slower*
than BF16 at 7B to ~25% *faster* than BF16 across all sizes.

**Remaining gap**: grad_weight GEMM is still BF16. At 70B the BF16 GEMM itself takes ~21ms
(same cost as BF16 training forward). FP4 would cut this to ~8ms.

#### 2. Quantization kernels at 15-16% of B200 HBM peak

B200 has 8 TB/s HBM. Kernels achieve ~1.28 TB/s. Even accounting for achievable peak (~6 TB/s),
that's only ~21%. Each thread handles one 32-element block, so per-warp throughput is limited by
the warpReduceMax reduction chain before any output can be written. At small model sizes (7B), the
quantization overhead is 49% of total FP4 time.

#### 3. Optimizer step is 69% slower than BF16

AdamW operates on BF16 master weights + dual FP4 caches (weight.fwd + weight.bwd), adding
memory pressure vs BF16. At 70B: 0.22s vs 0.13s BF16.

### The first-round roadmap, with outcomes

P0 to P3 as they were written, each with what it returned. The labels are
referred to from `BENCHMARKS.md` and from comments in the source.

#### P0 — FP4 grad_weight for Large Layers (IMPLEMENTED; size floor removed 2026-08-06)

**Status**: Shipped, and since 2026-08-06 on at every layer size: once the
dual-output quantizer was vectorized, every size measured on B200 (45M
parameters and up) won with the floor at 0. `MXFP4_GRADW_MIN_PARAMS` sets a
floor if a smaller layer needs one. What follows is the original record,
from when the path applied at `out_features * in_features >= 100M` and
`torch.mm` (BF16 cuBLAS) ran below it.

**Why the threshold?** The grad_weight GEMM has shape [out, batch] @ [batch, in] with
M=out_features, K=batch, N=in_features. Output tile count = (out/128) × (in/128):
- 7B  (11008×4096):  86×32 = 2,752 tiles → poor SM utilization → quantize overhead wins
- 13B (13824×5120): 108×40 = 4,320 tiles → at parity
- 30B (17920×6656): 140×52 = 7,280 tiles → FP4 wins by ~20% in backward
- 70B (28672×8192): 224×64 = 14,336 tiles → FP4 wins by ~21% in backward

**Measured on B200 (2026-04-30, hazy-leaf-glows-fin-03)**:

| Model | BF16 bwd | FP4-nat bwd | Speedup | Total speedup |
|-------|----------|-------------|---------|---------------|
| 7B    | 0.28s    | 0.36s ← no threshold  | 0.78x ❌ | 1.00x (regression) |
| 30B   | 0.78s    | 0.65s       | 1.20x ✅ | 1.41x |
| 70B   | 1.44s    | 1.14s       | 1.26x ✅ | 1.46x |

After threshold fix (7B/13B fall back to torch.mm):
- 7B/13B backward recovers to ~22% faster than BF16 (same as before FP4 grad_weight)
- 30B/70B keep FP4 gains

**Re-measured on B200 (2026-05-03, fair-wind-runs-fin-03, with dual-output kernel)**:

| Model | BF16 total | FP4-nat total | Total speedup |
|-------|------------|---------------|---------------|
| 7B    | 0.51s      | 0.38s         | 1.32x |
| 13B   | 0.83s      | 0.57s         | 1.45x |
| 30B   | 1.32s      | 0.95s         | 1.39x |
| 70B   | 2.59s      | 1.73s         | **1.50x** |

#### P0b — Dual-Output Quantize Kernel (IMPLEMENTED)

**Status**: Shipped. `csrc/cuda/blackwell/quantize_dual_output.cu`. The kernel
described here is the original scalar one. It was vectorized on 2026-08-06
(v2, v3), which took 70B from 1.48x to 1.77x on B200, and superseded as the
default by `quantize_dual_output_v4.cu` on 2026-09-24. The B200 figures in
this subsection are estimates scaled from the RTX 5090.

**Problem**: In the backward pass with FP4 grad_weight, `grad_output` is quantized **twice**:
1. Row-major (for `grad_input = grad_output @ weight.T`, scale_cols = out//32)
2. Col-major after `.t().contiguous()` copy (for `grad_weight = grad_output.T @ input`, scale_cols = batch//32)

At 70B on B200: copy ~0.47ms + stoch-quantize #1 ~3.51ms + stoch-quantize #2 ~3.51ms = **~7.5ms per large layer**.

**Solution**: `quantize_dual_output_fp4` — reads `grad_output[M, N]` BF16 once from HBM and
writes two FP4 outputs simultaneously: row-major (output_A) and col-major (output_B), each
with TMEM-swizzled scales ready for CUTLASS.

Thread layout: 1024 threads (32 warps × 32 lanes) per 32×32 tile.
- Phase A: warp w quantizes row w → one MXFP4 block in output_A
- Phase B: warp w quantizes column w (from shared memory, zero bank conflicts) → one block in output_B

**Measured speedup for grad_output quantization step (local RTX 5090)**:

| grad_output shape | Old (copy + 2× quant) | New (dual-output) | Speedup |
|---|---|---|---|
| [8192, 4096]   (small) | 0.74ms | 0.79ms | 0.94x (no benefit, too small) |
| [16384, 8192]          | 3.92ms | 2.54ms | 1.54x |
| [32768, 8192]          | 7.89ms | 4.94ms | 1.60x |
| [65536, 8192]  (13B)   | 16.4ms | 10.2ms | 1.61x |
| [65536, 28672] (70B)   | 58.4ms | 37.9ms | 1.54x |

**Estimated B200 impact at 70B** (scaling by ~7.8× from local):
- Per large linear layer: 7.5ms → 4.9ms = **~2.6ms savings**
- FFN has 2 large proj (gate/up) + 1 smaller (down): ~6ms total per backward step
- Backward: 1.14s → ~1.13s; end-to-end: **+0.02–0.04x**

The dual-output kernel handles the dominant overhead. The remaining input_T quantize (nearest,
~0.46ms at 70B) is kept separate since it's already cheap.

**Remaining opportunity**: Cache `input` in transposed FP4 layout during forward pass.
Extra forward cost: ~0.33ms nearest quantize (tiny). Saves the input_T quantize + copy entirely
in backward. Estimated: another ~0.46ms per large layer.

#### P0c — Cache Transposed Input FP4 (IMPLEMENTED, then replaced 2026-08-06)

**Status**: Implemented in `python/mxfp4_llm/nn/linear.py`,
`MXFP4LinearCachedFunction.forward`, and replaced on 2026-08-06: the forward
now takes the col-major copy of the input from `quantize_dual_output`, so the
`.t().contiguous()` described below is gone (1.26-1.65x on the input-quantize
step). It was never benchmarked on B200 in the form described here.

In `MXFP4LinearCachedFunction.forward`, when `out_features * in_features >= 100_000_000`,
a second `quantize` call runs `input_2d.t().contiguous()` with `round_mode="nearest"` and
stores the result in `ctx.packed_input_T` / `ctx.scales_input_T`. In backward, those cached
tensors are used directly for the `fp4_gemm` grad_weight call, skipping the on-the-fly copy
and nearest quantize.

Forward cost: ~0.33ms nearest quantize at 70B (amortized across training steps).
Backward saves: 0.13ms copy + 0.33ms quantize = **~0.46ms per large layer**.

Net: ~0.13ms per large linear layer per step. FFN has 2 large projections (gate/up) at 30B+,
so ~0.26ms per FFN backward step. Estimated **+0.01–0.02x** end-to-end at 30B+.


#### P1 — 8-bit Optimizer (IMPLEMENTED, MEASURED, DO NOT USE ON B200)

**Status**: Shipped and now benchmarked. `bitsandbytes.optim.AdamW8bit` wired into
`profile_full_training_step.py` and `train_comparison.py`. **It is a regression on B200.**

The original estimate — that quantizing the first/second moment tensors to int8 would cut
optimizer step time roughly in half — was never measured. `bitsandbytes` was simply absent
from the environment, and both scripts drop their 8-bit mode silently when the import fails,
so the row never appeared in any results table. After adding it to `environment.yml` and
re-running on B200:

| Model | AdamW | AdamW8bit | | end-to-end |
|-------|-------|-----------|---|-----------|
| 7B    | 0.03s | 0.06s | 2.0x slower  | 1.34x → 1.27x |
| 13B   | 0.04s | 0.10s | 2.5x slower  | 1.38x → 1.29x |
| 30B   | 0.08s | 0.18s | 2.3x slower  | 1.42x → 1.29x |
| 70B   | 0.13s | 0.30s | 2.3x slower  | 1.48x → 1.34x |

Consistently ~2.3x *slower*, costing 5–13% of end-to-end at every scale. The blockwise
quantize/dequantize per step does not pay off for a handful of large weight tensors, and
bitsandbytes has no Blackwell-tuned path. Keep `torch.optim.AdamW`.

The separate observation that FP4-native's optimizer step is slower than BF16's (0.13s vs
0.08s at 70B) is a different problem — the dual FP4 weight cache. Routing `sync_weights()`
through one dual-output pass later took it from 0.57x to 0.89x of BF16's.

#### P2 — Higher Quantize Kernel Utilization (IMPLEMENTED IN STAGES)

**Status**: the software kernels got 64-bit loads (P2a, below) and the native
single-output kernel 128-bit loads (v6 / v7, 2026-08-06). Training-path
quantization moved to the dual-output kernel, whose current version is v4
(Part 1).

##### P2a — 64-bit Vectorized Loads (IMPLEMENTED)

**Status**: Shipped. `quantize_optimized.cu` v4, `quantize_stochastic_optimized.cu` v4.

Rewrote both kernels from "32 lanes per MXFP4 block, 1 element/lane, scalar uint16 load"
to "8 lanes per block, 4 elements/lane, uint2 (64-bit) load":
- Load instructions per MXFP4 block: 32 → 8 (4× reduction)
- Grid: 32 blocks/CTA (vs 8 in v3), reducing kernel launch overhead by 4×
- Scale write: 32 × uint8 → 8 × uint32_t (same packed store strategy, 4× more per kernel)

**Measured on local RTX 5090** (v3 → v4):

| Tensor | v4 nearest | v4 stochastic | Local BW |
|---|---|---|---|
| weight [28672, 8192] 235M | 0.86ms | 0.93ms | 543 GB/s |
| act    [65536, 8192] 537M | 1.98ms | 2.65ms | 543 GB/s |
| grad   [65536,28672] 1879M | 7.97ms | 9.16ms | 472 GB/s |

RTX 5090 local: ~30% of 1.79 TB/s peak (vs ~16-20% previously measured with v3).
No B200 measurement of this change was recorded.

##### Ideas listed after P2a, not pursued in this form
Path to further improvement beyond these kernels' v4 (not the dual-output v4
of Part 1):
- **Persistent kernel** — keep warps alive across blocks to avoid launch overhead
  (dominates at small tensor sizes, e.g., weight at 7B = 235M elements)
- **TMA async loads** — overlap HBM→SMEM with compute on B200

#### P2b — Row-major B for grad_weight (NOT FEASIBLE)

Idea was: `grad_weight = grad_output.T @ input` passes B as `input.T`, and B is declared
`cutlass::layout::ColumnMajor`. If B could be `RowMajor`, grad_weight could consume the
forward's existing row-major `input` and forward could drop from dual-output back to a
single-output quantize.

Switching `LayoutBTag` to `RowMajor` does compile past the block-scaled `CollectiveBuilder`
(only host-side stride construction fails), which briefly looked like a green light. It is
not. **The blocker is MX block semantics, not layout.**

An MX scale block is 32 consecutive elements along the GEMM's reduction dimension K:
  - forward GEMM:      K = in_features -> input's blocks span `in`
  - grad_weight GEMM:  K = batch       -> input's blocks must span `batch`

The same element therefore belongs to a different 32-element group in each, gets a different
E8M0 scale, and dequantizes to a different value. Measured on a [128, 64] input, element
(40,10) has absmax 2.7031 over its forward block and 2.4531 over its grad_weight block.

`LayoutBTag` controls how CUTLASS *reads* B; it cannot change which elements share a scale.
So the col-major input is not a layout artifact that better plumbing removes — it is a real
requantization along a different axis, and `quantize_dual_output` is the cheapest way to get
it. This is the same reason `MXFP4Linear` must cache the weight in both orientations.

Do not retry this without first checking the scale-block axis; a compile check alone is not
evidence, and a wrong layout here produces silently incorrect gradients rather than an error.

#### P2c — Dual-output tile size is arch-dependent (CLOSED BY LATER WORK)

**Status**: the v3 kernel's tile is dispatched per architecture, as proposed
below: 64x128 on data-center Blackwell (since 2026-08-18) and 64x64 on
consumer Blackwell. An opt-in policy picks 64x64 for the shapes B200 counters
favoured (`MXFP4_DUAL_TILE_POLICY=profiled`), and v4, the default since
2026-09-24, has its own tiles. The record below is from 2026-08-06.

Squaring the dual-output tile from 32x32 to 64x64 to lengthen store runs from 16 to 32
bytes gave 2.26x on an RTX 5090 laptop and **nothing on B200** (30B 0.66 -> 0.69s, 70B
1.27 -> 1.29s: neutral to −2%, inside the +/-0.04x noise band).

The likely reason is that B200's far larger L2 and its write-combining absorb the
half-sector writes that stall consumer Blackwell, so store-run length was never the binding
constraint there. The 64x64 tile is kept because it is bit-identical, a large win on sm_120,
and no worse on sm_100 — but if the dual-output kernel ever shows up hot on B200 again, the
tile shape should be dispatched per architecture the way v6/v7 are in
`quantize_native_fp4.cu`, rather than assumed to transfer.

General lesson, now seen twice: a store/load-pattern fix measured on consumer Blackwell does
not necessarily transfer to B200, and vice versa. Use `scripts/bench_quantize_mlp.cu` or a
same-box before/after on the target part.

#### P3 — Batch Size Scaling (MEASURED — plateaus at 65536 tokens)

`MXFP4_PROFILE_TOKENS` sweeps tokens per step. FP4 gains with M because the grad_weight GEMM
([out, batch] @ [batch, in]) gets more output tiles to fill the GPU — but the curve flattens:

| tokens  | 7B    | 13B   | 30B   | 70B   |
|---------|-------|-------|-------|-------|
| 16384   | —     | 1.52x | 1.65x | 1.66x |
| 32768   | —     | 1.62x | 1.77x | 1.72x |
| 65536   | 1.51x | 1.71x | 1.84x | 1.87x |
| 131072  | 1.53x | 1.73x | 1.87x | 1.88x |

Doubling from 65536 to 131072 buys ~0.01–0.03x, inside the ±0.04x noise band, for 2x the
activation memory. **65536 tokens is already the plateau**, so the default config is the right
operating point and there is no batch-size headroom left to exploit. The gains *below* 65536
are real, so small-batch regimes should expect meaningfully less than the headline numbers.

Reaching this measurement required fixing three int32 overflows. The practical payoff is
therefore not speed — it is that training at larger global batch no longer crashes.

**Three int32 overflow sites (ALL FIXED).** Each was an `int` that is fine as a dimension but
overflows once multiplied by another dimension. The failure modes are worth listing because
none of them points at the actual bug:

1. `fp4_gemm*` batch strides, `int64_t(M * N)` — wraps negative, reads as a huge `uint64`
   inside CUTLASS, trips `gmem_prob_stride[2] < (1 << 40)` in the TMA descriptor.
2. `py_quantize_mxfp4_optimized`, `int num_elements = input.numel()` — negative size out of
   `torch::zeros`. Fixing the type is not enough: every `block_idx * 32` / `block_idx * 16`
   offset needs widening too, and a site missed inside `quantize_group_v6` gave an **illegal
   memory access**, which corrupts the CUDA context and makes every later shape in the same
   process look broken.
3. `py_quantize_dual_output_fp4`, `M * N` for the numel check and output sizes — the site the
   profile reaches first, since the grad_weight gate routes all quantization through it.

Stochastic RNG indices are 64-bit now with the high word XOR'd in, so indices past 2^32 do not
alias onto the same stream. Below 2^32 the high word is zero and the low 32 bits of
`index * GOLDEN` match 32-bit arithmetic, so the existing stream is preserved.

Not audited: `fp4_matmul.cu`, `to_blocked.cu`, `fwht.cu`, and the legacy binding wrappers
(`compute_e8m0_scales`, the two-step stochastic path, dither_scale) still carry `int` element
counts. Off the hot path and never hit, but the same bug waiting.

### What's been implemented

| Date       | Change | Impact |
|------------|--------|--------|
| 2026-03-12 | Native quantize kernel v3 (BLOCKS_PER_WARP=4) | 1.68x faster quantize |
| 2026-03-12 | Fused LayerNorm + quantize kernel | 2.4x faster LN path on B200 |
| 2026-03-12 | Fused TMEM swizzle in quantize (`scale_cols=`) | Eliminates separate to_blocked() call |
| 2026-04-30 | C.6: fp4_gemm_fp4_out (fused GEMM + FP4 quant output) | Eliminates BF16 HBM at layer boundaries |
| 2026-04-30 | Backward grad_weight: matmul_native → torch.mm | Backward: 0.99x → 1.33x vs BF16 at 7B |
| 2026-04-30 | Fused swizzle in forward + backward (scale_cols=) | Removes 2 separate to_blocked() kernel launches |
| 2026-04-30 | FP4 grad_weight for 30B+ (out×in ≥ 100M) | Backward 20-21% faster at 30B/70B; torch.mm fallback for smaller layers |
| 2026-05-03 | Dual-output quantize (`quantize_dual_output.cu`) | Reads grad_output once → row-major + col-major FP4; 35-40% faster grad_output quant step at 30B+ |
| 2026-05-03 | Cache transposed input FP4 in forward (P0c) | Skips input .t().contiguous() + nearest quantize in backward; saves ~0.46ms/layer at 70B |
| 2026-05-04 | 8-bit AdamW optimizer (P1, bitsandbytes) | bnb.optim.AdamW8bit in profile/train scripts; estimated to halve the optimizer step, measured later as a regression (2026-08-06) |
| 2026-05-04 | 64-bit vectorized loads in quantize kernels (P2a v4) | 32→8 loads/block, 30% of RTX 5090 peak (vs ~16% with v3); no B200 measurement recorded |
| 2026-08-06 | 128-bit loads in native quantize (v6/v7, per-arch dispatch) | B200 nearest 1643→2426 GB/s (1.48x), stoch 1296→1674 (1.29x); only reaches layers below the grad_weight gate |
| 2026-08-06 | Dual-output quantize vectorized (128 thr/tile, uint4) | RTX 5090 grad tensor stoch 108→306 GB/s (2.82x); this is the kernel all quantization uses once the gate is on |
| 2026-08-06 | P0c forward transpose removed (quantize_dual_output) | Drops the BF16 .t().contiguous(); 1.26–1.65x on the input-quantize step |
| 2026-08-06 | FP4 grad_weight gate raised 100M→200M | 30B 1.31x→1.42x (path was net-zero at 119M params); 70B unchanged |
| 2026-08-06 | 8-bit AdamW measured on B200 | **Regression**, ~2.3x slower than torch AdamW at every scale — see P1 |
| 2026-08-06 | Dual-output rewrite measured on B200 | 70B 1.48x→**1.77x** (fwd 0.66→0.40s); 7B/13B/30B unchanged, as they sit below the gate |
| 2026-08-06 | Gate returned to 100M after the kernel got faster | 30B 1.42x→**1.82x** (bwd 0.56→0.41s, fwd flat); floor now set by GEMM tile count, not quantize cost |
| 2026-08-06 | sync_weights via dual-output | 3.7-5.1x per layer; 70B optimizer 0.14→0.09s, 0.57x→**0.89x** vs BF16 |
| 2026-08-06 | Dual-output tile squared to 64x64 | RTX 5090 nearest 330→746 GB/s (2.26x), stoch 306→564 (1.84x), ~97% of copy ceiling. **No B200 gain** — neutral to −2%, within noise |
| 2026-08-06 | grad_weight gate removed (floor 0) | 13B 1.40x→**1.66x** (bwd 0.35→0.28s), 7B 1.41x→1.47x; 30B/70B unchanged as controls |
| 2026-08-06 | Batched stochastic RNG (2 hashes / 8 elements) | RTX 5090 stoch 580→744 GB/s, at parity with nearest. B200 70B 1.78x→**1.87x**, 13B 1.66→1.71x; backward-only, forward flat |
| 2026-08-06 | int32 overflow in fp4_gemm batch strides | Unblocks >2.1e9-element GEMMs; 70B hit it at 131072 tokens |
| 2026-08-06 | int32 ceiling in quantize kernels + bindings | Unblocks >2.1e9-element tensors; 30B hit it at 131072 tokens. Existing RNG stream preserved below 2^32 |
| 2026-08-06 | Batch sweep completed to 131072 tokens | **Plateaus at 65536** — doubling buys ~0.02x for 2x activation memory. Default config is the right operating point |
| 2026-08-13 | FP4:BF16 peak-rate ratio corrected from 2x to 4x; GEMM config sweep (`scripts/bench_fp4_gemm_configs.cu`) | The FP4 GEMM was at ~42% of its peak where cuBLAS BF16 was at ~60% of its own |
| 2026-08-17 | GEMM benchmark moved to random operands; one tile `<256,256,128>` replaces the K-dispatch | 8.4-11.4% per GEMM against `<256,256,256>`; 0.7% of a 70B step against the K-dispatch |
| 2026-08-18 | Dual-output tile widened to 64x128 | 5% less dual-output quantize time on B200 |
| 2026-08-19 | Block scale corrected (`E2M1_EMAX`, `FP4_MAX_NORMAL`) | Gaussian SQNR 11.59 → 18.75 dB; teacher-fit FP4/BF16 final loss 1.59-1.90x → 1.03-1.07x |
| 2026-08-19 | GELU fused into the quantizers in both directions (`mxfp4_gelu_mlp()`) | 70B block 2.42x → 2.48x with an input that carries a gradient |
| 2026-09-06 | Scale buffers zeroed only when padding exists | ~0.7% of a 114M step (RTX 5090 Laptop) |
| 2026-09-09 | Shared input quantization for parallel projections (`mxfp4_parallel_linears`) | ~1% of an 808M step and 0.30 GB less peak memory (RTX 5090 Laptop) |
| 2026-09-21 | Opt-in opaque compile boundary and reusable weight caches | B200 808M step 43.61 ms, against 56.24 ms traced |
| 2026-09-23 | Opt-in profiled tile policy for the v3 quantizer | 1.56% of the 808M FP4 step on B200 |
| 2026-09-24 | Dual-output quantizer v4 with corrected stochastic rounding; default | 808M FP4 step 41.22 → 36.21 ms on B200 |
| 2026-12-01 | GEMM tile order at run time (`fp4_gemm_set_schedule`) | 2.1-10.7% less MXFP4 step time on B200, bit-identical |
| 2026-12-02 | `sm_103a` build and the `ultra` GEMM variant | B300: each GEMM 15-21% faster, MXFP4 steps 6-9% shorter |

## Invariants

[`CLAUDE.md`](../CLAUDE.md), "Correctness invariants", is the maintained list.
The ones this document's history turns on:

- **`nearest` mode for forward pass** (activations and cached weights): Stochastic rounding on
  activations adds noise without the unbiasedness benefit. Only gradients benefit from stochastic.
- **`stochastic` mode for backward grad_input**: Quantizing grad_output with stochastic rounding
  gives unbiased gradient estimates per the paper. This is the correctness-critical path.
- **grad_weight from the dual-output quantizer**: the weight gradient is an FP4 GEMM whose
  operands are the col-major outputs of `quantize_dual_output`. Its BF16 fallback is
  `torch.mm(grad_output.t(), input)`. Do not re-introduce a `.t().contiguous()` FP4 path: it
  is slower than the BF16 fallback.
- **Dual weight cache**: `sync_weights()` must cache weight in both [out, in] and [in, out]
  orientations. Removing the backward cache would require re-quantizing weight every step.
