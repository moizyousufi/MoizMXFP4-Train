# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

MoizMXFP4-Train (Moiz Yousufi): an MXFP4 training engine for NVIDIA Blackwell. The forward, grad-input and grad-weight GEMMs run on native FP4 tensor cores, with unbiased gradient estimates via stochastic rounding, following the recipe of [Training LLMs with MXFP4](https://arxiv.org/abs/2502.20586) (Tseng, Yu & Park, AISTATS 2025). The repo began as a fork of that paper's reference implementation, which emulated the FP4 math; the Blackwell engine is new code (see `NOTICE`).

Hardware targets:
- **Primary**: NVIDIA Blackwell — data-center `sm_100a` (B200), Blackwell Ultra `sm_103a` (B300) and consumer `sm_120a` (RTX 5090), native FP4 tensor cores via CUTLASS 4.x
- **Emulation**: Any GPU via `microsoft/microxcaling` (software MXFP4; optional, installed separately)

Formats: the engine implements the OCP MX formats (MXFP4, with MXFP8 from torchao for the layers FP4 hurts most in the recommended mixed recipe). NVIDIA's NVFP4 is out of scope; do not propose it.

## Environment

The conda env is `moiz-mxfp4-train` (see `environment.yml`). Prefix Python/pip commands with `conda run -n moiz-mxfp4-train`:

```bash
conda run -n moiz-mxfp4-train python -c "import mxfp4_llm; print(mxfp4_llm.get_active_backend())"
conda run -n moiz-mxfp4-train pytest tests/test_fp4_gemm.py -v
```

## Installation & Build

**Host bindings require C++20 with the current PyTorch headers.** `setup.py`
uses `-std=c++20` for its C++ binding and retains C++17 for the CUDA-only files.
Forcing the binding to C++17 fails with `C++20 or later compatible compiler is
required`, including on the validated torch 2.13 baseline. This is distinct
from the harmless CUDA 13.1-toolkit / 13.0-wheel minor-version warning.
`environment.yml` pins the validated baseline (Python 3.11, torch 2.13.0 cu130,
triton 3.7.1, nvcc 13.1); an unbounded torch upgrade is not a reproducible
installation recipe.

```bash
git submodule update --init --recursive          # CUTLASS
pip install -e . --no-build-isolation

# optional software-emulation backend; it pins an old torch, so --no-deps
pip install --no-deps git+https://github.com/microsoft/microxcaling.git
```

CUDA kernels compile via **two independent paths** — both must be kept working:

1. **Pre-built `.so`** (`setup.py` → `mxfp4_llm.backends.blackwell_native`): builds only `quantize_native_fp4.cu`, `layernorm_quantize_fused.cu`, `quantize_native_bindings.cpp`. Fat-binary for `sm_100a`, `sm_103a` and `sm_120a`. Provides `quantize_native()` and `layernorm_quantize()`, which convert with the hardware `cvt` instruction (1.5-1.8x faster than the software quantize kernels when the two were compared: `docs/BENCHMARKS.md`, 2026-03-12). If missing, `blackwell.py` warns and falls back to software quantization.
2. **JIT** (`_load_cuda_kernels()` in `blackwell.py`): compiles everything else (GEMMs, FWHT, dual-output quantize, `to_blocked`, dequantize) on first use, ~1 min. Selects `sm_120a` when `compute_capability.major >= 12`, `sm_100a` + `CUTE_ARCH_TCGEN05_TMEM_ENABLED=1` on 10.0 (B200), `sm_103a` on 10.3 (B300, built release-mode with `NDEBUG` under its own name, `mxfp4_blackwell_sm103a`), and refuses any other 10.x. An `a` target runs only on its exact compute capability: the B200 build does not load on a B300.

Adding a new `.cu` file for a JIT kernel means adding it to the `cuda_sources` list in `blackwell.py` *and* a binding in `csrc/cuda/blackwell/bindings.cpp`. Adding one to the pre-built extension means editing `setup.py` + `quantize_native_bindings.cpp`.

Force recompilation: `rm -rf build/` plus the JIT cache (`$TORCH_EXTENSIONS_DIR`, default `~/.cache/torch_extensions/`). Requires **CUDA 13.x**, C++17, CUTLASS 4.x headers at `external/cutlass/include/`. `environment.yml` installs `cuda-nvcc=13.1.*` into the env, so `CUDA_HOME` should be `$CONDA_PREFIX` rather than a `/usr/local/cuda-*`. torch's extension builder only requires nvcc's **major** version to match torch's — a minor difference is a warning — so any 13.x nvcc works against a cu13 torch. Getting this wrong fails at build time with a message naming three CUDA versions and none of the reasons; the usual cause is another conda env being earlier on `PATH`.

**The built `.so` is arch-specific to how it was built** — a `blackwell_native.so` compiled on the consumer-Blackwell machine is not valid on B200 and vice versa; rebuild per machine. One built from the current `setup.py` carries all three targets.

**B300 (2026-12-02):** the `sm_100` GEMMs and quantizers run on B300 as they are (the suite passes there: 326 tests). GEMM variants `ultra` and `ultratma` are B300's own FP4 main loop (CUTLASS's `Sm103` block-scaled kernel, MXFP4 form). `ultra` is 1.15-1.18x the `nosrc` kernel per layer of GEMMs on B300, with outputs equal to it bit for bit at every shape tested (`tests/test_fp4_gemm_ultra.py` requires that), and LLM_Project's `pretrain.py` selects it on B300; `ultratma` is no faster than `nosrc`. Without `NDEBUG` the `Sm103` kernel trips a CUTLASS debug assertion at launch (zero producers in an epilogue pipeline it never uses), which is why `sm_103a` builds define it (LLM_Project `benchmarks/20261202_b300_port.md`).

**conda's CUDA puts headers in `$PREFIX/targets/<arch>/include`**, not `include/`, and torch's extension builder only adds the latter. `setup.py`'s `cuda_include_dirs()` covers both layouts; the symptom without it is `cuda_runtime.h: No such file or directory` on `quantize_native_bindings.cpp` *only* — nvcc finds its own headers implicitly, the host compiler does not, so the three `.cu` files build and the one `.cpp` is where it stops. `pip install -e . --no-build-isolation` is required either way: `setup.py` imports `torch.utils.cpp_extension` at module scope.

## Running Tests

```bash
pytest tests/ -q                                  # the whole suite

pytest tests/test_blackwell_quantization.py -v
pytest tests/test_fp4_gemm.py -v
pytest tests/test_hadamard.py -v
pytest tests/test_blackwell_autograd.py -v
pytest tests/test_stochastic_unbiased.py -v
pytest tests/test_e2m1_codec.py -v               # software codec against the hardware

# Single class / keyword
pytest tests/test_hadamard.py::TestFWHTCorrectness -v
pytest tests/ -k "stochastic" -v
```

All tests require a Blackwell GPU; there is no CPU path for the native kernels.
Tests for another Blackwell part skip. On an RTX 5090 Laptop GPU the suite is
293 passed and 62 skipped (2026-12-03, with `tests/test_e2m1_codec.py`): 45 of
the skips need the GEMM variants of data-center Blackwell and 16 need a B300.
On a B300 it was 326 passed and 1 skipped (2026-12-02, before the codec tests).
`test_hadamard.py::TestFWHTPerformance` times the transform against a naive
one, and can fail while another job shares the GPU; run it alone.

## Profiling & Benchmarking

These scripts define their own model configs (7B/13B/30B/70B FFN shapes). Most take environment variables rather than flags; [`scripts/README.md`](scripts/README.md) lists every script with its switches:

```bash
python scripts/profile_full_training_step.py   # fwd+bwd+optimizer, BF16 vs FP4-sw vs FP4-native
python scripts/profile_quantization.py         # quantize kernel bandwidth vs HBM peak
python scripts/profile_kernel_breakdown.py     # per-kernel timings
python scripts/accuracy_report.py              # SQNR/rel-err/cosine vs fp32 + convergence probe (seconds)
python scripts/accuracy_report.py --quick      # accuracy table only
python scripts/train_comparison.py             # LLM-scale convergence + timing (writes phase4_llm_scale_results.json)
python scripts/train_llm_scale.py              # thin wrapper over train_comparison.main()
```

`scripts/accuracy_report.py` is the fast numerics check — run it after any change to a quantize kernel, rounding mode, or RHT. `tests/test_accuracy_regression.py` pins the same measurements as bounds, so a numerics regression fails the suite rather than being noticed later. Note SQNR is an MSE metric and therefore *penalizes* stochastic rounding, which trades variance for zero bias by design; unbiasedness is tested separately in `tests/test_fp4_gradw_path.py`.

`docs/BENCHMARKS.md` (measured numbers, newest first, and the kernel version history) and `docs/TRAINING_PERFORMANCE.md` (the analysis: a dated summary, then the records by part, the first-round roadmap P0–P3 and the changelog) are the live perf documents. When kernel performance changes, add a dated section at the top of the relevant part and update the summary and the changelog.

`scripts/bench_quantize_mlp.cu` is a standalone same-process A/B of the quantize kernel variants; it prints its own empirical copy ceiling, so it needs no per-GPU constants and is immune to cross-instance drift. Build it with the explicit `-gencode=arch=compute_100a,code=sm_100a` form — plain `-arch=sm_100a` silently drops the arch suffix on CUDA 13 and fails on the FP4 `cvt`.

**Measure on the part you care about.** A load- or store-pattern fix that helps one Blackwell part routinely does nothing on the other, in both directions: the 128-bit-load change was worth 1.48x on B200 and nothing on an RTX 5090 (already bandwidth-saturated), while the dual-output tile change was worth 2.26x on the RTX 5090 and nothing on B200. **Compare FP4 absolute step time, not the speedup ratio.** Two runs of an identical binary on one B200 moved the 70B BF16 baseline by 3.3% while FP4 moved <1%, swinging the headline ratio 1.97x → 2.05x on noise alone. The BF16 arm is the unstable one. Cross-instance is worse (~3.7% on both arms), so cross-instance before/after is not a valid measurement at all.

**Benchmark GEMMs on random operands, never constant ones.** `bench_fp4_gemm_configs.cu` used to memset A and B to `0x42` and every E8M0 scale to 127, so every FP4 multiply computed the same product on every cycle. Switching activity drives current and current drives the clock: on B200 the bench sampled **1965 MHz on every config** while the training path ran the *identical config and shape* at **1196-1452 MHz**. That is the entire 1.24x by which the two disagreed, and it is why the K-dispatched tiles measured 22-25% faster in isolation but 2-4% end-to-end. Both scripts sample SM clock during their timing loops (NVML — `ctypes` in Python, `dlopen` in the bench); if a GEMM benchmark and the training path disagree, compare clocks before looking for the difference in the code. With random operands the two now agree within 1.4%, and the tile ranking changed: `<256,256,128>` wins every training shape, so `fp4_gemm` uses one config and the K-dispatch is gone.

## Building a model on this package

The measured speedups need the MLP wired a particular way. Built the obvious way
instead, a 70B-shaped block runs at **2.02x**; wired as below it runs at **2.48x**,
and none of that difference is kernel quality. Numbers are 70B, 65536 tokens, B200,
2026-08-19; the block harness has not been re-run with the kernels since (the v4
quantizer, the GEMM variants and tile order), which the whole-model numbers include.

### Use `mxfp4_gelu_mlp()`, not two `MXFP4Linear`s around an `F.gelu`

```python
from mxfp4_llm.nn.linear import mxfp4_gelu_mlp

fc1, fc2 = mxfp4_gelu_mlp(hidden_size, ffn_size, bias=False,
                          round_mode="stochastic")

def forward(x):
    return fc2(fc1(x))          # no explicit GELU — fc2 applies it
```

GELU is folded into fc2's input quantize and its derivative into fc1's gradient
quantize. A separate `F.gelu` reads and writes the entire hidden tensor — 3.76 GB
at 70B — to apply one pointwise function that the quantize kernels are already
sitting on with the value in a register. Worth **2.07 ms forward** and ~1.2 ms
backward.

**Do not set `gelu_input` / `gelu_input_chain` / `grad_through_gelu` by hand.**
Exactly one layer of the pair must apply the activation's chain rule. Set both
and it is applied twice; set neither and it is dropped. **Neither raises** — the
model simply trains worse. `mxfp4_gelu_mlp()` wires them together, and
`tests/test_fused_gelu_input.py` builds both broken wirings deliberately to
confirm they diverge.

### The block's input must carry a gradient

Automatic inside a transformer, where attention and a LayerNorm sit upstream. It
is not automatic if you feed an MLP straight from data.

Without an input gradient, `fc1` skips `grad_input` and then materialises
`grad_output.t().contiguous()` — 3.76 GB at 70B — to get the col-major operand
`grad_weight` needs, instead of taking both orientations from the single
`quantize_dual_output` this library is built around. The GELU backward fusion
also cannot fire, and its fallback costs ~18%.

Measured at 70B: **2.42x with the input gradient, 2.02x without.** If you are
benchmarking a block in isolation, `requires_grad_(True)` on its input is the
representative configuration, not a thumb on the scale — see
`MXFP4_PROFILE_INPUT_GRAD` in `scripts/profile_full_training_step.py`.

### Optimizer

```python
opt = torch.optim.AdamW(params, lr=..., fused=True)
```

The `foreach` default launches several kernels and moves the optimizer states
through HBM more times. `fused=True` is 14% faster and matters more to FP4 than
to BF16, because the optimizer is 8% of an FP4 step at 70B against 3.5% of a BF16
one — so it moves the ratio, not just the wall clock.

Call `sync_weights()` on every `MXFP4Linear` after `optimizer.step()`, or
construct with `auto_sync=True`. The FP4 weight caches are stale until you do,
and nothing checks.

Under FSDP `FULL_SHARD` the weight is only whole inside a forward pass, and
`sync_weights()` on a shard **raises** with a message naming the fix (it used to
fail on `input must be 2D`; `tests/test_fsdp_sharded_weight.py` builds both
shard shapes). Gather first — `FSDP.summon_full_params(model, writeback=False)`
— and note that every rank then holds the full FP4 cache (~1 byte/param), which
`FULL_SHARD` does not shard.

Under FSDP2 (`fully_shard`) the weight outside a forward pass is a DTensor: it
reports the whole `[out, in]` shape but holds only this rank's rows, so it
passes the shape check. Before 2026-12-05 `sync_weights()` then handed it to
the native quantize, which read past the rows (an illegal memory access on two
ranks). It now raises, on the layer and on a fused group; unshard the FSDP
module that owns the layer first (`owner.unshard(); layer.sync_weights();
owner.reshard()`, on every rank in the same order).
`tests/test_fsdp_sharded_weight.py` builds the DTensor on a one-process group.

### What to expect

One FFN block, B200, 65536 tokens, 2026-08-19:

| model | BF16 | FP4-native | |
|---|---|---|---|
| 7B (H=4096, FFN=11008) | 28.56 ms | 13.14 ms | **2.17x** |
| 13B (H=5120, FFN=13824) | 43.74 ms | 18.60 ms | **2.35x** |
| 30B (H=6656, FFN=17920) | 72.36 ms | 29.54 ms | **2.45x** |
| 70B (H=8192, FFN=28672) | 140.64 ms | 56.80 ms | **2.48x** |

Smaller models gain less: the per-launch and quantize costs are a larger fraction
of a smaller step, while the GEMM share that is clock-limited does not shrink.

### What the block speedup becomes in a whole model

The table above is one FFN block. In a transformer the block is diluted by
attention, norms, the loss and the optimizer, none of which FP4 touches, and the
whole-model ratio is Amdahl on the GEMM share `g` of the BF16 step. With this
engine's ~2.5x on B200, **2x end-to-end needs `g ≥ 83%`**. Measured on the 5090
with LLM_Project's model, compiled, one shape per process:

| shape | `g` (BF16 step) | whole-model |
|---|---|---|
| H=768, 12 layers, 8×1024 | ~46% | 2.09x |
| H=2048, 16 layers (~808M), 2×2048 | **88%** | **2.43x** |

At H=768 the FP4 step is 46% GEMM, 17% attention, 17% quantize, 9% loss. Getting
`g` up is mostly coverage and shape, not kernels — but coverage is a trade, not a
free win. Measured at 10k steps (LLM_Project, FP32 master weights): quantizing
the **LM head** is worth +0.26x speed for +0.050 nats, the best on the board
because it is one large GEMM (`vocab % 32 == 0`; pad 50257 → 50304). The
**attention projections** are many small GEMMs and cost about the same loss for
a third of the speed, so take them only if you need the last fraction (GQA's k/v
are narrower and constrain separately). That trade was measured on the laptop
at 114M. Counted as speed to the same loss on B200 (2026-12-05,
`docs/BENCHMARKS.md`), with 114M token values full coverage beats MLP + head at
the 7B and 70B classes (1.55x / 1.87x against 1.38x / 1.50x), and the best
recipe keeps MXFP4 in the MLPs only, with attention and head in MXFP8
(torchao): 1.66x / 1.97x. With 0.35B token values it is 1.44x / 1.71x, about
level with Transformer Engine's FP8 at the 7B class and ahead at the 70B
class. Benchmark 8-bit GEMMs on operands scaled as their quantizers would
scale them (`scripts/bench_gemm_8bit.py`): unscaled casts read 9-12% fast. The
score matmuls remain the one GEMM term FP4 does not reach — a batched FP4
attention with backward, which no repo here has. Sparse attention (QSA in
LLM_Project) caps that term at long sequence and lifts the 8K ratio 1.56x →
1.78x. The full accounting and ranked levers are in `LLM_Project/ISSUES.md`;
the whole-model numbers on B200 and B300 are in the README, and the analysis
in `docs/TRAINING_PERFORMANCE.md`. LLM_Project is the internal, unreleased
training project the README describes.

Sanity check on a new model: GEMM should be 65-70% of forward and ~73% of
backward (`scripts/profile_layer_breakdown.py`). Much less than that means
something outside the GEMMs is dominating and is worth finding before tuning
kernels.

## RHT is off by default

`use_rht=False` is the default on every layer class. The paper recommends the Random Hadamard Transform with stochastic rounding, but RHT costs accuracy in this implementation: on the convergence harness it reaches 1.35 against nearest's 0.64 at 7B, and it is ~8% slower. Per-tensor it behaves correctly since the block-scale fix (heavy-tailed forward SQNR 14.06 → 16.01 dB *with* RHT), so the transform works — but 0.7 dB of SQNR does not explain 2.1x of final loss, and that discrepancy is unresolved. There is no reason to turn it on until the gap is understood. See `docs/TRAINING_PERFORMANCE.md`, Part 3.

## Architecture

### Layout

```
python/mxfp4_llm/
├── ops.py                     # Hardware-agnostic API: quantize_mxfp4/dequantize_mxfp4/matmul_mxfp4
├── hadamard.py                # RandomHadamard, RandomSignGenerator, fast_hadamard_transform
├── nn/linear.py               # MXFP4Linear, mxfp4_gelu_mlp, MXFP4ParallelLinears, MXFP4FusedLNLinear,
│                              # MXFP4GeluLinear, gradient sinks (+ MXFP4LinearCachedFunction)
└── backends/
    ├── __init__.py            # detect_backend(): compute cap >= 10 → blackwell, else fallback
    ├── blackwell.py           # Low-level API + JIT loader; the file to read first
    ├── blackwell_autograd.py  # MXFP4LinearFunction, MXFP4FusedLNLinearFunction, MXFP4FusedGeluLinearFunction
    ├── blackwell_utils.py     # to_blocked() — standalone TMEM scale swizzle
    └── fallback.py            # microxcaling software emulation (optional)

csrc/common/
├── mxfp4_format.h                   # the format constants (block size, E2M1_EMAX, FP4_MAX_NORMAL)
└── scales.cu                        # JIT: E8M0 scale computation

csrc/cuda/blackwell/
├── quantize_native_fp4.cu           # pre-built .so: hardware cvt.rn.satfinite.e2m1x2.f32
├── layernorm_quantize_fused.cu      # pre-built .so: LN + quantize + swizzle in one kernel
├── quantize_native_bindings.cpp     # pre-built .so: its PyBind11 bindings
├── quantize_optimized.cu            # JIT: software nearest
├── quantize_stochastic_optimized.cu # JIT: software stochastic (single-pass)
├── stochastic_round.cu              # JIT: the two-step stochastic and dither-scale kernels (software path)
├── quantize_dual_output.cu          # JIT: one read → row-major + col-major FP4; v3, the fallback for v4
├── quantize_dual_output_v4.cu       # JIT: the default dual-output kernel (fwd cache, backward, sync_weights)
├── to_blocked.cu                    # JIT: standalone TMEM swizzle
├── fp4_matmul.cu                    # JIT: dequant + BF16 matmul
├── fp4_gemm/fp4_gemm.cu             # JIT: CUTLASS FP4×FP4 GEMM, its variants and fused epilogues
├── fp4_gemm/fp4_gemm_configs.cu     # not compiled or included by anything: early tile-configuration notes
├── fp4_gemm/README.md               # the GEMM's operands, variants and tile order
├── hadamard/fwht.cu                 # JIT: Fast Walsh-Hadamard Transform
└── bindings.cpp                     # PyBind11 for all JIT kernels
```

The package imports as **`mxfp4_llm`**, not `mxfp4`. The public inference library `moiz-mxfp4` claims `mxfp4`, and both used to collide -- it ships `mxfp4/backends.py` (a module) where this ships `mxfp4/backends/` (a package), so whichever landed later on `sys.path` won and neither worked. The training project needs both in one process, so this one imports as `mxfp4_llm` (its distribution is `moiz-mxfp4-train`).

`ops.py` is the hardware-agnostic layer (default `round_mode="dither_scale"`); `backends/blackwell.py` is the Blackwell-specific layer that all the training code actually calls. New Blackwell functionality goes in `blackwell.py`, not `ops.py`.

### GEMM entry points

| Function | Pipeline | Use case |
|---|---|---|
| `matmul()` | quantize → dequantize → cuBLAS BF16 GEMM | Software emulation, `dither_scale` training |
| `matmul_native()` | quantize → CUTLASS FP4×FP4 GEMM → BF16 out | Standard native path; falls back to BF16 when `K < 32` or `K % 32 != 0` |
| `matmul_native_fp4_out()` | GEMM with fused FP4 quantized output | Layer boundaries with no activation |
| `matmul_native_gelu_fp4_out()` | GEMM + GELU + FP4 output in one epilogue | MLP first linear; backward must recompute pre-GELU via BF16 GEMM |
| `matmul_with_fp4_weights()` | quantize activations only, pre-quantized weights | Inference with `quantize_weights()` |

The raw kernel `kernels.fp4_gemm(packed_a, packed_b, scales_a, scales_b, M, K, N)` expects **A row-major `[M, K]` and B stored as `[N, K]`** (i.e. already transposed for column-major B). Getting this wrong produces silently wrong results, not an error — this is the most common source of bugs when adding a new GEMM call site. `fp4_gemm(..., out=C, beta=1.0)` accumulates into an existing BF16 tensor (`C = A·B + beta·C`), which is how gradient sinks sum weight gradients.

On data-center Blackwell the GEMM has several builds (`fp4_gemm_set_variant`, `MXFP4_GEMM_VARIANT`) and takes its tile order at run time (`fp4_gemm_set_schedule`, `MXFP4_GEMM_RASTER` / `MXFP4_GEMM_SWIZZLE`). Every variant and order computes the same result; the defaults are CUTLASS's. [`csrc/cuda/blackwell/fp4_gemm/README.md`](csrc/cuda/blackwell/fp4_gemm/README.md) has the list.

### Quantization modes

| Mode | Use case | Notes |
|---|---|---|
| `dither_scale` | Software GEMM path (`matmul()`, emulation) | 0.75 pre-scale, stochastic rounding between E2M1 neighbours, 4/3 dequant scale-back (Tseng et al., 2025); **software only** — never reaches the native kernel |
| `nearest` | CUTLASS native GEMM, forward activations, cached weights | Standard MXFP4; what the hardware expects |
| `stochastic` | Backward gradient quantization | v4 (default) rounds between true E2M1 neighbours: hardware `cvt.rs` on sm_100a and sm_103a, exact software elsewhere. **v3 (and `quantize_native_fp4.cu`) is biased for \|x/scale\| >= 2**: fixed +-0.25 dither, so [2,4) keeps a +-0.20 bias and [4,6] is round-to-nearest. At 114M / 10k steps fixing it moved the loss within noise. The software kernels (`use_native=False`, or no pre-built `.so`) round between true neighbours with `float_to_fp4_e2m1_stochastic`; before 2026-12-03 they rounded to integers and encoded 4 and 5 as 6 |

`matmul_native()` and the fused-output variants **silently override `dither_scale` → `nearest`** — intentional, since dither breaks the CUTLASS block-scale format. `quantize(use_native=True)` only takes the native path for `nearest`/`stochastic`; `dither_scale` always falls through to the JIT software kernel.

### Dual-output kernel selection

`quantize_dual_output` dispatches to **v4** (`quantize_dual_output_v4.cu`) by
default. It is instruction-lean, its nearest output is byte-identical to v3,
and its stochastic rounding is corrected. It was validated on B200: 12% less
FP4 step time by itself, with the hardware-SR unbiasedness tests passing.
It covers whole 128x128 plain / 64x128 GELU tiles without RHT and falls back to
v3 (`quantize_dual_output.cu`) otherwise. `MXFP4_DUAL_KERNEL=v3` restores v3
everywhere. `MXFP4_SR_IMPL=auto|hw|sw` picks v4's rounding;
`auto` uses the calibrated hardware `cvt.rs` on sm_100a and sm_103a. Tests switch
in-process with `kernels.dual_set_kernel(3|4)` / `dual_set_sr(...)`.
`dual_config()` reports what is in effect. The v3 controls
(`MXFP4_DUAL_TILE_POLICY`, `_TN_MULT`, `_WIDE_LOADS`, `_BIT_SCALE`) do not
affect v4.

Seeds: with `seed=None`, v4 reads the default CUDA generator's Philox state
in-kernel. That follows `torch.cuda.manual_seed` and is **CUDA-graph safe**:
each replay gets a fresh offset. v3 takes a host seed and refuses stochastic
calls during stream capture, because a captured seed would repeat the same
rounding noise every step. v4's fused GELU and GELU-backward use `tanh.approx` by default
(`MXFP4_GELU=fast`): 17% faster on B200. Values change by ~5e-4 relative, and
the 10k-step 114M C4 loss delta was +0.1012 vs +0.1118 exact (within noise).
`MXFP4_GELU=exact` (or `dual_set_gelu(0)`) restores v3-identical values.
`MXFP4_GELU_STAGE=bf16` (or `dual_set_gelu_stage`) stages the fused-GELU
kernels' values as BF16 instead of FP32; it needs whole 128x128 tiles and is
off by default (`f32`). `docs/STOCHASTIC_ROUNDING.md` covers the rounding.

### Runtime switches

Every environment variable the engine reads. The kernel switches are read once,
at first use; the two marked *import* are read when `mxfp4_llm.nn.linear` is
imported. The default is listed first.

| Variable | Values | What it selects |
|---|---|---|
| `MXFP4_DUAL_KERNEL` | `v4`, `v3` | The dual-output quantizer (`dual_set_kernel`) |
| `MXFP4_SR_IMPL` | `auto`, `hw`, `sw` | v4's stochastic rounding (`dual_set_sr`); `hw` raises where `cvt.rs` is unavailable |
| `MXFP4_GELU` | `fast`, `exact` | v4's fused GELU: `tanh.approx`, or v3-identical values (`dual_set_gelu`) |
| `MXFP4_GELU_STAGE` | `f32`, `bf16` | Staging of the fused-GELU kernels (`dual_set_gelu_stage`) |
| `MXFP4_GEMM_VARIANT` | `default`, `nosrc`, `lean4`, `lean8`, `direct`, `lean8s`, `lean6s`, `directs`, `nosrcd`, `ultra`, `ultratma` | The GEMM build (`fp4_gemm_set_variant`); consumer Blackwell accepts only `default`, and the last two need a B300 |
| `MXFP4_GEMM_RASTER`, `MXFP4_GEMM_SWIZZLE` | `heuristic`, `m`, `n`; `1`, `2`, `4`, `8`, `16` | The GEMM's tile order (`fp4_gemm_set_schedule`) |
| `MXFP4_GRADW_MIN_PARAMS` (*import*) | `0`, any integer | Smallest `out_features * in_features` that takes the FP4 grad-weight path |
| `MXFP4_COMPILE_BOUNDARY` (*import*) | `trace`, `opaque` | Whether `torch.compile` traces into the native layers |
| `MXFP4_DUAL_TILE_POLICY` | unset, `profiled` | v3 only: the 64x64 tile at the shapes B200 counters favoured |
| `MXFP4_DUAL_TN_MULT` | unset, `1`, `2` | v3 only: force the 64x64 or the 64x128 tile |
| `MXFP4_DUAL_WIDE_LOADS` | `preload`, `stream` | v3 only: load staging of the wide tile (no gain on B200) |
| `MXFP4_DUAL_BIT_SCALE` | `0`, `1` | v3 only: bit-based scale selection (no gain on B200) |
| `MXFP4_GEMM_VERBOSE` | unset, any value | Print each GEMM shape's configuration and workspace size once, to stderr |
| `MXFP4_CUDA_LINEINFO` | unset, `1` | Build the JIT kernels with `-lineinfo`, for Nsight Compute |

`CUDA_HOME` (or `CUDA_PATH` for `setup.py`) locates the toolkit, and
`TORCH_EXTENSIONS_DIR` the JIT cache.

### Fused TMEM scale swizzle (`scale_cols=`)

CUTLASS block-scaled GEMMs need E8M0 scales in a TMEM swizzle layout. There are two ways to get it, and the fused one is now the default in all hot paths:

- **Fused (preferred)**: pass `scale_cols = K // 32` to `quantize()` / `quantize_native()`. The kernel writes swizzled scales directly, eliminating a separate `to_blocked()` launch and its HBM round-trip. Output buffer must be sized `n_row_blocks * n_col_blocks * 512` bytes, where `n_col_blocks = ceil(scale_cols / 4)` and `n_row_blocks = ceil(rows / 128)` — not `num_blocks`.
- **Separate**: `to_blocked(scales_2d)` from `blackwell_utils.py`, taking a `[rows, K//32]` scale matrix. Only reached by `sync_weights()`'s software fallback now; the native path gets swizzled scales straight from `quantize_dual_output`.

When `scale_cols=0` (the default), scales come back flat and unswizzled — only valid for the dequantize path, never for `fp4_gemm`.

### Weight caching and layer classes

`MXFP4Linear` keeps BF16 master weights (for the optimizer) plus a **dual FP4 cache** refreshed by `sync_weights()`:
- `_weight_fp4_packed` / `_weight_fp4_scales` — `weight [out, in]`, blocks span `in`, used by the forward GEMM.
- `_weight_fp4_packed_bwd` / `_weight_fp4_scales_bwd` — `weight.T [in, out]`, blocks span `out`, used by `grad_input`.

Both orientations are required, and not because of a layout detail — an MX scale block spans 32 elements along the GEMM's reduction dimension, which differs between the forward and grad_input GEMMs, so the two caches hold genuinely different quantizations of the same weight. `sync_weights()` gets both from one `quantize_dual_output` call (5x faster than the two-pass + BF16-transpose path it replaced, and that cost lands in the optimizer step). Call it after `optimizer.step()` (or set `auto_sync=True`); `out_features` must be divisible by 32.

`MXFP4ParallelLinears(layers)` runs several bias-free `MXFP4Linear`s on one
input (GQA Q/K/V) as a single linear. It quantizes the concatenated weight
once, runs one GEMM per direction, and sums grad_input in the FP32
accumulator. Forward output and grad_weight are bit-identical to the separate
layers.

It owns the members' FP4 cache but not their parameters:
- it is deliberately not a registered submodule;
- the first member's `sync_weights()` refreshes it;
- calling a member directly raises.

Opt-in paths, all off by default:
- `MXFP4Linear(..., reuse_weight_cache=True)` reuses the FP4 cache's storage on every `sync_weights()` instead of allocating. Call `sync_weights()` only after every backward that used the previous cache: the buffers are overwritten in place, and a backward that still needs them raises.
- `MXFP4_COMPILE_BOUNDARY=opaque`, set before the package is imported, keeps the native layers out of `torch.compile`'s tracing while the surrounding model still compiles.
- Gradient sinks (`attach_grad_sinks(module)`, then `set_grad_sink_mode("assign" | "add")` before each `loss.backward()`) make the grad-weight GEMM write straight into `weight.grad`, accumulating in its FP32 accumulator, so autograd adds nothing. `tests/test_grad_sink.py` shows the protocol.

For building an MLP block, prefer `mxfp4_gelu_mlp()` over constructing two `MXFP4Linear`s around an `F.gelu` — see **Building a model on this package** above. It fuses the activation into both directions' quantize kernels and is worth 0.46x of end-to-end speedup at 70B, most of which is not recoverable by any kernel change.

Autograd functions:
- `MXFP4LinearCachedFunction` (`nn/linear.py`) — the training path; only activations are quantized in forward.
- `MXFP4LinearFunction` (`blackwell_autograd.py`) — stateless functional; re-quantizes weights every forward.
- `MXFP4FusedLNLinearFunction` — fused LN+quantize forward (`layernorm_quantize()`, saves mean/rstd), recomputes LN output in backward instead of saving the BF16 tensor. Backs `MXFP4FusedLNLinear`, a drop-in for `x = ln(x); x = linear(x)`.
- `MXFP4FusedGeluLinearFunction` — backs `MXFP4GeluLinear`; `forward()` returns BF16 for autograd, `forward_fp4()` returns packed FP4 + scales for zero-copy chaining into the next layer's GEMM (not autograd-tracked).

### Backward pass

`grad_input = grad_output @ weight` uses the cached transposed weight. `grad_weight = grad_output.T @ input` has two paths, gated by `_use_fp4_gradw()` in `nn/linear.py` (`use_native`, `batch % 32 == 0`, `in_features % 32 == 0`, and `out_features * in_features >= _FP4_GRADW_MIN_PARAMS`):

- **FP4 GEMM** (the default — the floor is 0, so this applies whenever the structural conditions hold). `quantize_dual_output()` reads `grad_output` once and emits both row-major (for `grad_input`) and col-major (for `grad_weight`) FP4 with swizzled scales. Forward emits the input in both orientations the same way, caching the col-major copy as `ctx.packed_input_T`.
- **BF16 fallback**: `torch.mm(grad_output_2d.t(), input_2d)`. Reached when the gate is off — do not "optimize" it into an FP4 path with a `.t().contiguous()`.

Forward and backward must compute this gate identically — forward caches the tensor backward consumes — which is why it lives in one helper. `_FP4_GRADW_MIN_PARAMS` reads from the `MXFP4_GRADW_MIN_PARAMS` env var so the floor can be swept without an edit; every layer size measured on B200 (45M and up) wins with it at 0, but smaller layers are untested and may want one.

**The col-major operands are not removable by better plumbing.** An MX scale block is 32 consecutive elements along the GEMM's reduction dimension K. Forward has `K = in_features`; grad_weight has `K = batch`. The same element lands in a different 32-element group in each and gets a different E8M0 scale, so the forward's row-major input cannot feed grad_weight no matter what CUTLASS layout tag B carries. Switching `LayoutBTag` to `RowMajor` does compile — that is not evidence, and a wrong layout here yields silently incorrect gradients rather than an error.

### Correctness invariants

- **`nearest` for forward** (activations and cached weights). Stochastic rounding on activations adds noise with no unbiasedness benefit — only gradients benefit. `MXFP4Linear` and `MXFP4FusedLNLinear` hard-code `nearest` in `sync_weights()` regardless of `round_mode`, and `MXFP4Linear` does in its forward too.
- **`stochastic` for backward** grad_output quantization — this is the correctness-critical path for unbiased gradients per the paper.
- **Nibble order**: the quantize kernels and the `fp4_gemm` mainloop pack even element → HIGH nibble; the CUTLASS block-scale epilogue packs even → LOW. `matmul_native_fp4_out()` and `matmul_native_gelu_fp4_out()` therefore swap nibbles on their output before returning. Any new fused-epilogue kernel needs the same swap.
- **RHT**: `RandomHadamard` applies FWHT + random ±1 signs before quantization; signs are cached per tensor dimension in `RandomSignGenerator`.
- **The software codec must match the hardware.** `float_to_fp4_e2m1` / `fp4_e2m1_to_float` in `csrc/common/mxfp4_format.h` are what the software quantize kernels and `dequantize()` use; the native kernels convert with `cvt` and the GEMM decodes in the tensor cores. E2M1's magnitudes are {0, 0.5, 1, 1.5, 2, 3, 4, 6} (code `0b001` is 0.5, the one subnormal), and nearest rounds ties to the even code and saturates at 6, as `cvt.rn.satfinite` does. `tests/test_e2m1_codec.py` checks every code, byte-for-byte agreement with the hardware, and unbiased software stochastic rounding. Until 2026-12-03 they disagreed (docs/TRAINING_PERFORMANCE.md, Part 3). The training path was not affected unless the pre-built extension was missing: then `blackwell.py` warns at import, and `MXFP4Linear` quantizes its weight caches (and single-output gradients) with the software kernels.
- **MXFP4 format**: E2M1 elements (4-bit) packed two per byte, E8M0 scales (8-bit), 32-element blocks per OCP MX spec. The block scale is `2^(floor(log2(absmax)) - E2M1_EMAX)` with `E2M1_EMAX = 2`, one power of two higher when the absmax would otherwise exceed 6 after scaling. That lands a block's absmax in (3, 6], near E2M1's top magnitude, rather than near 1.0. Without the offset the quantizer only reaches five of the format's eight magnitudes — worth 5-7 dB of SQNR, and it was the cause of the convergence gap. `FP4_MAX_NORMAL` is 6.0, not 3.0. Both live in `csrc/common/mxfp4_format.h`; changing them means rebuilding **both** the JIT kernels and the pre-built `.so` (`pip install -e .`), or the cross-path consistency tests will fail — correctly.

## External Dependencies

| Dependency | Location | Purpose |
|---|---|---|
| CUTLASS 4.x | `external/cutlass/` (git submodule) | FP4 tensor core kernels |
| microsoft/microxcaling | pip, optional | Software MXFP4 emulation (`backends/fallback.py`) |

## Documentation Map

Current: `README.md`, this file, `docs/BENCHMARKS.md` (measured numbers), `docs/TRAINING_PERFORMANCE.md` (the analysis), `docs/STOCHASTIC_ROUNDING.md` (how gradients are rounded), `csrc/cuda/blackwell/fp4_gemm/README.md` (the GEMM) and `scripts/README.md` (the benchmark and profiling scripts). How this engine behaves inside a full model (the speedup tables, accuracy runs, and the session records that BENCHMARKS.md cites) is in the companion training project, LLM_Project (`MXFP4_STACK.md`, `ISSUES.md`, `benchmarks/`). That project is internal and unreleased; the README's Results section summarizes its numbers and says so. The development logs of earlier phases are not part of this repository.
