# MoizMXFP4-Train

**MXFP4 training on NVIDIA Blackwell.** The forward pass and both gradients of
every linear layer run on native FP4 tensor cores, with unbiased stochastic
rounding for the gradients.

By Moiz Yousufi · [Apache-2.0](LICENSE)

## What this is

[Training LLMs with MXFP4](https://arxiv.org/abs/2502.20586) (Tseng, Yu & Park,
AISTATS 2025) showed that the backward pass can run in MXFP4 and still train
close to BF16, if the gradients are rounded stochastically. Its reference
implementation emulated the FP4 arithmetic.

This repository began as a fork of that reference implementation and replaces
it with a native engine for Blackwell GPUs:
- CUTLASS FP4 GEMMs for the forward, grad-input and grad-weight products;
- fused quantizers;
- drop-in PyTorch layers.

None of the original Megatron-LM / TransformerEngine code remains (see
[`NOTICE`](NOTICE) for attribution). This is an independent project, not
affiliated with or endorsed by Amazon or NVIDIA.

## Results

> **Where the whole-model numbers come from.** Every model-level result in this
> README (speedups, scaling, context length, accuracy) was measured by training
> an internal, unreleased LLM: a private codebase built on this package, with
> dense-attention, Gated DeltaNet and hybrid models trained on C4. That model
> and its training code are not public and may not be released, so these
> results cannot be reproduced from this repository alone.
> [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) and
> [`docs/TRAINING_PERFORMANCE.md`](docs/TRAINING_PERFORMANCE.md) cite its
> session records by path (`LLM_Project/...`); those records are private too.
> The FFN-block and kernel numbers in `docs/BENCHMARKS.md` can be reproduced
> with this repository's [scripts](scripts/README.md).

Whole training steps against BF16 on the same GPU, with every linear layer in
MXFP4 (MLP, attention projections, LM head) and real C4 tokens:

| GPU | Model | Speedup over BF16 |
|---|---|---:|
| B200 | 70B-class width (8192), context 2048 | **2.69×** |
| B200 | 7B-class width (4096), context 2048 | **2.24×** |
| B200 | 70B-class width, context 4096 / 8192 | 2.56× / 2.38× |
| B300 | 70B-class width, B300's own FP4 kernel | **3.10×** |

- **Depth:** the large models do not fit on one GPU. Each width was measured at
  two depths and the per-layer cost extended to full depth. At 6 layers the
  measured speedups are 2.70× (B200) and 3.07× (B300).
- **Why not 4×:** both precisions run at the GPU's power limit, and there the
  FP4 GEMMs are 3.2-3.4× faster than BF16, not 4×.
- **Accuracy:** at 114M-207M parameters over 10k steps of C4, MXFP4 adds
  0.11-0.13 nats of loss with every linear layer in FP4, and 0.01 with only the
  MLPs in FP4.
  - The gap had not levelled off at 10k steps: with every linear layer in FP4
    it grew by a further 0.002-0.006 nats over the last 2,000 steps of every
    run.
  - Nothing has been measured above ~200M parameters or past 10k steps, so the
    cost at larger scale and longer horizons is not known.

### Scaling with model size

B200, context 2048, 131k tokens per optimizer step:

| Model class | Width | Layers | Parameters | Speedup, 2026-11-30 kernels | Speedup, current kernels |
|---|---:|---:|---:|---:|---:|
| 0.35B | 1024 | 24 | 0.32B | 1.41× | |
| 1.3B | 2048 | 24 | 1.2B | 1.75× | |
| 3B | 3072 | 32 | 3.3B | 1.97× | |
| 7B | 4096 | 32 | 5.8B | 2.16× | **2.24×** |
| 13B | 5120 | 40 | 11.3B | 2.23× | |
| 20B | 6144 | 48 | 19.3B | 2.39× | |
| 70B | 8192 | 80 | 56.8B | 2.46× | **2.69×** |
| 175B | 12288 | 96 | 152.8B | 2.36× | |

- **Width drives the speedup, not depth.** At width 4096 it measured 2.21× /
  2.19× / 2.16× at 4 / 12 / 24 layers.
  - Smaller models gain less because their GEMMs are a smaller share of the
    step: attention, norms, the loss and the optimizer cost both precisions
    the same.
  - Past the 70B class it stops growing. Both precisions run at the 1000 W
    power limit at every size from 808M up, and as matmuls fill more of the
    step, MXFP4's clock sinks toward BF16's.
- **Method:** only the 0.35B row ran at full depth. Larger models do not fit on
  one GPU, so each width was measured at two depths and the per-layer cost
  extended to full depth. Checked against a complete 4.4B model: 2.18×
  predicted, 2.16× measured.
- **Current kernels** were re-measured on 2026-12-01 with the settings the
  training runs use: `MXFP4_GEMM_VARIANT=nosrc`, `MXFP4_GEMM_RASTER=m`,
  `MXFP4_GEMM_SWIZZLE=8` and `MXFP4_GELU_STAGE=bf16`. The other rows predate
  those settings and were not re-measured.
- **B300:** at the 70B class it measured 2.78× with the B200 kernels and 3.10×
  with its own (`MXFP4_GEMM_VARIANT=ultra`).
- **Across GPUs:** data parallel on 2× B200 kept 96.8-99.1% of linear scaling at
  808M and 4.4B, in both precisions. FSDP `FULL_SHARD` trains correctly but
  runs without CUDA graphs and scales worse; use it only for models that do not
  fit on one GPU.

### Longer context

Attention's own products (Q·Kᵀ and the product with V) stay in BF16: this
engine has no FP4 attention. They cost both precisions the same time, so the
speedup falls as context grows. At the 70B-class width:

| Context | Speedup, full depth (2026-11-30 / current) | BF16 ms/step, 6 layers | MXFP4 ms/step, 6 layers |
|---:|---:|---:|---:|
| 2048 | 2.46× / **2.69×** | 2878 | 1068 |
| 4096 | 2.35× / **2.56×** | 2955 | 1146 |
| 8192 | 2.21× / **2.38×** | 3126 | 1299 |

From 2k to 8k the BF16 step grows 9% and the MXFP4 step 22%. The step times
are with the current kernels.

Layers whose cost grows more slowly with context keep the speedup. Per layer,
B200, width 8192. With a bounded span, each token attends its own chunk of
W = 1024 tokens and the chunk before:

| Context | Dense attention | Attention, bounded span (W = 1024) | Gated DeltaNet |
|---:|---:|---:|---:|
| 2048 | 2.59× | 2.59× (same computation) | 2.22× |
| 8192 | 2.30× | not run | 2.21× |
| 32768 | 1.73× | 2.25× | 2.13× |

- **A hybrid holds it at 32k.** Three Gated DeltaNet layers per bounded
  attention layer, at a context of 32768, measured 1.87× / 2.07× / 2.15× at
  the 7B / 20B / 70B classes (full-depth fits). On B300 the 70B class measured
  2.43× with the B200 kernels.
- **One 1,048,576-token sequence trains on one B200.** This was a 0.35B hybrid,
  all 24 layers, with activation recomputation: 1.31× (BF16 175k tokens/s,
  MXFP4 230k) at 132 / 145 GB peak memory.
- **What MXFP4 covers there:** in the Gated DeltaNet layers, MXFP4 covers the
  projections and the MLP. The recurrence runs in 16/32-bit in both
  precisions, on fla's kernels for the numbers above. FlashQLA's kernels run it
  2.5-2.7× faster on B200 and lift the 70B-class hybrid (4 layers) from 2.40×
  to 2.56×.

### Against 8-bit training

MXFP4 is faster than 8-bit training but loses more quality per token, so the
fair comparison is speed to the same loss: the speedup over BF16, times how
many BF16 tokens each of the recipe's tokens is worth. Speeds below are from
one B200; the token values come from 114M models trained 10k steps on C4 and
scored on held-out text (2026-12-03). The 8-bit recipes are torchao 0.18's,
on the same trainer. MXFP8 is NVIDIA's recipe: E4M3 everywhere, 32-element
blocks.

| Recipe | Loss vs BF16 | 7B class: speed | to equal loss | 70B class: speed | to equal loss |
|---|---:|---:|---:|---:|---:|
| MXFP8, every linear layer | +0.001 | 1.35× | 1.34× | 1.51× | 1.50× |
| MXFP4, every linear layer | +0.132 | 2.24× | 1.52× | 2.70× | 1.83× |
| MXFP4 MLPs, MXFP8 attention and LM head | +0.020 | 1.94× | **1.75×** | 2.31× | **2.08×** |

- **MXFP4 in the MLPs with MXFP8 elsewhere** was the fastest way to a given
  loss at every shape from 0.35B up, on the B200 and on an RTX 5090 Laptop
  (whole-model speeds measured there too). In FP4 the LM head alone
  costs about as much loss as all the attention projections together (about
  +0.056 each): MXFP4 in the MLPs and head lost +0.075.
- **Against a perfect FP8.** If conversion cost nothing, FP8 would reach an
  estimated 1.58-1.66× (7B class) and 1.70-1.94× (70B class) speed, from this
  B200's measured matmul times. The mixed recipe beats that to equal loss;
  MXFP4 in every layer only ties it.
- **Small models:** on a B200 no 8-bit recipe beats BF16 at 0.35B or below.
  To equal loss the mixed recipe gains 13% at 0.35B, and at 114M nothing beats
  BF16.
- **NVFP4's format** (16-element blocks with finer scales) cut MXFP4's added
  loss from +0.130 to +0.071, measured in emulation with the same recipe. This
  engine does not implement NVFP4.
- **Limits:** the token values were measured at 114M over 82M tokens, one run
  per recipe. Repeat runs of one recipe differed by up to 0.011 at the same
  step, so differences under about 0.01 are not resolved. Each token value is
  an upper bound, because BF16's loss at the crossing point is mid-schedule.
  FP8 here is torchao's; Transformer Engine was not measured.

Kernel-level numbers are in [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md), and
the step analysis in
[`docs/TRAINING_PERFORMANCE.md`](docs/TRAINING_PERFORMANCE.md).

## What's in it

- **Native MXFP4 GEMMs** (CUTLASS 4.x) for the forward, grad-input and
  grad-weight products, with BF16 output.
  - Builds for B200 (`sm_100a`), RTX 50-series (`sm_120a`) and B300 (`sm_103a`).
  - On B300 the build adds its own FP4 kernel, whose outputs matched the B200
    kernel's bit for bit at every shape tested.
- **A dual-output quantizer.** One read of a tensor gives both orientations the
  forward and backward GEMMs need. An MX scale block spans 32 elements along
  each GEMM's reduction axis, so the two orientations are genuinely different
  quantizations.
- **Rounding:** round-to-nearest for weights and activations, and unbiased
  stochastic rounding for gradients. The stochastic rounding uses hardware
  `cvt.rs` on B200/B300, and its seeds come from torch's generator, so it is
  CUDA-graph safe.
- **Layers:**
  - `MXFP4Linear`, which keeps FP4 weight caches in both orientations;
  - `mxfp4_gelu_mlp()`, with GELU fused into the quantizers in both
    directions;
  - `MXFP4ParallelLinears`, which runs Q/K/V as one GEMM;
  - `MXFP4FusedLNLinear`, with LayerNorm fused into the quantizer.
- **A software fallback** through `microsoft/microxcaling` (optional).

## Requirements

- An NVIDIA Blackwell GPU: B200, B300 or RTX 50-series, with a driver ≥ 580
  (CUDA 13).
- Python 3.11, torch 2.13 (CUDA 13.0 wheel), a CUDA 13.1 toolkit and a C++20
  host compiler. [`environment.yml`](environment.yml) provides all of them.

## Install

```bash
git clone --recursive https://github.com/moizyousufi/MoizMXFP4-Train.git
cd MoizMXFP4-Train
conda env create -f environment.yml
conda activate moiz-mxfp4-train
export CUDA_HOME="$CONDA_PREFIX"
pip install -e . --no-build-isolation
```

`pip install` builds the small pre-built extension for all three targets. The
GEMM and quantizer kernels compile on first use for the GPU present (about a
minute) and are cached in `$TORCH_EXTENSIONS_DIR`.

## Quick start

```python
import torch
from mxfp4_llm.nn.linear import MXFP4Linear, mxfp4_gelu_mlp

# An MLP with GELU fused into the quantizers: call it as fc2(fc1(x)).
fc1, fc2 = mxfp4_gelu_mlp(2048, 8192, bias=False)
proj = MXFP4Linear(2048, 2048, bias=False)
layers = torch.nn.ModuleList([fc1, fc2, proj]).cuda().to(torch.bfloat16)
for layer in layers:
    layer.sync_weights()                 # build the FP4 weight caches

opt = torch.optim.AdamW(layers.parameters(), lr=3e-4, fused=True)
x = torch.randn(4, 1024, 2048, device="cuda", dtype=torch.bfloat16, requires_grad=True)
loss = proj(fc2(fc1(x))).float().pow(2).mean()
loss.backward()
opt.step()
for layer in layers:
    layer.sync_weights()                 # after every optimizer step
```

The FP4 weight caches are stale until `sync_weights()` runs; pass
`auto_sync=True` to a layer to have it sync itself. How to wire a model so the
speedup survives is in [`CLAUDE.md`](CLAUDE.md), under "Building a model on
this package". It covers the fused GELU MLP, why the block's input needs a
gradient, and the fused optimizer.

## Tests

```bash
pytest tests/ -q
```

The suite needs a Blackwell GPU. Tests for another Blackwell part skip: the
B300-only tests, for example, skip on a B200.

## Documentation

- [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md): measured kernel and step numbers,
  newest first, and the kernel history.
- [`docs/TRAINING_PERFORMANCE.md`](docs/TRAINING_PERFORMANCE.md): where a step's
  time goes, what limits the speedup, and what was tried.
- [`docs/STOCHASTIC_ROUNDING.md`](docs/STOCHASTIC_ROUNDING.md): how gradients
  are rounded, and what was measured about it.
- [`csrc/cuda/blackwell/fp4_gemm/README.md`](csrc/cuda/blackwell/fp4_gemm/README.md):
  the FP4 GEMM, its variants and tile order.
- [`scripts/README.md`](scripts/README.md): the benchmark, profiling and
  accuracy scripts.
- [`CLAUDE.md`](CLAUDE.md): the developer guide, written for coding agents and
  useful to people too. Architecture, build paths, runtime switches,
  correctness invariants, and how to build a model on the package.

## Credits

- **The training recipe**: A. Tseng, T. Yu, Y. Park, *Training LLMs with
  MXFP4*, AISTATS 2025. This repository began as a fork of its reference
  implementation (Apache-2.0).
- **The FP4 GEMM** began from [QuTLASS](https://github.com/IST-DASLab/qutlass)
  by Roberto L. Castro (IST-DASLab, Apache-2.0).
- **[CUTLASS](https://github.com/NVIDIA/cutlass)** (NVIDIA, BSD-3-Clause),
  included as a submodule.

If you use this work, please cite the paper:

```bibtex
@inproceedings{tseng2025training,
  title={Training {LLM}s with {MXFP}4},
  author={Albert Tseng and Tao Yu and Youngsuk Park},
  booktitle={The 28th International Conference on Artificial Intelligence and Statistics},
  year={2025},
  url={https://openreview.net/forum?id=a8z5Q0WSPL}
}
```

and this repository ([`CITATION.cff`](CITATION.cff)).

## License

Apache-2.0: see [`LICENSE`](LICENSE). Attribution notices are in
[`NOTICE`](NOTICE).
