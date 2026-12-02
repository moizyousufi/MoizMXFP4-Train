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
  MLPs in FP4. It has not been measured above ~200M parameters or past 10k
  steps.

Kernel-level numbers are in [`BENCHMARKS.md`](BENCHMARKS.md), and the step
analysis in [`TRAINING_PERFORMANCE.md`](TRAINING_PERFORMANCE.md). The
whole-model measurements were made with the companion training project
(LLM_Project), whose session records those documents cite.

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

- [`CLAUDE.md`](CLAUDE.md): architecture, build paths, correctness invariants,
  how to build a model on the package.
- [`BENCHMARKS.md`](BENCHMARKS.md): measured kernel and step numbers, kernel
  history.
- [`TRAINING_PERFORMANCE.md`](TRAINING_PERFORMANCE.md): where a step's time
  goes, and what was tried.
- [`STOCHASTIC_ROUNDING_EXPLAINED.md`](STOCHASTIC_ROUNDING_EXPLAINED.md): why
  gradients need unbiased rounding.
- [`csrc/cuda/blackwell/fp4_gemm/README.md`](csrc/cuda/blackwell/fp4_gemm/README.md):
  the FP4 GEMM, its variants and tile order.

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
