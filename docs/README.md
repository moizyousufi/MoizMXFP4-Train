# Documentation

| Document | What it is |
|---|---|
| [`BENCHMARKS.md`](BENCHMARKS.md) | Measured kernel and training-step numbers, newest first, and the kernel history |
| [`TRAINING_PERFORMANCE.md`](TRAINING_PERFORMANCE.md) | The analysis: where a step's time goes, what limits the speedup, what was tried and what it returned |
| [`STOCHASTIC_ROUNDING.md`](STOCHASTIC_ROUNDING.md) | How gradients are rounded, which kernels are unbiased, and what was measured |

Elsewhere in the repository:

| Document | What it is |
|---|---|
| [`../README.md`](../README.md) | Overview, results, install, quick start |
| [`../CLAUDE.md`](../CLAUDE.md) | The developer guide: architecture, build paths, runtime switches, correctness invariants, how to build a model on the package |
| [`../csrc/cuda/blackwell/fp4_gemm/README.md`](../csrc/cuda/blackwell/fp4_gemm/README.md) | The FP4 GEMM: operands, variants, tile order |
| [`../scripts/README.md`](../scripts/README.md) | The benchmark, profiling and accuracy scripts |

The whole-model results these documents cite were measured with an internal,
unreleased training project built on this engine. Paths that start with
`LLM_Project/`, archive names and commit hashes refer to its records and to the
engine's private development history, which are not in this repository.
