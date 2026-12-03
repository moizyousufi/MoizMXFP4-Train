# Contributing

Issues and pull requests are welcome.

## Reporting a bug

Open an issue with:
- the GPU (`nvidia-smi`), driver, CUDA toolkit (`nvcc --version`), and torch
  version;
- what you ran, and the full error or the numbers you got;
- for a numerics problem, the shapes and rounding mode, and whether
  `scripts/accuracy_report.py --quick` reproduces it.

For a security issue, use GitHub's private vulnerability reporting (the
Security tab, "Report a vulnerability") rather than a public issue.

## Making a change

1. Set up the environment and build as in the [README](README.md).
2. Run the tests on a Blackwell GPU: `pytest tests/ -q`. A change to a quantize
   kernel, a rounding mode or RHT should also pass
   `tests/test_accuracy_regression.py`, which pins the numerics.
3. Keep both build paths working: the JIT kernels (`backends/blackwell.py`)
   and the pre-built extension (`setup.py`). [`CLAUDE.md`](CLAUDE.md) explains
   both, and the invariants a change must not break (operand layouts, nibble
   order, which tensors are rounded stochastically).
4. Performance claims need same-box measurements: the BF16 and MXFP4 arms (or
   the before and after) on one GPU, one shape per process. Report absolute
   times, not only ratios, and benchmark GEMMs on random operands. Update
   `docs/BENCHMARKS.md` or `docs/TRAINING_PERFORMANCE.md` with what you
   measured, as a dated section.

New source files carry the license header:

```
# Copyright (c) <year> <your name>
# SPDX-License-Identifier: Apache-2.0
```

By contributing, you agree that your contribution is licensed under the Apache
License 2.0, the license of this project.
