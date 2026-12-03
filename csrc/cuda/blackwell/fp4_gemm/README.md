# FP4 GEMM: native MXFP4 × MXFP4 on Blackwell

`fp4_gemm.cu` is a block-scaled FP4 GEMM on Blackwell's FP4 tensor cores, built
on CUTLASS 4.x. Both operands are MXFP4 (E2M1 elements, one E8M0 scale per 32
elements along K); the output is BF16. It is the GEMM behind every MXFP4
forward, grad-input and grad-weight product in this package (`matmul_native()`
and the layers in `mxfp4_llm.nn.linear`). Measured numbers are in
[`docs/BENCHMARKS.md`](../../../../docs/BENCHMARKS.md).

## Operands

- **A is row-major `[M, K]`; B is stored as `[N, K]`** (already transposed).
  The raw entry point is
  `kernels.fp4_gemm(packed_a, packed_b, scales_a, scales_b, M, K, N)`. A wrong
  layout gives silently wrong results, not an error.
- **Scales** must be in the TMEM block-scaled swizzle layout: pass
  `scale_cols = K // 32` to the quantizers (fused), or swizzle with
  `to_blocked()`. Flat scales are only valid for dequantization.
- **K must be a multiple of 32.** `matmul_native()` falls back to BF16
  otherwise.
- **Nibble order**: the quantizers and this kernel's main loop pack the even
  element into the high nibble; CUTLASS's block-scale epilogue packs it into
  the low one. The fused-output variants swap nibbles before returning.

## Builds and variants

The JIT build targets the GPU it runs on: `sm_100a` (B200), `sm_103a` (B300,
built with `NDEBUG` under its own extension name) or `sm_120a` (RTX 50-series).
An `a` target runs only on its exact compute capability.

On data-center Blackwell, `fp4_gemm_set_variant(name)` (or
`MXFP4_GEMM_VARIANT=name` at start) picks the build. The arithmetic is the same
in every variant (same main loop, same FP32 → BF16 conversion); they differ in
how the epilogue stages tiles and how much of the SM the kernel holds:

| Variant | What it is |
|---|---|
| `default` | C + D, TMA epilogue, as many stages as fit |
| `nosrc` | `beta == 0` runs a kernel built without the C path (two more main-loop stages); `beta != 0` runs `default` |
| `lean4`, `lean8` | direct epilogue with 4 / 8 main-loop stages, leaving room on the SM for other kernels |
| `direct` | direct epilogue, as many stages as fit |
| `lean8s`, `lean6s`, `directs` | the same with the static tile scheduler, so kernels on other streams can start beside it |
| `nosrcd` | `nosrc` for `beta == 0`, the direct epilogue for accumulation |
| `ultra` | B300 only: CUTLASS's `Sm103` block-scaled main loop, direct epilogue. 1.15-1.18x `nosrc` per layer of GEMMs on B300, with outputs equal to the B200 kernel's bit for bit at every shape tested |
| `ultratma` | the `ultra` main loop with the TMA epilogue (no faster than `nosrc`) |

Consumer Blackwell has one kernel and accepts only `default`. The training
project selects `nosrc` on B200 and `ultra` on B300.

## Tile order

`fp4_gemm` takes the persistent scheduler's raster order and swizzle at run
time: `fp4_gemm_set_schedule("heuristic" | "m" | "n", 1 | 2 | 4 | 8 | 16)`,
or `MXFP4_GEMM_RASTER` / `MXFP4_GEMM_SWIZZLE` at start. The output is
bit-identical in every order (`tests/test_fp4_gemm_schedule.py`). On B200 at
width 8192, `m:8` keeps a layer's GEMMs at 27.1-27.5 ms per 32768 rows from
8192 to 131072 rows per call. In CUTLASS's default order the same GEMMs cost
12% more per row at 32768 rows per call than at 8192, and 15% more at 131072:
see `docs/BENCHMARKS.md`. The default here is CUTLASS's order
(`heuristic`, swizzle 1); `m:8` is opt-in.

## Fused epilogues

- `matmul_native_fp4_out()`: the output quantized to MXFP4 in the epilogue,
  for layer boundaries with no activation.
- `matmul_native_gelu_fp4_out()`: GEMM, GELU and FP4 output in one epilogue.
- `kernels.fp4_gemm(..., out=C, beta=1.0)`: `C = A·B + beta·C` into an
  existing BF16 tensor (the C entry point is `fp4_gemm_axpy`), used to
  accumulate weight gradients inside the grad-weight GEMM.

## Tests and benchmarks

```bash
pytest tests/test_fp4_gemm.py tests/test_fp4_gemm_variants.py \
       tests/test_fp4_gemm_schedule.py tests/test_fp4_gemm_ultra.py -v
```

`tests/test_fp4_gemm_ultra.py` requires `ultra` to equal the B200 kernel bit
for bit (it runs on a B300; elsewhere it skips).

`scripts/bench_fp4_gemm_configs.cu` benchmarks tile configurations on random
operands and samples the SM clock while it times. Constant operands raise the
clock and once made a configuration look 1.24x faster than it is in training.
Build it with the explicit `-gencode=arch=compute_100a,code=sm_100a` form:
plain `-arch=sm_100a` drops the arch suffix on CUDA 13 and fails on the FP4
instructions.

## Credits

The kernel began from [QuTLASS](https://github.com/IST-DASLab/qutlass) by
Roberto L. Castro (IST-DASLab, Apache-2.0); see the header of `fp4_gemm.cu`.
The MXFP4 training variants, fused epilogues, tile-order schedules and the
`sm_103a` kernel are this project's.
