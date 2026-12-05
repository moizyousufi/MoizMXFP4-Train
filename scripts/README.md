# Scripts

Benchmarks, profilers and accuracy checks for the engine. All of them need a
Blackwell GPU and the package installed (`pip install -e . --no-build-isolation`).
The numbers they produced are recorded in
[`docs/BENCHMARKS.md`](../docs/BENCHMARKS.md) and analysed in
[`docs/TRAINING_PERFORMANCE.md`](../docs/TRAINING_PERFORMANCE.md).

Rules that apply to all of them:
- **One shape per process, nothing else on the GPU.**
- **Compare absolute times on one box.** Two B200 instances differ by about
  3.7%, and the BF16 arm moves more between runs than the FP4 arm.
- **Random operands for GEMMs.** Constant operands raise the GPU's clock and
  once made a configuration look 1.24x faster than it is in training.

## Accuracy

| Script | What it does |
|---|---|
| `accuracy_report.py` | SQNR, relative error and cosine against FP32 for the forward output, `grad_input` and `grad_weight`, across rounding modes, RHT on and off, and input distributions; then a short convergence probe. `--quick` prints the accuracy table only. Run it after any change to a quantize kernel, a rounding mode or RHT. |
| `train_comparison.py` | The convergence harness: one FFN block fitted to a fixed teacher at the 7B / 13B / 30B / 70B shapes, in BF16 and the MXFP4 modes, with loss curves, speed and memory. Writes `phase4_llm_scale_results.json`. |
| `train_llm_scale.py` | Runs `train_comparison.py`'s `main()`. |
| `plot_results.py` | Plots `phase4_llm_scale_results.json` into `plots/`. Needs matplotlib. |
| `why_fp4_loses.py` | Separates representation from optimization cost: trains in one precision and evaluates the weights in both, then sweeps a noise floor into the targets. |
| `rht_reference_check.py` | What RHT should gain, from a pure-PyTorch MXFP4 quantizer that shares no code with the kernels. |

`train_comparison.py` is configured through the environment:
`MXFP4_TRAIN_SIZES` (for example `7B,70B`), `MXFP4_TRAIN_MODES` (`bf16`,
`blackwell_nearest`, `blackwell_stochastic`, `blackwell_rht_stochastic`),
`MXFP4_TRAIN_STEPS` (default 1000) and `MXFP4_TRAIN_HEAVY=1` for inputs with
per-channel outliers.

## Step and layer profiling

| Script | What it does |
|---|---|
| `profile_full_training_step.py` | The block benchmark behind the FFN-block tables: forward, backward and optimizer of one FFN block at the four shapes, for BF16, FP4 with software quantization and FP4 native. |
| `profile_layer_breakdown.py` | Times each component of an `MXFP4Linear` forward and backward on its own and against the composed whole, with CUDA events and with the host clock, and samples the SM clock. `--size`, `--tokens`, `--iters`. |
| `profile_training_step.py` | An older per-component breakdown of the same block. |
| `compare_software_vs_native_fp4.py` | Software against native (hardware `cvt`) quantization: a microbenchmark, a 7B-shaped training step, and the fused LayerNorm + quantize kernel. The March sections of `BENCHMARKS.md`. |

`profile_full_training_step.py` is configured through the environment:
`MXFP4_PROFILE_TOKENS` (default 65536), `MXFP4_PROFILE_ITERS` (50),
`MXFP4_PROFILE_WARMUP` (10), `MXFP4_PROFILE_INPUT_GRAD=0` to feed the block an
input without a gradient, and `MXFP4_PROFILE_GELU_MLP=0` to build it without
the fused GELU. `MXFP4_GRADW_MIN_PARAMS` sets the engine's floor for the FP4
grad-weight path.

## Quantizer kernels

| Script | What it does |
|---|---|
| `profile_quantization.py` | Times the single-output native quantizer against HBM bandwidth. It does not exercise the dual-output quantizer that training uses. |
| `profile_kernel_breakdown.py` | Times the quantization modes against each other. |
| `bench_dual_quantization.py` | The dual-output quantizer at the shapes of an 808M model, one environment setting per fresh process (`MXFP4_DUAL_KERNEL`, `MXFP4_SR_IMPL`, `MXFP4_GELU` and the v3 switches). `--output`, `--steps`, `--repeats`, `--large`. |
| `profile_dual_quantization.py` | One warmed dual-output launch inside a CUDA-profiler capture range, for Nsight Compute. `--rows`, `--cols`, `--mode`, `--capture`, `--output`. |
| `collect_quantization_diagnostics.py` | Collects PTX, SASS and resource summaries of the v3 dual-output kernel, and Nsight Compute counter reports. `--code-only` needs no GPU. |
| `bench_quantize_mlp.cu` | Standalone same-process A/B of the single-output quantizer's load widths (v5, v6, v7), with its own empirical copy ceiling. |

```bash
# plain -arch=sm_120a drops the arch suffix on CUDA 13 and fails on the FP4 cvt
nvcc -O3 --use_fast_math -std=c++17 -DCUDA_PTX_FP4FP6_CVT_ENABLED \
     -gencode=arch=compute_120a,code=sm_120a \
     scripts/bench_quantize_mlp.cu -o bench_mlp && ./bench_mlp
# B200: -gencode=arch=compute_100a,code=sm_100a
```

## GEMM

| Script | What it does |
|---|---|
| `bench_fp4_gemm_configs.cu` | Standalone A/B of FP4 GEMM configurations on random operands at the shapes of one width-8192 layer, sampling the SM clock while it times. Data-center Blackwell only. `BENCH_SECONDS`, `BENCH_HIDDEN`, `BENCH_TOKENS`, `BENCH_ONLY` and `BENCH_SHAPE` configure it. |
| `bench_gemm_8bit.py` | One layer's GEMMs (fused Q/K/V, O, fc1, fc2; forward, grad-input, grad-weight) in BF16, this engine's MXFP4, and FP8 per tensor, FP8 per row and MXFP8 (`torch._scaled_mm`), each sustained for `--seconds`, with time, watts and joules per call from NVML. The 8-bit operands are scaled into E4M3's range as their quantizers would scale them; `--fp8-operands raw` reproduces the unscaled cast an earlier measurement used. `--hidden`, `--tokens`, `--precisions`, `--output`. |
| `probe_kernel_overlap.cu` | Checks whether a kernel on a second CUDA stream runs while another kernel still has CTAs waiting to launch. |

```bash
nvcc -O3 -std=c++17 --use_fast_math --expt-relaxed-constexpr \
     -I external/cutlass/include \
     -gencode=arch=compute_100a,code=sm_100a \
     -DCUTLASS_ARCH_MMA_SM100_SUPPORTED=1 -DCUTE_ARCH_TCGEN05_TMEM_ENABLED=1 \
     scripts/bench_fp4_gemm_configs.cu -o bench_gemm && BENCH_SECONDS=2 ./bench_gemm

nvcc -O2 -std=c++17 scripts/probe_kernel_overlap.cu -o probe_overlap && ./probe_overlap
```
