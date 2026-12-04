# Stochastic rounding

Why the engine rounds gradients stochastically, where it does and does not,
how the rounding is implemented, and what has been measured about it.

## What it is

An FP4 element (E2M1) has eight magnitudes: 0, 0.5, 1, 1.5, 2, 3, 4 and 6,
times a per-block power-of-two scale. Every value has to land on one of them.

- **Round to nearest** always picks the closer magnitude. It has the smallest
  error per element, but the error is the same every time: 1.3 becomes 1.5 on
  every step, so the expected result is 1.5, not 1.3.
- **Stochastic rounding** picks one of the two neighbouring magnitudes at
  random, with the probability of rounding up equal to how far the value sits
  between them. 1.3 becomes 1.5 with probability 0.6 and 1.0 with probability
  0.4, so the expected result is 0.6 × 1.5 + 0.4 × 1.0 = 1.3.

Stochastic rounding does not make a single result more accurate. Its error per
element is larger than round-to-nearest's. What it removes is the bias: averaged
over many draws, the rounded value equals the input. For gradients that is the
property that matters, because training sums many small updates, and an error
that repeats in every step accumulates where random noise averages out.

## Where the engine uses it

| Tensor | Rounding | Why |
|---|---|---|
| Activations in the forward pass | nearest | Lowest error; noise here has no unbiasedness benefit |
| Cached FP4 weights (`sync_weights()`) | nearest | The same |
| `grad_output` in the backward pass, in both orientations | stochastic | Unbiased `grad_input` and `grad_weight` |

- A layer's `round_mode` (default `"stochastic"`) selects the rounding of
  `grad_output` only. `MXFP4Linear` hard-codes `nearest` for its activations
  and weight caches whatever `round_mode` says.
- The two orientations of `grad_output` (row-major for `grad_input`, col-major
  for `grad_weight`) are rounded independently, from one read of the tensor
  (`quantize_dual_output`).

## How it is implemented

Two generations of kernels round stochastically, and only the newer one is
unbiased at every magnitude.

**The dual-output quantizer, v4** (`quantize_dual_output_v4.cu`, the default)
rounds between the two true E2M1 neighbours of each scaled value:

- **On B200 and B300** (`sm_100a`, `sm_103a`) it uses the hardware instruction
  `cvt.rs.satfinite.e2m1x4.f32`, with 32 random bits per four elements. The
  nibble order of that instruction is calibrated once at run time; if the
  calibration fails, v4 falls back to the software rounding.
- **On consumer Blackwell** (`sm_120a`), or with `MXFP4_SR_IMPL=sw`, it rounds
  in software in the E2M1 code domain: `floor(c(a) + U)`, where
  `c(a) = min(2a, a + 2, a/2 + 4)` maps a scaled magnitude to its code and `U`
  is uniform in [0, 1).
- **Random numbers** come from the default CUDA generator's Philox state, read
  in the kernel. The noise follows `torch.cuda.manual_seed`, and a CUDA-graph
  replay draws new noise each time.

v4 handles calls whose shape is whole tiles and that do not use RHT: both
dimensions a multiple of 128 for plain tensors, rows a multiple of 64 and
columns a multiple of 128 for the fused-GELU modes. Other calls run v3.

**The older kernels** are v3 of the dual-output quantizer
(`quantize_dual_output.cu`) and the single-output native quantizer
(`quantize_native_fp4.cu`). They add a fixed ±0.25 of noise in scaled units and
then round to nearest. E2M1's spacing is 0.5 below 2, but 1 between 2 and 4 and
2 between 4 and 6, so that noise is too narrow above 2:

- between 2 and 4 the result keeps a bias of about ±0.2;
- between 4 and 6 it is identical to round-to-nearest.

Mean of the rounded value over 400 seeds (RTX 5090 Laptop GPU, 2026-12-03;
every 32-element block holds one 6.0, which pins the block scale at 1):

| Value | Nearest | Single-output quantizer, stochastic | Dual-output quantizer (v4), stochastic |
|---:|---:|---:|---:|
| 0.3008 | 0.5 | 0.3009 | 0.3008 |
| 1.2969 | 1.5 | 1.2970 | 1.2969 |
| 1.8984 | 2.0 | 1.8985 | 1.8984 |
| 2.2969 | 2.0 | 2.0939 | 2.2967 |
| 2.7031 | 3.0 | 2.9063 | 2.7030 |
| 3.5938 | 4.0 | 3.6876 | 3.5938 |
| 4.5938 | 4.0 | 4.0000 | 4.5934 |
| 5.4062 | 6.0 | 6.0000 | 5.4061 |

Scaled magnitudes of 2 and above are the largest elements of each block: 15-30%
of gradient elements.

The same thing on a Gaussian tensor (256×256, same GPU and date): the distance
of the mean of N quantizations from the input, as a share of the input's mean
magnitude.

| Rounding | N = 1 | N = 50 | N = 800 |
|---|---:|---:|---:|
| Nearest | 11.4% | 11.4% | 11.4% |
| Single-output quantizer, stochastic | 13.8% | 4.1% | 3.2% |
| Dual-output quantizer (v4), stochastic | 15.3% | 2.0% | 0.5% |

One stochastic sample is further from the input than round-to-nearest. The
unbiased kernel's mean keeps closing in as 1/√N; the older kernel's stops at
its bias.

**The software kernels** (`quantize_stochastic_optimized.cu`,
`stochastic_round.cu`) run when the native path does not: `quantize()` with
`use_native=False` or without the pre-built extension, and every
`dither_scale` call. Since 2026-12-03 they round between the two true E2M1
neighbours with `float_to_fp4_e2m1_stochastic` (`csrc/common/mxfp4_format.h`),
like v4, with a uniform number per element. Before that they rounded to the
nearest integers and then encoded with a function that wrote 4 and 5 as 6:
unbiased below 4, but the mean of q(4.41) was 6.0 (block scale 1; the record
is in `TRAINING_PERFORMANCE.md`, Part 3). The training layers reach them only
in an install without the pre-built extension (`blackwell.py` warns at
import), and then only in their single-output branch; `quantize_dual_output`
never uses them.

What this means in practice:

- **`MXFP4Linear` and the layers built on it** quantize `grad_output` with the
  dual-output quantizer, so at whole-tile shapes their gradients are rounded
  by v4.
- **The stateless functions** (`mxfp4_linear()`, `matmul_native()`) use the
  single-output quantizer. Their stochastic rounding carries the bias above.
- `MXFP4_DUAL_KERNEL=v3` puts the biased rounding back in the layers, for
  reproducing results recorded before 2026-09-24.

## What it costs

Speed, measured on the `grad_output` quantize:

| Kernel, GPU | Nearest | Stochastic | Extra |
|---|---:|---:|---:|
| v4, hardware rounding, B200, 8192×2048 | 0.0125 ms | 0.0145 ms | 16% |
| v4, software rounding, RTX 5090 Laptop, 8192×2048 | 0.0172 ms | 0.0389 ms | 126% |
| v3, B200, 65536×8192 | 1.060 ms | 1.428 ms | 35% |

Accuracy per tensor: SQNR is a mean-squared-error metric, so it is lower for
stochastic rounding than for nearest by design. `scripts/accuracy_report.py`
reports both.

## What it buys

Unbiased gradient estimates are the central requirement of the recipe this
engine follows (Tseng, Yu & Park, 2025). What this project has measured about
the difference it makes is limited:

- **On the engine's own harness** (a fixed FFN teacher fit, 1000 steps),
  stochastic and nearest rounding of the gradients end within 0.5% of each
  other at all four sizes. That task's error floor is set by the forward pass,
  which rounds to nearest in both arms, so it is not sensitive to how the
  gradients are rounded ([`TRAINING_PERFORMANCE.md`](TRAINING_PERFORMANCE.md),
  "Convergence baseline").
- **Replacing v3's biased rounding with v4's** moved the loss of a 114M
  language model over 10k steps within noise.
- **Stochastic against nearest gradients on a language model** has not been
  compared here. Every whole-model accuracy figure in the
  [README](../README.md#results) used stochastic rounding of the gradients.

## Tests

- `tests/test_dual_output_v4.py`:
  - `test_stochastic_unbiased_per_value`: the mean over 512 seeds equals the
    input at ten values across the range, in both orientations, within six
    standard errors.
  - `test_stochastic_is_neighbour_rounding`: every rounded code is one of the
    value's two E2M1 neighbours.
  - `test_stochastic_decisions_are_independent`: neighbouring elements, and the
    same element in the two orientations, round independently.
  - `test_generator_stream_follows_cuda_seed` and
    `test_cuda_graph_replays_draw_new_noise`: the random stream.
- `tests/test_fp4_gradw_path.py::test_stochastic_dual_output_unbiased`: the
  signed error of the dual-output quantizer averages to zero. It cannot see
  v3's bias, which is odd in the value and cancels over a symmetric input.
- `tests/test_stochastic_unbiased.py`: gradients of the stateless
  `mxfp4_linear()` against BF16. On an RTX 5090 Laptop GPU (2026-12-03) one
  sample is 13-15% from the BF16 gradient, and the mean of 50 samples is 6%,
  under the test's 20% bound. This path uses the single-output quantizer, so
  its mean stops at that kernel's bias (the tables above).

- `tests/test_e2m1_codec.py::test_software_stochastic_rounding_is_unbiased`:
  the five software paths (single-pass, two-step, fused, and both
  `dither_scale` kernels) stay on the value's two E2M1 neighbours and average
  to the input at nine values from 0.2 to 5.9, within five standard errors.

On B200 and B300 the suite runs the v4 tests with both the hardware and the
software rounding.

## References

- A. Tseng, T. Yu, Y. Park. *Training LLMs with MXFP4.* AISTATS 2025.
  [arXiv:2502.20586](https://arxiv.org/abs/2502.20586).
- S. Gupta, A. Agrawal, K. Gopalakrishnan, P. Narayanan. *Deep Learning with
  Limited Numerical Precision.* ICML 2015.
  [arXiv:1502.02551](https://arxiv.org/abs/1502.02551).
