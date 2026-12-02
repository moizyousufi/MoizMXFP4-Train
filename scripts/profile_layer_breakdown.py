#!/usr/bin/env python3
# Copyright (c) 2026 Moiz Yousufi
# SPDX-License-Identifier: Apache-2.0

"""
Where does an MXFP4Linear step actually spend its time?

Two measurements currently disagree by ~2x and this exists to resolve that:
`scripts/bench_fp4_gemm_configs.cu` times a single 70B forward-shape FP4 GEMM at
~7.5 ms, while `profile_full_training_step.py` reports the entire forward — two
such GEMMs plus quantization — at ~8 ms. Both cannot be right, and until one is
discredited neither can say where step time goes, which is what decides whether
further optimization targets the GEMM or everything else.

This times each component of a real MXFP4Linear forward/backward in isolation
against the composed whole, so the parts either add up or they do not.

It also times every component two ways:

  events  CUDA events around the op, no host sync — what profile_full_training_step
          does.
  wall    cudaDeviceSynchronize() then host clock — the conservative measure.

If those disagree for the same op, the event-based profile is mis-measuring and
its component breakdown cannot be trusted.

    python scripts/profile_layer_breakdown.py            # 70B shapes
    python scripts/profile_layer_breakdown.py --size 13B
    python scripts/profile_layer_breakdown.py --tokens 16384   # smaller footprint
"""

import argparse
import ctypes
import sys
import threading
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "python"))

from mxfp4_llm.nn.linear import MXFP4Linear                      # noqa: E402
from mxfp4_llm.backends.blackwell import (                       # noqa: E402
    quantize_dual_output, quantize_native, matmul_native_gelu_fp4_out,
    _load_cuda_kernels,
)

SIZES = {
    "7B":  (4096, 11008),
    "13B": (5120, 13824),
    "30B": (6656, 17920),
    "70B": (8192, 28672),
}


def time_events(fn, iters=20, warmup=5):
    """CUDA events, no host sync between iterations — profile_full_training_step's method."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(iters):
        fn()
    b.record()
    torch.cuda.synchronize()
    return a.elapsed_time(b) / iters


def time_wall(fn, iters=20, warmup=5):
    """Host clock with a full device sync around the batch."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters * 1e3


class _Nvml:
    """SM clock and power over NVML, via ctypes so there is no new dependency.

    Sampling has to happen *while* the timed loop runs. Reading the clock after
    the closing sync returns the idle clock -- a laptop 5090 reads 180 MHz within
    milliseconds of going idle -- which says nothing about the clock the work
    actually ran at. nvidia-smi is too slow to poll (a subprocess spawn per
    sample); NVML through ctypes is ~1.4 us, so a background thread can sample
    every millisecond without perturbing the measurement.
    """

    NVML_CLOCK_SM = 1

    def __init__(self):
        self.ok = False
        self.lib = None
        for name in ("libnvidia-ml.so.1", "libnvidia-ml.so"):
            try:
                self.lib = ctypes.CDLL(name)
                break
            except OSError:
                continue
        if self.lib is None:
            return
        try:
            if self.lib.nvmlInit_v2() != 0:
                return
            self.h = ctypes.c_void_p()
            if self.lib.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(self.h)) != 0:
                return
            self.ok = True
        except Exception:
            self.ok = False

    def _u32(self, fn, *extra):
        v = ctypes.c_uint()
        if fn(self.h, *extra, ctypes.byref(v)) != 0:
            return 0
        return v.value

    def sm_mhz(self):
        return self._u32(self.lib.nvmlDeviceGetClockInfo, self.NVML_CLOCK_SM)

    def watts(self):
        return self._u32(self.lib.nvmlDeviceGetPowerUsage) / 1000.0


NVML = _Nvml()


class Sampler(threading.Thread):
    """Polls clock/power in the background for the duration of a timed loop."""

    def __init__(self):
        super().__init__(daemon=True)
        self.done = threading.Event()
        self.clk = []
        self.pw = []

    def run(self):
        if not NVML.ok:
            return
        while not self.done.is_set():
            self.clk.append(NVML.sm_mhz())
            self.pw.append(NVML.watts())
            time.sleep(0.001)

    # Mean and max both matter. Max says what the part can reach; mean says what
    # this loop actually ran at. A loop too short to finish ramping shows a mean
    # far below its max, and every timing taken inside it is correspondingly
    # pessimistic -- which is a candidate explanation for two tools disagreeing
    # on the same kernel.
    def stats(self):
        if not self.clk:
            return (0, 0, 0.0)
        return (sum(self.clk) // len(self.clk), max(self.clk),
                max(self.pw) if self.pw else 0.0)


def copy_ceiling(dev, nbytes=1 << 30):
    """Empirical read+write bandwidth ceiling for whichever GPU is running.

    Hardcoding a per-GPU constant is what makes a bandwidth percentage wrong on
    the other part -- B200 tops out near 6205 GB/s and an RTX 5090 laptop near
    767, so a number calibrated on one says nothing on the other.
    scripts/bench_quantize_mlp.cu measures its own ceiling for the same reason.
    """
    a = torch.empty(nbytes // 2, device=dev, dtype=torch.bfloat16)
    b = torch.empty_like(a)
    ms = time_wall(lambda: b.copy_(a), iters=10, warmup=3)
    del a, b
    torch.cuda.empty_cache()
    return (2.0 * nbytes) / (ms * 1e-3) / 1e9


def row(label, fn, tflop=None):
    e = time_events(fn)
    smp = Sampler()
    smp.start()
    w = time_wall(fn)
    smp.done.set()
    smp.join(timeout=1.0)
    mean_mhz, max_mhz, watts = smp.stats()
    flops = f"{tflop / (w * 1e-3):>9.0f}" if tflop else " " * 9
    clk = f"{mean_mhz:>5}/{max_mhz:<5} {watts:>6.0f}" if mean_mhz else " " * 18
    # A gap between the two means the event pair is not bracketing the real work.
    flag = "  <-- events/wall disagree" if abs(e - w) / max(w, 1e-9) > 0.10 else ""
    print(f"  {label:<44} {e:8.3f} {w:8.3f} {flops} {clk}{flag}")
    return w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", default="70B", choices=list(SIZES))
    ap.add_argument("--tokens", type=int, default=65536)
    ap.add_argument("--iters", type=int, default=20)
    args = ap.parse_args()

    if not torch.cuda.is_available():
        print("CUDA required")
        return 1
    dev = torch.device("cuda")
    H, FFN = SIZES[args.size]
    M = args.tokens
    k = _load_cuda_kernels()

    print(f"Device: {torch.cuda.get_device_name(0)}")
    print(f"{args.size}: hidden={H} ffn={FFN} tokens={M}\n")
    print(f"  {'component':<44} {'events':>8} {'wall':>8} {'TFLOPS':>9} "
          f"{'MHz mean/max':>11} {'watts':>6}")
    print("  " + "-" * 94)

    torch.manual_seed(0)
    fc1 = MXFP4Linear(H, FFN, bias=False, round_mode="stochastic", device=dev)
    fc2 = MXFP4Linear(FFN, H, bias=False, round_mode="stochastic", device=dev)
    fc1.sync_weights(); fc2.sync_weights()
    x = torch.randn(M, H, device=dev, dtype=torch.bfloat16)

    # --- forward, decomposed -------------------------------------------------
    gemm1 = 2.0 * M * H * FFN / 1e12          # fc1: [M,H] @ [H,FFN]
    gemm2 = 2.0 * M * FFN * H / 1e12          # fc2: [M,FFN] @ [FFN,H]

    qa, sa, qb, sb = quantize_dual_output(x, stoch_A=False, stoch_B=False)
    t_q1 = row("quantize_dual_output(input) [M,H]",
               lambda: quantize_dual_output(x, stoch_A=False, stoch_B=False))
    t_g1 = row("fp4_gemm fc1  [M,H]x[FFN,H]",
               lambda: k.fp4_gemm(qa, fc1._weight_fp4_packed, sa,
                                  fc1._weight_fp4_scales, M, H, FFN), gemm1)

    h = torch.randn(M, FFN, device=dev, dtype=torch.bfloat16)
    ha, hsa, hb, hsb = quantize_dual_output(h, stoch_A=False, stoch_B=False)
    t_q2 = row("quantize_dual_output(hidden) [M,FFN]",
               lambda: quantize_dual_output(h, stoch_A=False, stoch_B=False))
    t_g2 = row("fp4_gemm fc2  [M,FFN]x[H,FFN]",
               lambda: k.fp4_gemm(ha, fc2._weight_fp4_packed, hsa,
                                  fc2._weight_fp4_scales, M, FFN, H), gemm2)

    # The binding allocates its BF16 output inside every fp4_gemm call, which the
    # standalone bench in scripts/bench_fp4_gemm_configs.cu never does -- it
    # allocates C once with cudaMalloc and reuses it for every iteration. At 70B
    # that output is M*FFN*2 = 3.76 GB. If the caching allocator cannot hand back
    # a block that size for free while the rest of the layer is resident, the cost
    # lands inside the GEMM timing above and makes the same config look slower
    # in-situ than on the bench. Time it alone to find out.
    print("  " + "-" * 94)
    gb1 = M * FFN * 2 / 1e9
    gb2 = M * H * 2 / 1e9
    t_a1 = row(f"torch.empty [M,FFN] bf16 = {gb1:.2f} GB  (fc1 out)",
               lambda: torch.empty(M, FFN, device=dev, dtype=torch.bfloat16))
    t_a2 = row(f"torch.empty [M,H] bf16 = {gb2:.2f} GB  (fc2 out)",
               lambda: torch.empty(M, H, device=dev, dtype=torch.bfloat16))

    # quantize_dual_output makes two passes over the same data: a row-major one,
    # and a transposed one whose stores land in 32-byte runs scattered one per
    # column. Against B200's 6205 GB/s empirical copy ceiling the fused kernel
    # runs at ~24%, so there is real headroom -- but which pass to fix depends on
    # which one is responsible, and that has never been measured.
    #
    # quantize_native on the same tensor is the row-major pass alone. Near 2x
    # means both passes cost the same and the transpose is about as good as a
    # second pass gets, so the only win is not doing it. Well above 2x means the
    # transposed pass is bad on its own terms and worth fixing directly.
    print("  " + "-" * 94)
    t_n2 = row("quantize_native(hidden) [M,FFN]  row-major only",
               lambda: quantize_native(h, round_mode="nearest",
                                       scale_cols=FFN // 32))

    # Even the row-major pass alone reaches only ~28% of ceiling on B200, so
    # whatever limits it is not the transpose. Prime suspect: the E8M0 scales.
    # One byte per 32-element block, written by one lane in four to a swizzled
    # offset. If those bytes do not coalesce, each costs a full 32-byte sector,
    # and the 58.7M scale bytes at 70B would move 1.88 GB instead of 0.06 GB --
    # which would dominate a kernel that otherwise moves 4.7 GB.
    #
    # scale_cols=0 writes scales flat and unswizzled instead. It is not usable
    # for the GEMM (only the dequantize path accepts it), but it isolates the
    # cost of the swizzled write from everything else the kernel does.
    t_flat = row("quantize_native(hidden)  flat scales, no swizzle",
                 lambda: quantize_native(h, round_mode="nearest", scale_cols=0))

    parts = t_q1 + t_g1 + t_q2 + t_g2
    print("  " + "-" * 94)
    t_fwd = row("FULL forward  fc2(gelu(fc1(x)))",
                lambda: fc2(F.gelu(fc1(x))))
    print(f"  {'sum of parts above':<44} {'':>8} {parts:8.3f}")
    gap = t_fwd - parts
    print(f"  {'unaccounted (full - parts)':<44} {'':>8} {gap:8.3f}"
          f"   {100 * gap / max(t_fwd, 1e-9):+.0f}%")

    # The fc1-shaped GEMM writes 3.76 GB of BF16 output against fc2's 1.07 GB for
    # the same FLOPs, and runs at 4053 TFLOPS against 5113 -- it is bound by its
    # output write, not by math. matmul_native_gelu_fp4_out exists and nothing in
    # the training path calls it: one CUTLASS launch doing quantize + GEMM + GELU
    # + FP4 output, so the 3.76 GB BF16 write becomes a 0.94 GB FP4 write and the
    # separate GELU and row-major quantize disappear entirely.
    #
    # Timed against the chain it would replace. It does not produce the col-major
    # orientation grad_weight needs, so this is an upper bound on the win rather
    # than a drop-in -- but it prices the idea before anyone builds the dual
    # epilogue that would make it usable.
    print("  " + "-" * 94)
    w1_bf16 = fc1.weight.detach().t().contiguous()      # [K=H, N=FFN]
    t_fused = row("matmul_native_gelu_fp4_out  (quant+GEMM+GELU+FP4 out)",
                  lambda: matmul_native_gelu_fp4_out(x, w1_bf16), gemm1)
    t_gelu = row("F.gelu(h) [M,FFN] BF16  (the kernel it removes)",
                 lambda: F.gelu(h))

    # GELU folded into the quantize kernel instead of into a CUTLASS epilogue.
    # The MLP does fc1 -> BF16 hidden -> GELU -> quantize, and the GELU launch
    # reads and writes the whole 3.76 GB hidden tensor for one elementwise op.
    # quantize_dual_output already reads it, so applying GELU between the load
    # and the quantize removes that launch entirely. Same trick
    # MXFP4FusedLNLinear uses for LayerNorm.
    t_gq = row("quantize_dual_output(h, gelu=True)  fused",
               lambda: quantize_dual_output(h, stoch_A=False, stoch_B=False, gelu=True))

    # ---- backward, decomposed ---------------------------------------------
    #
    # Backward is 59% of the step at 70B (37.43 ms against forward's 20.19) and
    # has never been broken down. It is structurally different from forward, not
    # just bigger: two GEMMs per layer instead of one, and its grad_output
    # quantize is stochastic rather than nearest, which is the correctness-
    # critical mode from the paper and the more expensive one.
    #
    #   grad_input  = grad_output @ weight    A=[batch, out]  B stored [in, out]
    #   grad_weight = grad_output.T @ input   A=[out, batch]  B stored [in, batch]
    #
    # grad_weight's reduction runs over batch, not a feature dim, which is why
    # both operands need the col-major quantization the dual-output kernel emits.
    print()
    print("  BACKWARD")
    print("  " + "-" * 94)

    go2 = torch.randn(M, H, device=dev, dtype=torch.bfloat16)      # fc2 grad_output
    go1 = torch.randn(M, FFN, device=dev, dtype=torch.bfloat16)    # fc1 grad_output

    t_bq2 = row("quantize_dual_output(grad_out fc2) [M,H] stoch",
                lambda: quantize_dual_output(go2, stoch_A=True, stoch_B=True))
    # Same tensor, nearest, to price stochastic rounding on the path that needs it.
    t_bq2n = row("  same, nearest (cost of stochastic rounding)",
                 lambda: quantize_dual_output(go2, stoch_A=False, stoch_B=False))

    pg2, sg2, pg2T, sg2T = quantize_dual_output(go2, stoch_A=True, stoch_B=True)
    t_bgi2 = row("fp4_gemm grad_input  fc2  [M,H]x[FFN,H]",
                 lambda: k.fp4_gemm(pg2, fc2._weight_fp4_packed_bwd, sg2,
                                    fc2._weight_fp4_scales_bwd, M, H, FFN), gemm2)
    t_bgw2 = row("fp4_gemm grad_weight fc2  [H,M]x[FFN,M]",
                 lambda: k.fp4_gemm(pg2T, hb, sg2T, hsb, H, M, FFN), gemm2)

    t_bq1 = row("quantize_dual_output(grad_out fc1) [M,FFN] stoch",
                lambda: quantize_dual_output(go1, stoch_A=True, stoch_B=True))
    pg1, sg1, pg1T, sg1T = quantize_dual_output(go1, stoch_A=True, stoch_B=True)
    t_bgi1 = row("fp4_gemm grad_input  fc1  [M,FFN]x[H,FFN]",
                 lambda: k.fp4_gemm(pg1, fc1._weight_fp4_packed_bwd, sg1,
                                    fc1._weight_fp4_scales_bwd, M, FFN, H), gemm1)
    t_bgw1 = row("fp4_gemm grad_weight fc1  [FFN,M]x[H,M]",
                 lambda: k.fp4_gemm(pg1T, qb, sg1T, sb, FFN, M, H), gemm1)

    bparts = t_bq2 + t_bgi2 + t_bgw2 + t_bq1 + t_bgi1 + t_bgw1
    print("  " + "-" * 94)

    xg = x.detach().clone().requires_grad_(True)
    out_g = fc2(F.gelu(fc1(xg)))
    gout = torch.randn_like(out_g)

    def full_bwd():
        fc1.weight.grad = None
        fc2.weight.grad = None
        out_g.backward(gout, retain_graph=True)

    t_bwd = row("FULL backward", full_bwd)
    print(f"  {'sum of parts above':<44} {'':>8} {bparts:8.3f}")
    bgap = t_bwd - bparts
    print(f"  {'unaccounted (full - parts)':<44} {'':>8} {bgap:8.3f}"
          f"   {100 * bgap / max(t_bwd, 1e-9):+.0f}%")

    bgemm = t_bgi2 + t_bgw2 + t_bgi1 + t_bgw1
    bquant = t_bq2 + t_bq1
    print()
    print(f"  GEMM share of backward: {100 * bgemm / max(t_bwd, 1e-9):.0f}%"
          f"   quantize share: {100 * bquant / max(t_bwd, 1e-9):.0f}%")
    print(f"  Backward is {t_bwd / max(t_fwd, 1e-9):.2f}x forward "
          f"({t_bwd:.2f} vs {t_fwd:.2f} ms).")
    if t_bq2n > 0:
        print(f"  Stochastic rounding costs {100 * (t_bq2 / t_bq2n - 1):.0f}% on the grad quantize "
              f"({t_bq2:.3f} vs {t_bq2n:.3f} ms)")
        print("  and is required for unbiased gradients, so it is a cost to know, not")
        print("  to remove. If it is large, a cheaper unbiased scheme is worth costing out.")
    print()

    print()
    print(f"  GEMM share of forward: {100 * (t_g1 + t_g2) / max(t_fwd, 1e-9):.0f}%"
          f"   quantize share: {100 * (t_q1 + t_q2) / max(t_fwd, 1e-9):.0f}%")
    print()
    print("  If the parts sum to more than the whole, the ops overlap or the")
    print("  isolated timings are pessimistic — either way the standalone GEMM")
    print("  bench is not measuring what the training path runs. If they sum to")
    print("  less, something in the layer is not accounted for here.")
    print()
    print("  The GEMM share is the number that decides the roadmap: further GEMM")
    print("  tuning is only worth it in proportion to that share.")
    print()
    if t_n2 > 0:
        gb_dual = (M * FFN * 2 + 2 * (M * FFN // 2) + 2 * (M * FFN // 32)) / 1e9
        gb_row = (M * FFN * 2 + (M * FFN // 2) + (M * FFN // 32)) / 1e9
        print(f"  Dual-output quantize is {t_q2 / t_n2:.2f}x the row-major pass alone "
              f"({t_q2:.3f} vs {t_n2:.3f} ms).")
        ceil_gbs = copy_ceiling(dev)
        d_gbs, r_gbs = gb_dual / (t_q2 * 1e-3), gb_row / (t_n2 * 1e-3)
        print(f"  Bandwidth: dual {d_gbs:.0f} GB/s ({100 * d_gbs / ceil_gbs:.0f}% of ceiling), "
              f"row-major {r_gbs:.0f} GB/s ({100 * r_gbs / ceil_gbs:.0f}%),")
        print(f"  against a measured copy ceiling of {ceil_gbs:.0f} GB/s on this GPU.")
        floor = gb_dual / gb_row
        over = 100.0 * ((t_q2 / t_n2) / floor - 1.0)
        print(f"  Traffic floor for that ratio is {floor:.2f}x (reads once, writes twice), so")
        print(f"  the transposed pass carries {over:.0f}% overhead above what it must cost.")
        print()
        print(f"  The row-major pass alone runs at {100 * r_gbs / ceil_gbs:.0f}% of ceiling. Whatever is missing")
        print("  there is not the transpose, and limits both passes equally.")
        if t_flat > 0:
            gb_flat = gb_row
            f_gbs = gb_flat / (t_flat * 1e-3)
            print(f"  Flat unswizzled scales run at {f_gbs:.0f} GB/s ({100 * f_gbs / ceil_gbs:.0f}% of ceiling) vs")
            print(f"  {r_gbs:.0f} GB/s swizzled: the swizzled scale write costs {100 * (t_n2 / t_flat - 1):.0f}%.")
            print("  If that number is large, one scattered byte per 32-element block is the")
            print("  bottleneck, and staging scales in shared memory to write them coalesced")
            print("  is the fix -- it lifts every quantize path at once. If it is small, the")
            print("  limit is memory-level parallelism and the ILP treatment applies instead.")
        print()

    if t_gq > 0:
        unfused = t_gelu + t_q2
        print(f"  Fused GELU+quantize: {t_gq:.3f} ms against {unfused:.3f} ms unfused")
        print(f"  (GELU {t_gelu:.3f} + dual quantize {t_q2:.3f}) -- saves {unfused - t_gq:.3f} ms, "
              f"{100 * (unfused - t_gq) / max(unfused, 1e-9):.0f}%.")
        print(f"  That is {100 * (unfused - t_gq) / max(t_fwd, 1e-9):.1f}% of forward.")
        print("  It is also slightly more accurate: the unfused path rounds to BF16")
        print("  between GELU and quantize, the fused one does not.")
        print()

    if t_fused > 0:
        chain = t_q1 + t_g1 + t_gelu + t_n2
        print(f"  Fused fc1 path: {t_fused:.3f} ms against {chain:.3f} ms for the chain it")
        print(f"  replaces (quantize {t_q1:.3f} + GEMM {t_g1:.3f} + GELU {t_gelu:.3f} + "
              f"row-major quantize {t_n2:.3f}).")
        if t_fused < chain:
            print(f"  That is {chain - t_fused:.3f} ms of a {t_fwd:.2f} ms forward, "
                  f"{100 * (chain - t_fused) / t_fwd:.0f}%.")
        else:
            print(f"  No win: the fused kernel is {t_fused - chain:.3f} ms slower.")
        print("  Upper bound, not a drop-in: grad_weight still needs the col-major")
        print("  orientation, which this epilogue does not emit. Subtract a col-major")
        print("  quantize pass before believing the number.")
        print()

    print("  MHz mean/max and watts are sampled *during* each row's timing loop, the")
    print("  same way scripts/bench_fp4_gemm_configs.cu now samples them. If the GEMM")
    print("  rows here run at a lower mean clock than the bench reaches on the same")
    print("  config and shape, the ~1.24x gap between the two tools is power state, not")
    print("  code, and no amount of GEMM tuning closes it. A mean well below the max")
    print("  means the loop is too short to finish ramping and its timing is pessimistic.")
    print()
    alloc = t_a1 + t_a2
    print(f"  Output allocation is {alloc:.3f} ms of the {t_g1 + t_g2:.3f} ms spent in the two")
    print(f"  GEMMs ({100 * alloc / max(t_g1 + t_g2, 1e-9):.0f}%). That cost is inside the GEMM rows above and is not")
    print("  math: it is the binding calling torch::empty per call. If it is large,")
    print("  the standalone bench's numbers are reachable and an output-reuse path")
    print("  claims the difference.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
