#!/usr/bin/env python3
# Copyright (c) 2026 Moiz Yousufi
# SPDX-License-Identifier: Apache-2.0
"""One transformer layer's GEMMs in BF16, MXFP4 (this engine) and the 8-bit formats.

Every linear of a layer (fused Q/K/V, O, fc1, fc2) x (forward, grad_input,
grad_weight) x precision, each run back to back for --seconds, with time and
energy per call:

  bf16   torch.mm (cuBLAS), what autograd runs for nn.functional.linear
  fp4    this engine's FP4 GEMM, on operands quantized by quantize_dual_output
         in the orientations MXFP4Linear uses
  fp8t   torch._scaled_mm, E4M3, one scale per tensor
  fp8r   torch._scaled_mm, E4M3, one scale per row
  mxfp8  torch._scaled_mm, E4M3 with E8M0 scales per 32-element block

GEMMs only: every operand is quantized before the timing starts.

Operands matter on a power-limited GPU. A B200 running dense GEMMs sits at its
power limit and lowers its clock to stay there, and the power a GEMM draws
depends on its data: zeros and repeated values switch fewer bits. So every
operand here is what training would feed the GEMM. The 8-bit payloads are
scaled into E4M3's range per tensor, per row or per 32-element block, as the
formats' quantizers do (--fp8-operands scaled, the default). Casting
unscaled tensors instead (--fp8-operands raw) turns ~1e-3 gradients mostly
into zeros and weights into a few subnormal values, and makes the backward
GEMMs read ~11% faster than the forward at equal FLOPs on B200. That is what
an earlier version of this measurement did.

Energy comes from NVML's cumulative counter (refreshed about every 100 ms,
hence --seconds >= 2), time from host timing of synchronized chunks.

    python scripts/bench_gemm_8bit.py --hidden 8192 --tokens 16384 --output gemm_h8192.json
"""

import argparse
import ctypes
import json
import math
import statistics
import time
from pathlib import Path
from typing import Dict, Optional

import torch

DEV = "cuda"
BF16 = torch.bfloat16
E4M3 = torch.float8_e4m3fn
E4M3_MAX = 448.0


class Nvml:
    """The NVML readings this benchmark needs, through ctypes. Fields read as
    None where NVML or a query is unavailable."""

    _POLICIES = {"power": 0, "thermal": 1}

    class _Violation(ctypes.Structure):
        _fields_ = [("referenceTime", ctypes.c_ulonglong), ("violationTime", ctypes.c_ulonglong)]

    def __init__(self, index: int = 0):
        self.ok, self._lib, self._h = False, None, ctypes.c_void_p()
        for name in ("libnvidia-ml.so.1", "libnvidia-ml.so"):
            try:
                self._lib = ctypes.CDLL(name)
                break
            except OSError:
                continue
        try:
            self.ok = (self._lib is not None and self._lib.nvmlInit_v2() == 0
                       and self._lib.nvmlDeviceGetHandleByIndex_v2(
                           ctypes.c_uint(index), ctypes.byref(self._h)) == 0)
        except Exception:
            self.ok = False

    def _uint(self, fn: str, *args) -> Optional[int]:
        if not self.ok:
            return None
        v = ctypes.c_uint()
        try:
            return v.value if getattr(self._lib, fn)(self._h, *args, ctypes.byref(v)) == 0 else None
        except Exception:
            return None

    def sm_mhz(self) -> Optional[int]:
        return self._uint("nvmlDeviceGetClockInfo", ctypes.c_int(1))

    def temperature_c(self) -> Optional[int]:
        return self._uint("nvmlDeviceGetTemperature", ctypes.c_int(0))

    def joules(self) -> Optional[float]:
        if not self.ok:
            return None
        v = ctypes.c_ulonglong()
        try:
            ok = self._lib.nvmlDeviceGetTotalEnergyConsumption(self._h, ctypes.byref(v)) == 0
        except Exception:
            return None
        return v.value / 1000.0 if ok else None

    def throttle_seconds(self) -> Dict[str, Optional[float]]:
        out = {}
        for name, policy in self._POLICIES.items():
            val = None
            if self.ok:
                v = self._Violation()
                try:
                    if self._lib.nvmlDeviceGetViolationStatus(
                            self._h, ctypes.c_int(policy), ctypes.byref(v)) == 0:
                        val = v.violationTime / 1e9
                except Exception:
                    pass
            out[name] = val
        return out


class Runner:
    """Runs a zero-argument GPU callable back to back and meters it."""

    def __init__(self, seconds: float, settle: float, idle: float):
        self.nvml = Nvml(torch.cuda.current_device())
        self.seconds, self.settle, self.idle = seconds, settle, idle

    @staticmethod
    def _calls_per_chunk(fn, target_ms: float = 25.0) -> int:
        for _ in range(3):
            fn()
        torch.cuda.synchronize()
        t0, n = time.perf_counter(), 0
        while time.perf_counter() - t0 < 0.05 or n < 2:
            fn()
            torch.cuda.synchronize()
            n += 1
        per_call = (time.perf_counter() - t0) / n * 1000
        return max(1, int(round(target_ms / max(per_call, 1e-3))))

    def measure(self, fn, flops: float) -> dict:
        """Chunks of ~25 ms are enqueued and synchronized, so the host never
        runs far ahead; energy is the least-squares slope of the counter over
        the steady part (after ``settle`` seconds)."""
        k = self._calls_per_chunk(fn)
        torch.cuda.synchronize()
        time.sleep(self.idle)                          # let the clock recover first
        thr0 = self.nvml.throttle_seconds()
        t_start, chunks = time.perf_counter(), []      # (t_end, ms_per_call, joules)
        while True:
            t0 = time.perf_counter()
            for _ in range(k):
                fn()
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            chunks.append((t1 - t_start, (t1 - t0) * 1000 / k, self.nvml.joules()))
            if t1 - t_start >= self.seconds:
                break
        thr1 = self.nvml.throttle_seconds()
        steady = [c for c in chunks if c[0] >= self.settle] or chunks
        ms = statistics.median(c[1] for c in steady)
        out = dict(ms=ms, pflops=flops / (ms * 1e-3) / 1e15, sm_mhz=self.nvml.sm_mhz(),
                   temperature_c=self.nvml.temperature_c())
        e = [(t, j) for t, _, j in steady if j is not None]
        if len(e) >= 2 and e[-1][0] > e[0][0]:
            n = len(e)
            mt, me = sum(t for t, _ in e) / n, sum(j for _, j in e) / n
            den = sum((t - mt) ** 2 for t, _ in e)
            if den > 0:
                watts = sum((t - mt) * (j - me) for t, j in e) / den
                out.update(watts=watts, joules=watts * ms / 1000,
                           tflop_per_joule=flops / (watts * ms / 1000) / 1e12)
        total = chunks[-1][0]
        for name in thr0:
            if thr0[name] is not None and thr1[name] is not None and total > 0:
                out[f"{name}_throttle"] = max(0.0, thr1[name] - thr0[name]) / total
        return out


def layer_linears(hidden: int, kv_ratio: int, ffn_mult: int):
    """(name, in_features, out_features) of one layer's GEMMs (GQA, GELU MLP)."""
    qkv = hidden + 2 * (hidden // kv_ratio)
    return [("qkv", hidden, qkv), ("o", hidden, hidden),
            ("fc1", hidden, ffn_mult * hidden), ("fc2", ffn_mult * hidden, hidden)]


def make_operands(tokens: int, n_in: int, n_out: int, seed: int):
    """Activations ~N(0, 1), weights at their initialization scale, gradients ~1e-3."""
    g = torch.Generator(device=DEV)
    g.manual_seed(seed)
    x = torch.randn(tokens, n_in, device=DEV, generator=g)
    grad = torch.randn(tokens, n_out, device=DEV, generator=g) * 1e-3
    bound = 1.0 / math.sqrt(n_in)
    w = (torch.rand(n_out, n_in, device=DEV, generator=g) * 2 - 1) * bound
    return x.to(BF16), w.to(BF16), grad.to(BF16)


def e4m3_payload(t: torch.Tensor, scaling: str) -> torch.Tensor:
    """``t`` [rows, K] as the E4M3 values a quantizer with this scaling stores:
    scaled so each tensor, row or 32-element block along K reaches E4M3's
    range (block scales are powers of two rounded up, as MXFP8's are). With
    ``raw``, the unscaled cast."""
    t = t.float()
    if scaling == "raw":
        return t.to(E4M3)
    if scaling == "tensor":
        return (t * (E4M3_MAX / t.abs().amax().clamp(min=1e-30))).to(E4M3)
    if scaling == "row":
        return (t * (E4M3_MAX / t.abs().amax(dim=1, keepdim=True).clamp(min=1e-30))).to(E4M3)
    rows, k = t.shape
    b = t.view(rows, k // 32, 32)
    scale = torch.exp2(torch.ceil(torch.log2(
        b.abs().amax(dim=2, keepdim=True).clamp(min=1e-30) / E4M3_MAX)))
    return (b / scale).view(rows, k).to(E4M3)


def gemm_cases(tokens, n_in, n_out, x, w, grad, precisions, fp8_operands):
    """name -> (callable, flops)."""
    flops = 2.0 * tokens * n_in * n_out
    cases = {}
    if "bf16" in precisions:
        wt, gt = w.t(), grad.t()
        cases["fwd/bf16"] = lambda: torch.mm(x, wt)
        cases["grad_input/bf16"] = lambda: torch.mm(grad, w)
        cases["grad_weight/bf16"] = lambda: torch.mm(gt, x)
    if "fp4" in precisions:
        from mxfp4_llm.backends.blackwell import _load_cuda_kernels, quantize_dual_output
        kern = _load_cuda_kernels()
        xa, sxa, xb, sxb = quantize_dual_output(x, stoch_A=False, stoch_B=False)
        wa, swa, wb, swb = quantize_dual_output(w, stoch_A=False, stoch_B=False)
        ga, sga, gb, sgb = quantize_dual_output(grad, stoch_A=True, stoch_B=True)
        cases["fwd/fp4"] = lambda: kern.fp4_gemm(xa, wa, sxa, swa, tokens, n_in, n_out)
        cases["grad_input/fp4"] = lambda: kern.fp4_gemm(ga, wb, sga, swb, tokens, n_out, n_in)
        cases["grad_weight/fp4"] = lambda: kern.fp4_gemm(gb, xb, sgb, sxb, n_out, tokens, n_in)
    # A row-major [M, K]; B column-major [K, N], built from its rows [N, K].
    pairs = {"fwd": (x, w, tokens, n_in, n_out),                       # x @ w^T
             "grad_input": (grad, w.t(), tokens, n_out, n_in),        # grad @ w
             "grad_weight": (grad.t(), x.t(), n_out, tokens, n_in)}   # grad^T @ x
    scaling = {"fp8t": "tensor", "fp8r": "row", "mxfp8": "block32"}
    for prec in ("fp8t", "fp8r", "mxfp8"):
        if prec not in precisions:
            continue
        mode = "raw" if fp8_operands == "raw" else scaling[prec]
        for direction, (a, b_rows, m, kdim, n) in pairs.items():
            a8 = e4m3_payload(a.contiguous(), mode)
            b8 = e4m3_payload(b_rows.contiguous(), mode).t()
            # The scale values change only the output's magnitude, not the
            # GEMM's time; ones keep the call independent of scale layouts.
            if prec == "fp8t":
                sa = sb = torch.ones((), device=DEV)
            elif prec == "fp8r":
                sa, sb = torch.ones(m, 1, device=DEV), torch.ones(1, n, device=DEV)
            else:
                one = torch.full((), 127, dtype=torch.uint8, device=DEV)
                sa = one.expand(m, kdim // 32).contiguous().view(torch.float8_e8m0fnu)
                sb = one.expand(n, kdim // 32).contiguous().view(torch.float8_e8m0fnu)
            cases[f"{direction}/{prec}"] = (
                lambda a8=a8, b8=b8, sa=sa, sb=sb: torch._scaled_mm(a8, b8, sa, sb, out_dtype=BF16))
    return {k: (fn, flops) for k, fn in cases.items()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--hidden", type=int, default=8192)
    ap.add_argument("--tokens", type=int, default=16384, help="rows per GEMM (tokens per micro-batch)")
    ap.add_argument("--kv-ratio", type=int, default=4, help="query heads per key/value head")
    ap.add_argument("--ffn-mult", type=int, default=4)
    ap.add_argument("--precisions", default="bf16,fp4,fp8t,fp8r,mxfp8")
    ap.add_argument("--fp8-operands", choices=("scaled", "raw"), default="scaled")
    ap.add_argument("--seconds", type=float, default=2.5, help="sustained time per case")
    ap.add_argument("--settle", type=float, default=0.6, help="seconds excluded at the start")
    ap.add_argument("--idle", type=float, default=0.3, help="idle seconds before each case")
    ap.add_argument("--reverse", action="store_true", help="reverse the case order")
    ap.add_argument("--output", type=Path)
    args = ap.parse_args()
    precisions = args.precisions.split(",")
    runner = Runner(args.seconds, args.settle, args.idle)
    result = dict(args={k: str(v) for k, v in vars(args).items()},
                  gpu=torch.cuda.get_device_name(), torch=torch.__version__, rows=[])
    print(f"{result['gpu']}, width {args.hidden}, {args.tokens} tokens, "
          f"8-bit operands {args.fp8_operands}")
    for i, (name, n_in, n_out) in enumerate(layer_linears(args.hidden, args.kv_ratio, args.ffn_mult)):
        x, w, grad = make_operands(args.tokens, n_in, n_out, 1000 + i)
        cases = gemm_cases(args.tokens, n_in, n_out, x, w, grad, precisions, args.fp8_operands)
        for key in sorted(cases, reverse=args.reverse):
            fn, flops = cases[key]
            direction, prec = key.split("/")
            try:
                m = runner.measure(fn, flops)
            except RuntimeError as e:                  # e.g. a format this GPU lacks
                print(f"  {name:4s} {direction:11s} {prec:5s} not run: {str(e).splitlines()[0]}")
                continue
            m.update(linear=name, direction=direction, precision=prec, flops=flops)
            result["rows"].append(m)
            print(f"  {name:4s} {direction:11s} {prec:5s} {m['ms']:9.4f} ms {m['pflops']:6.2f} PF "
                  f"{m.get('watts', float('nan')):7.1f} W {m.get('joules', float('nan')):8.4f} J "
                  f"{m['sm_mhz'] or 0:5d} MHz", flush=True)
        del cases, x, w, grad
        torch.cuda.empty_cache()
    totals = {}
    for r in result["rows"]:
        t = totals.setdefault(r["precision"], dict(ms=0.0, joules=0.0, flops=0.0, by_direction={}))
        t["ms"] += r["ms"]
        t["joules"] += r.get("joules", float("nan"))
        t["flops"] += r["flops"]
        t["by_direction"][r["direction"]] = t["by_direction"].get(r["direction"], 0.0) + r["ms"]
    result["totals"] = totals
    for prec, t in totals.items():
        dirs = "  ".join(f"{d} {v:.3f}" for d, v in sorted(t["by_direction"].items()))
        print(f"  layer GEMMs {prec:5s}: {t['ms']:8.3f} ms {t['joules']:8.3f} J "
              f"{t['flops'] / t['ms'] / 1e12:5.2f} PF   ms by direction: {dirs}")
    if "bf16" in totals:
        result["speedup_vs_bf16"] = {p: totals["bf16"]["ms"] / t["ms"] for p, t in totals.items()}
        print("  speedup over BF16: " + ", ".join(
            f"{p} {v:.2f}x" for p, v in result["speedup_vs_bf16"].items()))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
