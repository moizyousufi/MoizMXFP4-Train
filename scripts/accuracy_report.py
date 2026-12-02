#!/usr/bin/env python3
# Copyright (c) 2026 Moiz Yousufi
# SPDX-License-Identifier: Apache-2.0

"""
Compact MXFP4 accuracy report.

Measures what FP4 actually costs, against an fp32 reference, for the three
tensors that matter in training — forward output, grad_input, grad_weight —
across rounding modes, RHT on/off, and input distributions. Runs in seconds, so
it is usable as a quick check after any numerics change rather than only before
a release.

    python scripts/accuracy_report.py            # accuracy table + convergence probe
    python scripts/accuracy_report.py --quick    # accuracy table only

Metrics:
  SQNR (dB)  10*log10(||ref||^2 / ||err||^2). The standard quantization figure;
             +6 dB is roughly one extra bit. Higher is better.
  rel err    ||out - ref|| / ||ref||, Frobenius.
  cos        cosine similarity with the reference. For gradients this matters
             more than magnitude: SGD follows direction, and a gradient that is
             scaled wrong but pointed right still trains.

Distributions matter because MXFP4 scales per 32-element block by absmax, so the
absmax/std ratio within a block decides how much precision the typical element
keeps. Gaussian sits near 2.4; heavy-tailed inputs push it up and cost accuracy.
That ratio is also what decides whether RHT helps — it drives blocks toward
Gaussian, so it gains on heavy-tailed data and loses on light-tailed data.
"""

import argparse
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "python"))

from mxfp4_llm.nn.linear import MXFP4Linear  # noqa: E402


def sqnr_db(ref: torch.Tensor, got: torch.Tensor) -> float:
    err = (got - ref).norm().item()
    if err == 0.0:
        return float("inf")
    return 20.0 * math.log10(ref.norm().item() / err)


def rel_err(ref: torch.Tensor, got: torch.Tensor) -> float:
    return ((got - ref).norm() / ref.norm()).item()


def cosine(ref: torch.Tensor, got: torch.Tensor) -> float:
    return F.cosine_similarity(ref.flatten(), got.flatten(), dim=0).item()


def block_ratio(t: torch.Tensor, block: int = 32) -> float:
    """Mean absmax/std per 32-element block — predicts both FP4 loss and RHT sign."""
    b = t.float().reshape(-1, block)
    return (b.abs().amax(1) / b.std(1).clamp(min=1e-9)).mean().item()


def make_input(batch, in_f, kind, device, seed=0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn(batch, in_f, generator=g).to(device, torch.bfloat16)
    if kind == "heavy":
        m = torch.rand(batch, in_f, generator=g).to(device) < 0.01
        x = torch.where(m, x * 20.0, x).to(torch.bfloat16)
    return x


def measure(batch, in_f, out_f, round_mode, use_rht, kind, device):
    """One layer forward+backward in FP4, scored against an fp32 reference."""
    torch.manual_seed(0)
    layer = MXFP4Linear(in_f, out_f, bias=False, round_mode=round_mode,
                        use_rht=use_rht, device=device)
    layer.sync_weights()

    x = make_input(batch, in_f, kind, device)
    x.requires_grad_(True)
    w = layer.weight.detach()

    out = layer(x)
    grad_out = torch.randn_like(out)
    out.backward(grad_out)

    xf, wf, gf = x.detach().float(), w.float(), grad_out.float()
    refs = {"forward":   xf @ wf.t(),
            "grad_input": gf @ wf,
            "grad_weight": gf.t() @ xf}
    gots = {"forward": out.detach().float(),
            "grad_input": x.grad.float(),
            "grad_weight": layer.weight.grad.float()}
    return ({k: (sqnr_db(refs[k], gots[k]), rel_err(refs[k], gots[k]),
                 cosine(refs[k], gots[k])) for k in refs},
            block_ratio(x.detach()))


def accuracy_table(device):
    batch, in_f, out_f = 2048, 1024, 512
    print("=" * 100)
    print("MXFP4 accuracy vs fp32 reference "
          f"(layer {in_f}x{out_f}, batch {batch})")
    print("=" * 100)
    hdr = (f"{'input':<8} {'round':<11} {'rht':<5} "
           f"{'forward SQNR/rel/cos':>28} {'grad_input':>22} {'grad_weight':>22}")
    print(hdr)
    print("-" * 100)
    results = {}
    for kind in ("gauss", "heavy"):
        for round_mode in ("nearest", "stochastic"):
            for use_rht in (False, True):
                m, ratio = measure(batch, in_f, out_f, round_mode, use_rht, kind, device)
                results[(kind, round_mode, use_rht)] = m
                def fmt(k):
                    s, r, c = m[k]
                    return f"{s:6.2f}dB {r:6.4f} {c:6.4f}"
                print(f"{kind:<8} {round_mode:<11} {str(use_rht):<5} "
                      f"{fmt('forward'):>28} {fmt('grad_input'):>22} {fmt('grad_weight'):>22}")
        print(f"{'':<8} (absmax/std per block for {kind} input: {ratio:.2f})")
    print()
    print("Reading it: SQNR is the headline (+6 dB ~ one bit). cos near 1.0 means the")
    print("gradient still points the right way even where magnitude is degraded.")
    print("RHT should gain on 'heavy' and lose on 'gauss' — it drives blocks toward")
    print("Gaussian, so it only helps distributions heavier-tailed than that.")
    print()
    print("Do NOT read stochastic's lower SQNR as 'stochastic is worse'. SQNR is an MSE")
    print("metric, and stochastic rounding deliberately trades variance for zero bias —")
    print("it is expected to score worse here while being the correct choice for")
    print("gradients. Its property is unbiasedness, tested separately in")
    print("tests/test_fp4_gradw_path.py::test_stochastic_dual_output_unbiased.")
    print()
    print("Forward SQNR is identical across round modes by design: MXFP4Linear forces")
    print("nearest for activations and cached weights regardless of round_mode, since")
    print("only gradients benefit from stochastic rounding.")
    return results


def convergence_probe(device, steps=300):
    """Small teacher-fitting task: does FP4 actually train, and how close to BF16?

    Deliberately tiny so this stays a seconds-scale check. It will not resolve
    stochastic-vs-nearest (that needs real LM training); it is here to catch a
    change that breaks training outright.
    """
    H, FFN, B = 512, 1376, 2048
    print("=" * 100)
    print(f"Convergence probe (teacher fit, hidden={H} ffn={FFN} batch={B}, {steps} steps)")
    print("=" * 100)

    g = torch.Generator(device="cpu").manual_seed(1234)
    t1 = (torch.randn(FFN, H, generator=g) / H ** 0.5).to(device, torch.bfloat16)
    t2 = (torch.randn(H, FFN, generator=g) / FFN ** 0.5).to(device, torch.bfloat16)

    @torch.no_grad()
    def teacher(x):
        return F.gelu(x @ t1.t()) @ t2.t()

    def run(mode):
        torch.manual_seed(0)
        if mode == "bf16":
            fc1 = torch.nn.Linear(H, FFN, bias=False, device=device, dtype=torch.bfloat16)
            fc2 = torch.nn.Linear(FFN, H, bias=False, device=device, dtype=torch.bfloat16)
            mods = [fc1, fc2]
        else:
            rm, rht = mode
            fc1 = MXFP4Linear(H, FFN, bias=False, round_mode=rm, use_rht=rht, device=device)
            fc2 = MXFP4Linear(FFN, H, bias=False, round_mode=rm, use_rht=rht, device=device)
            mods = [fc1, fc2]
            for m in mods:
                m.sync_weights()
        opt = torch.optim.AdamW([p for m in mods for p in m.parameters()], lr=1e-4)
        first = last = None
        for step in range(steps):
            x = torch.randn(B, H, device=device, dtype=torch.bfloat16)
            opt.zero_grad(set_to_none=True)
            loss = F.mse_loss(fc2(F.gelu(fc1(x))), teacher(x))
            loss.backward()
            opt.step()
            for m in mods:
                if hasattr(m, "sync_weights"):
                    m.sync_weights()
            if step == 0:
                first = loss.item()
            last = loss.item()
        return first, last

    print(f"{'mode':<26} {'start':>9} {'final':>9} {'drop':>8} {'vs bf16':>9}")
    print("-" * 100)
    base = None
    for label, mode in (("bf16", "bf16"),
                        ("fp4 nearest", ("nearest", False)),
                        ("fp4 stochastic", ("stochastic", False)),
                        ("fp4 stochastic + rht", ("stochastic", True))):
        f, l = run(mode)
        if base is None:
            base = l
        print(f"{label:<26} {f:>9.4f} {l:>9.4f} {100*(1-l/f):>7.1f}% {l/base:>8.2f}x")
    print()
    print("'vs bf16' is final-loss ratio; 1.0 would mean FP4 matched BF16 exactly.")
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="accuracy table only")
    ap.add_argument("--steps", type=int, default=300)
    args = ap.parse_args()

    if not torch.cuda.is_available():
        print("CUDA required")
        return 1
    device = torch.device("cuda")
    print(f"Device: {torch.cuda.get_device_name(0)}\n")

    accuracy_table(device)
    if not args.quick:
        print()
        convergence_probe(device, args.steps)
    return 0


if __name__ == "__main__":
    sys.exit(main())
