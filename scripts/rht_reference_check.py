#!/usr/bin/env python3
# Copyright (c) 2026 Moiz Yousufi
# SPDX-License-Identifier: Apache-2.0

"""Ground truth for what RHT is supposed to buy, in pure PyTorch.

This exists to separate "RHT does not help this workload" from "our RHT is
wrong", which per-tensor SQNR could not distinguish. It reimplements MXFP4
quantization and the rotation from scratch -- no kernels, no repo code -- so a
disagreement with the fused path localises the fault to the fused path.

The quantity that matters for a GEMM is the error in x.w, because the rotation
cancels between operands: (Rx).(Rw) = x.w exactly, so any gain has to come from
Q(Rx).Q(Rw) landing closer to x.w than Q(x).Q(w) does.

Reference result (B200 and RTX 5090 agree):

    data                   absmax/std  err no-RHT    err RHT  RHT gain
    gaussian                     2.37      0.2940     0.3042     0.97x
    1% x20 outliers              3.00      0.4083     0.2749     1.49x
    1 chan x50 (fixed)           5.25      0.4961     0.3820     1.30x
    lognormal                    3.70      0.4189     0.3172     1.32x

So RHT is worth 1.3-1.5x on heavy-tailed data and costs ~3% on Gaussian, which
is the textbook behaviour. The fused kernel does not reproduce it: on the same
1% x20 distribution scripts/accuracy_report.py measures RHT *losing* 1.0 dB
where this predicts a 3.5 dB gain. That gap is a bug in the fused RHT, not a
property of the workload -- see TRAINING_PERFORMANCE.md.
"""
import torch

FP4 = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6.], device='cuda')


def q_mxfp4(x):                      # x: [..., 32] -> dequantized
    am = x.abs().amax(-1, keepdim=True).clamp(min=1e-30)
    e = torch.floor(torch.log2(am / 6.0))
    sc = torch.pow(2.0, e).clamp(min=1e-30)
    xs = x / sc
    idx = (xs.abs().unsqueeze(-1) - FP4).abs().argmin(-1)
    return FP4[idx] * torch.sign(xs) * sc


def hadamard(n, device):
    H = torch.ones(1, 1, device=device)
    while H.shape[0] < n:
        H = torch.cat([torch.cat([H, H], 1), torch.cat([H, -H], 1)], 0)
    return H / n ** 0.5


def blockratio(x):
    return (x.abs().amax(-1) / x.std(-1).clamp(min=1e-9)).mean().item()


torch.manual_seed(0)
H = hadamard(32, 'cuda')
N, K = 4096, 32

print(f"{'data':<22} {'absmax/std':>10} {'err no-RHT':>11} {'err RHT':>10} {'RHT gain':>9}")
print("-" * 68)
for name, mk in [
    ("gaussian",            lambda: torch.randn(N, K, device='cuda')),
    ("1% x20 outliers",     lambda: torch.randn(N, K, device='cuda') *
                                    torch.where(torch.rand(N, K, device='cuda') < .01, 20., 1.)),
    ("1 chan x50 (fixed)",  lambda: torch.randn(N, K, device='cuda') *
                                    (torch.eye(K, device='cuda')[3] * 49 + 1)),
    ("lognormal",           lambda: torch.randn(N, K, device='cuda') *
                                    torch.exp(torch.randn(N, K, device='cuda'))),
]:
    x, w = mk(), mk()
    ref = (x * w).sum(-1)
    e0 = ((q_mxfp4(x) * q_mxfp4(w)).sum(-1) - ref).norm() / ref.norm()
    d = torch.where(torch.rand(K, device='cuda') < .5, -1., 1.)     # shared random signs
    xr, wr = (x * d) @ H.T, (w * d) @ H.T
    e1 = ((q_mxfp4(xr) * q_mxfp4(wr)).sum(-1) - ref).norm() / ref.norm()
    print(f"{name:<22} {blockratio(x):>10.2f} {e0.item():>11.4f} {e1.item():>10.4f} "
          f"{(e0 / e1).item():>8.2f}x")
