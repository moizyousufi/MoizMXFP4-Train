#!/usr/bin/env python3
# Copyright (c) 2026 Moiz Yousufi
# SPDX-License-Identifier: Apache-2.0

"""Why does FP4 reach 1.6-1.9x BF16's final loss? Two questions, two tables.

**Is it representation or optimization?** FP4 could be losing because the forward
pass cannot represent the function well -- a noise floor no amount of training
removes -- or because quantized gradients stop the optimizer finding good
weights. Those need opposite fixes, and the convergence harness cannot tell them
apart because it only ever trains a mode and scores it against itself.

Swapping weights across modes separates them: train in one precision, evaluate
the same weights in both.

**Is the ratio even the right statistic?** FP4/BF16 final loss is the added error
divided by whatever the task bottoms out at, so it grows without bound as the
task gets easier. A noiseless teacher fit bottoms out near zero. Real data has
irreducible entropy and LM cross-entropy settles around 2-4 nats. The second
table sweeps a noise floor into the targets to show how much of the reported
ratio is a property of the task rather than of MXFP4.

    python scripts/why_fp4_loses.py

(An earlier version of this script also compared with a residual around the
block. That was inert -- MSE(x + student, x + teacher) cancels the x exactly, so
a residual cannot change this loss. Residuals matter in a real transformer
because they dilute a block's noise in the *next* block's input, which a single
matched block cannot show.)
"""

import argparse
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "python"))

from mxfp4_llm.nn.linear import MXFP4Linear  # noqa: E402


def make_teacher(H, FFN, device, seed=1234):
    g = torch.Generator(device="cpu").manual_seed(seed)
    w1 = (torch.randn(FFN, H, generator=g) / H ** 0.5).to(device, torch.bfloat16)
    w2 = (torch.randn(H, FFN, generator=g) / FFN ** 0.5).to(device, torch.bfloat16)
    return w1, w2


@torch.no_grad()
def teach(x, t, noise=0.0):
    """Teacher output, optionally with irreducible noise.

    `noise` is what makes the target unlearnable past a point, the way real data
    is. Without it the task bottoms out at zero, and any added error then reads
    as an arbitrarily large ratio.
    """
    y = F.gelu(x @ t[0].t()) @ t[1].t()
    return y + noise * torch.randn_like(y) if noise else y


class Block(torch.nn.Module):
    def __init__(self, H, FFN, fp4, device):
        super().__init__()
        mk = (lambda i, o: MXFP4Linear(i, o, bias=False, round_mode="stochastic",
                                       device=device)) if fp4 else \
             (lambda i, o: torch.nn.Linear(i, o, bias=False, device=device,
                                           dtype=torch.bfloat16))
        self.fc1, self.fc2 = mk(H, FFN), mk(FFN, H)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x)))

    def sync(self):
        for m in self.modules():
            if hasattr(m, "sync_weights"):
                m.sync_weights()


def train(fp4, H, FFN, B, steps, device, noise, lr=1e-4):
    torch.manual_seed(0)
    net = Block(H, FFN, fp4, device)
    torch.manual_seed(0)                      # identical init across modes
    torch.nn.init.normal_(net.fc1.weight, std=0.02)
    torch.nn.init.normal_(net.fc2.weight, std=0.02)
    net.sync()
    t = make_teacher(H, FFN, device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr)
    for _ in range(steps):
        x = torch.randn(B, H, device=device, dtype=torch.bfloat16)
        opt.zero_grad(set_to_none=True)
        F.mse_loss(net(x), teach(x, t, noise)).backward()
        opt.step()
        net.sync()
    return net


@torch.no_grad()
def evaluate(weights, fp4_forward, H, FFN, B, device, noise, batches=20):
    """Score one set of weights under a chosen forward precision."""
    net = Block(H, FFN, fp4_forward, device)
    net.fc1.weight.copy_(weights[0])
    net.fc2.weight.copy_(weights[1])
    net.sync()
    t = make_teacher(H, FFN, device)
    torch.manual_seed(77)
    tot = 0.0
    for _ in range(batches):
        x = torch.randn(B, H, device=device, dtype=torch.bfloat16)
        tot += F.mse_loss(net(x), teach(x, t, noise)).item()
    return tot / batches


def four_way(noise, H, FFN, B, steps, device):
    bf = train(False, H, FFN, B, steps, device, noise)
    fp = train(True, H, FFN, B, steps, device, noise)
    wb = (bf.fc1.weight.detach().clone(), bf.fc2.weight.detach().clone())
    wf = (fp.fc1.weight.detach().clone(), fp.fc2.weight.detach().clone())
    return (evaluate(wb, False, H, FFN, B, device, noise),
            evaluate(wb, True, H, FFN, B, device, noise),
            evaluate(wf, False, H, FFN, B, device, noise),
            evaluate(wf, True, H, FFN, B, device, noise))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--ffn", type=int, default=1376)
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--steps", type=int, default=1500)
    a = ap.parse_args()
    if not torch.cuda.is_available():
        print("CUDA required")
        return 1
    dev = torch.device("cuda")
    print(f"Device: {torch.cuda.get_device_name(0)}  hidden={a.hidden} "
          f"ffn={a.ffn} batch={a.batch} steps={a.steps}")

    print("\n" + "=" * 72)
    print("Representation or optimization?  (noiseless teacher)")
    print("=" * 72)
    ref, rep, opt_, both = four_way(0.0, a.hidden, a.ffn, a.batch, a.steps, dev)
    print(f"  {'weights':<10} {'forward':<8} {'loss':>10} {'vs ref':>9}")
    print("  " + "-" * 42)
    for wn, fn, v in (("bf16", "bf16", ref), ("bf16", "fp4", rep),
                      ("fp4", "bf16", opt_), ("fp4", "fp4", both)):
        print(f"  {wn:<10} {fn:<8} {v:>10.4f} {v / ref:>8.2f}x")
    print()
    print(f"  representation cost (bf16 weights, fp4 forward): {rep / ref:.2f}x")
    print(f"  optimization  cost (fp4 weights, bf16 forward):  {opt_ / ref:.2f}x")
    print("  The larger of those two is where the loss actually goes. FP4 training")
    print("  finding weights close to BF16's means the optimizer is not the problem.")

    print("\n" + "=" * 72)
    print("Is the ratio the right statistic?  (sweep the task's own noise floor)")
    print("=" * 72)
    print(f"  {'target noise':>12} {'BF16 loss':>11} {'FP4 loss':>10} "
          f"{'added':>9} {'ratio':>8}")
    print("  " + "-" * 56)
    for nz in (0.0, 0.05, 0.1, 0.2, 0.4):
        r, _, _, b = four_way(nz, a.hidden, a.ffn, a.batch, a.steps, dev)
        print(f"  {nz:>12.2f} {r:>11.4f} {b:>10.4f} {b - r:>9.4f} {b / r:>7.2f}x")
    print()
    print("  If 'added' stays roughly flat while 'ratio' falls, the ratio is telling")
    print("  you about the task's floor and not about MXFP4. A noiseless teacher fit")
    print("  bottoms out near zero, which is the extreme end of that -- and it is")
    print("  what the convergence table in TRAINING_PERFORMANCE.md measures.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
