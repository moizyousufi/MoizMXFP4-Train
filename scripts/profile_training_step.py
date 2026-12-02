#!/usr/bin/env python3
# Copyright (c) 2026 Moiz Yousufi
# SPDX-License-Identifier: Apache-2.0
"""
Profile a complete training step (forward / backward / optimizer) broken down
by component, across 7B → 70B model sizes.

Compares BF16 baseline vs FP4 software vs FP4 native quantization so we can
see where time is spent and how the speedup changes with model scale.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "python"))

from mxfp4_llm.nn.linear import MXFP4Linear


# ---------------------------------------------------------------------------
# Model definitions
# ---------------------------------------------------------------------------

class FFNBlock(nn.Module):
    """Simple two-layer FFN (same topology as TransformerLayerFP4 in train_comparison)."""

    def __init__(self, hidden_size, ffn_size, use_fp4=False, use_native=True):
        super().__init__()
        if use_fp4:
            self.fc1 = MXFP4Linear(hidden_size, ffn_size, bias=False,
                                   round_mode="stochastic", use_native=use_native)
            self.fc2 = MXFP4Linear(ffn_size, hidden_size, bias=False,
                                   round_mode="stochastic", use_native=use_native)
        else:
            self.fc1 = nn.Linear(hidden_size, ffn_size, bias=False, dtype=torch.bfloat16)
            self.fc2 = nn.Linear(ffn_size, hidden_size, bias=False, dtype=torch.bfloat16)
        nn.init.normal_(self.fc1.weight, std=0.02)
        nn.init.normal_(self.fc2.weight, std=0.02)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x)))


# ---------------------------------------------------------------------------
# Step profiler
# ---------------------------------------------------------------------------

def profile_step(model, hidden_size, num_warmup=10, num_iters=50):
    """
    Time a full training step using CUDA events (GPU-accurate).
    Calls sync_weights() after each optimizer step so FP4 weight cache stays current.
    Returns dict with forward / backward / optimizer / total ms.
    """
    device = torch.device('cuda')
    x = torch.randn(65536, hidden_size, device=device, dtype=torch.bfloat16)
    target = torch.randn(65536, hidden_size, device=device, dtype=torch.bfloat16)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

    # Warmup
    for _ in range(num_warmup):
        optimizer.zero_grad(set_to_none=True)
        loss = F.mse_loss(model(x), target)
        loss.backward()
        optimizer.step()
        for m in model.modules():
            if hasattr(m, 'sync_weights'):
                m.sync_weights()
    torch.cuda.synchronize()

    # Timed loop with cuda events
    ev = {k: (torch.cuda.Event(enable_timing=True),
              torch.cuda.Event(enable_timing=True))
          for k in ('forward', 'backward', 'optimizer', 'total')}
    accum = {k: 0.0 for k in ev}

    for _ in range(num_iters):
        optimizer.zero_grad(set_to_none=True)

        ev['total'][0].record()

        ev['forward'][0].record()
        out = model(x)
        ev['forward'][1].record()

        loss = F.mse_loss(out, target)

        ev['backward'][0].record()
        loss.backward()
        ev['backward'][1].record()

        ev['optimizer'][0].record()
        optimizer.step()
        for m in model.modules():
            if hasattr(m, 'sync_weights'):
                m.sync_weights()
        ev['optimizer'][1].record()

        ev['total'][1].record()

    torch.cuda.synchronize()
    for k, (s, e) in ev.items():
        accum[k] = s.elapsed_time(e) / num_iters

    return accum


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

MODEL_CONFIGS = [
    ("7B",  4096,  11008),
    ("13B", 5120,  13824),
    ("30B", 6656,  17920),
    ("70B", 8192,  28672),
]

MODES = [
    ("BF16 baseline",   dict(use_fp4=False)),
    ("FP4 software",    dict(use_fp4=True, use_native=False)),
    ("FP4 native",      dict(use_fp4=True, use_native=True)),
]

print("=" * 90)
print("Training Step Profiler — 7B to 70B, BF16 vs FP4 software vs FP4 native")
print("=" * 90)
print(f"Device: {torch.cuda.get_device_name(0)}")
print(f"Batch tokens: 65536  |  Optimizer: AdamW")
print()

all_results = {}

for model_name, hidden, ffn in MODEL_CONFIGS:
    print(f"\n{'=' * 90}")
    print(f"Model: {model_name}  (hidden={hidden}, ffn={ffn})")
    print(f"{'=' * 90}")
    print(f"{'Mode':<22} {'Forward':>9} {'Backward':>10} {'Optimizer':>11} {'TOTAL':>8} {'vs BF16':>9}")
    print("-" * 75)

    model_results = {}
    bf16_total = None

    for mode_name, kwargs in MODES:
        model = FFNBlock(hidden, ffn, **kwargs).cuda()
        times = profile_step(model, hidden)
        del model
        torch.cuda.empty_cache()

        model_results[mode_name] = times
        if bf16_total is None:
            bf16_total = times['total']

        speedup = bf16_total / times['total'] if bf16_total else 0
        speedup_str = f"{speedup:.2f}x"

        print(f"{mode_name:<22} {times['forward']:>8.2f}  {times['backward']:>9.2f}  "
              f"{times['optimizer']:>10.2f}  {times['total']:>7.2f}  {speedup_str:>9}")

    all_results[model_name] = model_results

# ---------------------------------------------------------------------------
# Summary table
# ---------------------------------------------------------------------------
print()
print("=" * 90)
print("SUMMARY — Step time (ms) and speedup vs BF16 across model sizes")
print("=" * 90)
print()
print(f"{'Model':<6} {'BF16':>10} {'FP4-sw':>12} {'sw/BF16':>9} {'FP4-nat':>12} {'nat/BF16':>10} {'nat/sw':>8}")
print("-" * 75)

for model_name, _, _ in MODEL_CONFIGS:
    if model_name not in all_results:
        continue
    r = all_results[model_name]
    bf16 = r["BF16 baseline"]["total"]
    sw   = r["FP4 software"]["total"]
    nat  = r["FP4 native"]["total"]

    sw_ratio  = bf16 / sw  if sw  else 0
    nat_ratio = bf16 / nat if nat else 0
    nat_vs_sw = sw   / nat if nat else 0

    print(f"{model_name:<6} {bf16:>10.2f} {sw:>12.2f} {sw_ratio:>8.2f}x {nat:>12.2f} {nat_ratio:>9.2f}x {nat_vs_sw:>7.2f}x")

print()
print("Columns: BF16 total ms | FP4-software ms | FP4-software speedup vs BF16 |")
print("         FP4-native ms | FP4-native speedup vs BF16   | native vs software speedup")
