#!/usr/bin/env python3
# Copyright (c) 2026 Moiz Yousufi
# SPDX-License-Identifier: Apache-2.0
"""
Profile a complete training step (forward + backward + optimizer) across
7B → 70B model sizes, comparing BF16 / FP4-software / FP4-native.

This is the end-to-end scaling benchmark for the B200.
"""

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "python"))

from mxfp4_llm.nn.linear import MXFP4Linear, mxfp4_gelu_mlp

try:
    import bitsandbytes as bnb
    _HAS_BNB = True
except ImportError:
    _HAS_BNB = False


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class FFNBlock(nn.Module):
    def __init__(self, hidden_size, ffn_size, use_fp4=False, use_native=True):
        super().__init__()
        self.use_fp4 = use_fp4
        if use_fp4:
            # Forward-direction GELU fusion only. The backward fusion needs the
            # dual-output quantize path, which needs grad w.r.t. the layer input,
            # and this benchmark's x carries no grad -- it profiles one FFN block
            # in isolation, where a real transformer's MLP has attention upstream.
            # With no grad to fuse into, mxfp4_gelu_mlp's backward half cannot
            # fire and its fallback costs 18%; measured, it took 13B from 1.82x to
            # 1.69x here while helping 70B by 0.02x. Use mxfp4_gelu_mlp in a real
            # model, where the input does carry grad and it is worth +11%.
            if GELU_MLP:
                # Fuses GELU in both directions. The backward half needs the
                # dual-output quantize path, which needs grad w.r.t. the layer
                # input -- so it only pays off with MXFP4_PROFILE_INPUT_GRAD=1.
                self.fc1, self.fc2 = mxfp4_gelu_mlp(
                    hidden_size, ffn_size, bias=False,
                    round_mode="stochastic", use_native=use_native)
            else:
                self.fc1 = MXFP4Linear(hidden_size, ffn_size, bias=False,
                                       round_mode="stochastic", use_native=use_native)
                self.fc2 = MXFP4Linear(ffn_size, hidden_size, bias=False,
                                       round_mode="stochastic", use_native=use_native,
                                       gelu_input=True)
        else:
            self.fc1 = nn.Linear(hidden_size, ffn_size, bias=False, dtype=torch.bfloat16)
            self.fc2 = nn.Linear(ffn_size, hidden_size, bias=False, dtype=torch.bfloat16)
        nn.init.normal_(self.fc1.weight, std=0.02)
        nn.init.normal_(self.fc2.weight, std=0.02)

    def forward(self, x):
        h = self.fc1(x)
        return self.fc2(h) if self.use_fp4 else self.fc2(F.gelu(h))


# ---------------------------------------------------------------------------
# Profiler
# ---------------------------------------------------------------------------

ITERS    = int(os.environ.get("MXFP4_PROFILE_ITERS", 50))
WARMUP   = int(os.environ.get("MXFP4_PROFILE_WARMUP", 10))

# Whether the block's input carries a gradient, and whether the GELU-fused
# MLP pair is used. Separate switches so their effects can be attributed:
# the fusion's backward half is a no-op without the input gradient.
INPUT_GRAD = os.environ.get("MXFP4_PROFILE_INPUT_GRAD", "1") != "0"
GELU_MLP   = os.environ.get("MXFP4_PROFILE_GELU_MLP", "1") != "0"
# batch_size × seq_len. Sweepable because GEMM tile occupancy scales with M, so
# the FP4/BF16 ratio is expected to move with it (P3 in TRAINING_PERFORMANCE.md):
#   MXFP4_PROFILE_TOKENS=32768 python scripts/profile_full_training_step.py
M_TOKENS = int(os.environ.get("MXFP4_PROFILE_TOKENS", 65536))


def make_optimizer(model, use_8bit=False):
    if use_8bit:
        if not _HAS_BNB:
            raise RuntimeError("bitsandbytes not installed; run: pip install bitsandbytes")
        return bnb.optim.AdamW8bit(model.parameters(), lr=1e-4)
    # fused=True is the single-kernel CUDA AdamW; the default is the foreach
    # (multi-tensor) path, which still launches several kernels and moves the
    # states through HBM more times. It matters more to FP4 than to BF16 -- the
    # optimizer is 8% of an FP4 step at 70B against 3.5% of a BF16 one -- so it
    # is a real ratio change, not just a wall-clock one.
    try:
        return torch.optim.AdamW(model.parameters(), lr=1e-4, fused=True)
    except (RuntimeError, ValueError):
        return torch.optim.AdamW(model.parameters(), lr=1e-4)


def profile_model(model, hidden_size, iters=ITERS, warmup=WARMUP, use_8bit_opt=False):
    """
    GPU-accurate timing of a complete training step using CUDA events.
    sync_weights() is called after optimizer.step() as in real training.
    """
    device = torch.device('cuda')
    x      = torch.randn(M_TOKENS, hidden_size, device=device, dtype=torch.bfloat16)
    target = torch.randn(M_TOKENS, hidden_size, device=device, dtype=torch.bfloat16)
    # An MLP inside a transformer always has attention upstream, so its input
    # always carries a gradient. Fed by data with requires_grad=False, fc1 takes
    # a backward path no real model takes: it skips grad_input entirely and then
    # materialises grad_output.t().contiguous() -- 3.76 GB at 70B -- to get the
    # col-major operand grad_weight needs, instead of getting both orientations
    # from the one dual-output quantize. MXFP4_PROFILE_INPUT_GRAD=0 restores the
    # old behaviour for comparison.
    if INPUT_GRAD:
        x = x.requires_grad_(True)
    opt    = make_optimizer(model, use_8bit=use_8bit_opt)

    def step():
        opt.zero_grad(set_to_none=True)
        # x is not in the optimizer, so zero_grad does not reach it.
        if INPUT_GRAD:
            x.grad = None
        out  = model(x)
        loss = F.mse_loss(out, target)
        loss.backward()
        opt.step()
        for m in model.modules():
            if hasattr(m, 'sync_weights'):
                m.sync_weights()

    for _ in range(warmup):
        step()
    torch.cuda.synchronize()

    keys = ('forward', 'backward', 'optimizer', 'total')
    ev   = {k: (torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True)) for k in keys}
    acc  = {k: 0.0 for k in keys}

    for _ in range(iters):
        opt.zero_grad(set_to_none=True)

        ev['total'][0].record()

        ev['forward'][0].record()
        out = model(x)
        ev['forward'][1].record()

        loss = F.mse_loss(out, target)

        ev['backward'][0].record()
        loss.backward()
        ev['backward'][1].record()

        ev['optimizer'][0].record()
        opt.step()
        for m in model.modules():
            if hasattr(m, 'sync_weights'):
                m.sync_weights()
        ev['optimizer'][1].record()

        ev['total'][1].record()

        # Accumulate per iteration. The same Event objects are reused each pass,
        # so reading them once after the loop would time only the final iteration
        # -- and then dividing by iters made the result meaningless units roughly
        # 1/iters of a single step. Ratios survived that (both arms shared the
        # bug) but absolute numbers did not, and single-sampling was also why the
        # BF16 baseline looked ~3% noisy run to run.
        torch.cuda.synchronize()
        for k, (s, e) in ev.items():
            acc[k] += s.elapsed_time(e)

    for k in acc:
        acc[k] /= iters

    return acc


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
    ("BF16",           dict(use_fp4=False),                      False),
    ("FP4-software",   dict(use_fp4=True, use_native=False),     False),
    ("FP4-native",     dict(use_fp4=True, use_native=True),      False),
    ("FP4-nat+8bit",   dict(use_fp4=True, use_native=True),      True),
]

# Drop 8-bit mode if bitsandbytes is not available
if not _HAS_BNB:
    MODES = [(n, k, b) for n, k, b in MODES if not b]

print("=" * 100)
print("Full Training Step Profile — 7B to 70B, BF16 / FP4-software / FP4-native / FP4+8bit-opt")
print("=" * 100)
print(f"Device: {torch.cuda.get_device_name(0)}")
opt_note = "AdamW / AdamW8bit (bnb)" if _HAS_BNB else "AdamW"
print(f"Tokens per step: {M_TOKENS}  (= batch × seq)  |  Optimizer: {opt_note}  |  {ITERS} iters")
print()

all_results = {}

for model_name, hidden, ffn in MODEL_CONFIGS:
    print(f"\n{'─' * 80}")
    print(f"  {model_name}  (hidden={hidden}, ffn={ffn})")
    print(f"{'─' * 80}")
    print(f"  {'Mode':<16} {'Forward':>9} {'Backward':>10} {'Optimizer':>11} {'TOTAL':>8} {'vs BF16':>9}")
    print(f"  {'-' * 65}")

    model_results = {}
    bf16_total = None

    for mode_name, kwargs, use_8bit in MODES:
        model = FFNBlock(hidden, ffn, **kwargs).cuda()
        times = profile_model(model, hidden, use_8bit_opt=use_8bit)
        del model
        torch.cuda.empty_cache()

        model_results[mode_name] = times
        if mode_name == "BF16":
            bf16_total = times['total']

        speedup = bf16_total / times['total'] if bf16_total else 1.0
        flag = ""
        if mode_name != "BF16":
            flag = "✅" if speedup >= 1.0 else "⚠️ "

        print(f"  {mode_name:<16} {times['forward']:>8.2f}  {times['backward']:>9.2f}  "
              f"{times['optimizer']:>10.2f}  {times['total']:>7.2f}  {speedup:>7.2f}x {flag}")

    all_results[model_name] = model_results

# ---------------------------------------------------------------------------
# Summary table
# ---------------------------------------------------------------------------
print()
print("=" * 100)
print("SCALING SUMMARY — end-to-end step time (ms) and speedup vs BF16")
print("=" * 100)
print()
has_8bit = _HAS_BNB
hdr = (f"{'Model':<6} {'BF16':>8}  {'FP4-sw':>9}  {'sw/BF16':>8}  "
       f"{'FP4-nat':>9}  {'nat/BF16':>9}  {'nat/sw':>7}")
if has_8bit:
    hdr += f"  {'FP4+8bit':>9}  {'8b/BF16':>8}"
print(hdr)
print("-" * (len(hdr)))

for model_name, _, _ in MODEL_CONFIGS:
    if model_name not in all_results:
        continue
    r     = all_results[model_name]
    bf16  = r["BF16"]["total"]
    sw    = r["FP4-software"]["total"]
    nat   = r["FP4-native"]["total"]
    sw_x  = bf16 / sw  if sw  else 0
    nat_x = bf16 / nat if nat else 0
    n_v_s = sw   / nat if nat else 0

    row = (f"{model_name:<6} {bf16:>8.2f}  {sw:>9.2f}  {sw_x:>7.2f}x  "
           f"{nat:>9.2f}  {nat_x:>8.2f}x  {n_v_s:>6.2f}x")
    if has_8bit and "FP4-nat+8bit" in r:
        opt8 = r["FP4-nat+8bit"]["total"]
        row += f"  {opt8:>9.2f}  {bf16/opt8:>7.2f}x"
    print(row)

print()
print("Interpretation:")
print("  speedup > 1.0 = FP4 beats BF16  |  nat/sw = benefit of native quantization kernel")
print("  FP4+8bit = FP4-native with bitsandbytes 8-bit AdamW optimizer")
print("  On B200: FP4 crosses parity when GEMM savings > quantization overhead")
