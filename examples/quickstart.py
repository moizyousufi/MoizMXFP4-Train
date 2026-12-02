# Copyright (c) 2026 Moiz Yousufi
# SPDX-License-Identifier: Apache-2.0
"""The README's quick start: an MXFP4 MLP block and projection, one training step.

Run on a Blackwell GPU:  python examples/quickstart.py
"""
import torch

from mxfp4_llm.nn.linear import MXFP4Linear, mxfp4_gelu_mlp

# An MLP with GELU fused into the quantizers: call it as fc2(fc1(x)).
fc1, fc2 = mxfp4_gelu_mlp(2048, 8192, bias=False)
proj = MXFP4Linear(2048, 2048, bias=False)
layers = torch.nn.ModuleList([fc1, fc2, proj]).cuda().to(torch.bfloat16)
for layer in layers:
    layer.sync_weights()                 # build the FP4 weight caches

opt = torch.optim.AdamW(layers.parameters(), lr=3e-4, fused=True)
x = torch.randn(4, 1024, 2048, device="cuda", dtype=torch.bfloat16, requires_grad=True)
loss = proj(fc2(fc1(x))).float().pow(2).mean()
loss.backward()
opt.step()
for layer in layers:
    layer.sync_weights()                 # after every optimizer step

print(f"one MXFP4 training step: loss {loss.item():.4f}")
