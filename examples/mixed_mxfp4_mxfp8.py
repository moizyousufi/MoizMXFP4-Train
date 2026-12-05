# Copyright (c) 2026 Moiz Yousufi
# SPDX-License-Identifier: Apache-2.0
"""The recipe that reached a given loss fastest: MXFP4 MLPs, MXFP8 attention and LM head.

Counted as speed to the same loss on a B200 (docs/BENCHMARKS.md, 2026-12-03),
MXFP4 in the MLPs with attention's projections and the LM head in MXFP8 beat
MXFP4 everywhere, MXFP8 everywhere and FP8. This script shows the wiring on a
small GPT-style model and trains it for a few steps on one batch of random
tokens (so the loss falls as the model memorizes it):

- each MLP is this engine's mxfp4_gelu_mlp() pair: GELU fused into the
  quantizers, gradients rounded stochastically;
- attention's Q/K/V/O and the LM head are MXFP8Linear, an nn.Linear whose
  three GEMMs run in MXFP8 with torchao's kernels: NVIDIA's recipe, E4M3 for
  every operand, 32-element blocks, scales rounded up (RCEIL). These are the
  settings the comparison measured;
- sync_weights() refreshes the MXFP4 weight caches after every optimizer step.

Needs a Blackwell GPU and torchao 0.18 built for your CUDA, for example
    pip install --no-deps torchao==0.18.0 --index-url https://download.pytorch.org/whl/cu130
torchao's MXFP8 training entry point (mx_mm) is a prototype API and moves
between releases. For real training, keep FP32 master weights and optimizer
states (BF16 parameters under plain AdamW barely move at typical learning
rates) and compile the model.

    python examples/mixed_mxfp4_mxfp8.py [--steps 20]
"""
import argparse

import torch
import torch.nn as nn
import torch.nn.functional as F

from mxfp4_llm.nn.linear import mxfp4_gelu_mlp


def mxfp8_mm(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """``x @ weight.T`` with the forward, grad-input and grad-weight GEMMs in MXFP8."""
    from torchao.prototype.moe_training.mxfp8_linear import mx_mm
    from torchao.prototype.mx_formats.config import (
        MXFP8Dim0CastKernelChoice, MXFP8Dim1CastKernelChoice, ScaleCalculationMode)
    from torchao.quantization.quantize_.common.kernel_preference import KernelPreference
    e4m3 = torch.float8_e4m3fn
    return mx_mm.apply(x, weight, e4m3, e4m3, e4m3, 32, KernelPreference.AUTO,
                       MXFP8Dim0CastKernelChoice.TRITON, MXFP8Dim1CastKernelChoice.CUDA,
                       ScaleCalculationMode.RCEIL, False)


class MXFP8Linear(nn.Linear):
    """An nn.Linear whose three GEMMs run in MXFP8; the weight stays a BF16 parameter."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = mxfp8_mm(x, self.weight)
        return out if self.bias is None else out + self.bias.to(out.dtype)


class Block(nn.Module):
    def __init__(self, dim: int, heads: int, ffn: int):
        super().__init__()
        self.heads = heads
        self.norm1, self.norm2 = nn.RMSNorm(dim), nn.RMSNorm(dim)
        self.q, self.k, self.v, self.o = (MXFP8Linear(dim, dim, bias=False) for _ in range(4))
        self.fc1, self.fc2 = mxfp4_gelu_mlp(dim, ffn, bias=False, round_mode="stochastic")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        h = self.norm1(x)
        q, k, v = (proj(h).view(b, t, self.heads, -1).transpose(1, 2)
                   for proj in (self.q, self.k, self.v))
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.o(a.transpose(1, 2).reshape(b, t, d))
        return x + self.fc2(self.fc1(self.norm2(x)))     # no F.gelu: fc2 applies it


class TinyLM(nn.Module):
    def __init__(self, vocab: int = 32768, dim: int = 512, layers: int = 4,
                 heads: int = 8, ffn: int = 2048):
        super().__init__()
        self.embed = nn.Embedding(vocab, dim)
        self.blocks = nn.ModuleList(Block(dim, heads, ffn) for _ in range(layers))
        self.norm = nn.RMSNorm(dim)
        self.head = MXFP8Linear(dim, vocab, bias=False)   # vocab % 32 == 0

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        x = self.embed(ids)
        for block in self.blocks:
            x = block(x)
        return self.head(self.norm(x))


def sync_mxfp4(model: nn.Module) -> None:
    for module in model.modules():
        if hasattr(module, "sync_weights"):
            module.sync_weights()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--steps", type=int, default=20)
    args = ap.parse_args()
    torch.manual_seed(0)
    model = TinyLM().cuda().to(torch.bfloat16)
    sync_mxfp4(model)                                  # build the FP4 weight caches
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, fused=True)
    ids = torch.randint(0, 32768, (8, 257), device="cuda")   # 8 x 256 inputs + targets
    for step in range(args.steps):
        logits = model(ids[:, :-1])
        loss = F.cross_entropy(logits.float().flatten(0, 1), ids[:, 1:].flatten())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sync_mxfp4(model)                              # after every optimizer step
        if step % 5 == 0 or step == args.steps - 1:
            print(f"step {step:3d}  loss {loss.item():.4f}")


if __name__ == "__main__":
    main()
