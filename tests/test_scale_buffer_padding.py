# Copyright (c) 2026 Moiz Yousufi
# SPDX-License-Identifier: Apache-2.0

"""The TMEM scale buffer must be zeroed, because its tail is never written.

`quantize_dual_output` sizes its swizzled scale buffers in whole 128-row blocks
(`n_row_blocks = ceil(rows / 128)`). When the row count is not a multiple of 128
the tail of the final block is never written by the kernel, but CUTLASS still
reads scales for the padded rows of its tile. An uninitialised byte of 255 is
**NaN** in E8M0, and it propagates into the accumulator: whole rows of the result
come back NaN.

This is worth a dedicated test because of how it hid. Every fixed-shape test in
this suite happens to use a row count that is a multiple of 128, where the buffer
is exactly covered and nothing is ever read uninitialised. It surfaced only when
a real transformer ran a 64-token step -- half a block -- and returned NaN
gradients for three of its weight matrices.

Token counts that are not multiples of 128 are completely ordinary (batch 2 x
seq 32, batch 6 x seq 64, gradient accumulation micro-batches), so this would
have corrupted a large fraction of real training configurations.
"""

import pytest
import torch

from mxfp4_llm.backends.blackwell import quantize_dual_output, _load_cuda_kernels

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(),
                                reason="needs a Blackwell GPU")

E8M0_NAN = 255


@pytest.mark.parametrize("rows", [32, 64, 96, 160, 224, 288])
def test_scale_bytes_are_never_the_e8m0_nan_code(rows):
    """No byte of either scale buffer may be 255, including the unwritten tail."""
    torch.manual_seed(0)
    x = torch.randn(rows, 256, device="cuda", dtype=torch.bfloat16)
    _, scales_a, _, scales_b = quantize_dual_output(x, stoch_A=False, stoch_B=False)
    for name, s in (("scales_A", scales_a), ("scales_B", scales_b)):
        n_nan = (s == E8M0_NAN).sum().item()
        assert n_nan == 0, (
            f"{name} at rows={rows} contains {n_nan} bytes equal to {E8M0_NAN}, "
            f"which is NaN in E8M0 and will poison the GEMM accumulator")


@pytest.mark.parametrize("rows", [64, 96, 160, 224])
def test_gemm_on_partial_scale_blocks_is_finite(rows):
    """End to end: a row count that half-fills a scale block must not yield NaN.

    Uses the raw kernel rather than a layer so a failure points at the quantize
    and GEMM pair rather than at autograd.
    """
    torch.manual_seed(0)
    k = _load_cuda_kernels()
    K, N = 256, 512
    a = torch.randn(rows, K, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(N, K, device="cuda", dtype=torch.bfloat16)
    qa, sa, _, _ = quantize_dual_output(a, stoch_A=False, stoch_B=False)
    qb, sb, _, _ = quantize_dual_output(b, stoch_A=False, stoch_B=False)
    out = k.fp4_gemm(qa, qb, sa, sb, rows, K, N).float()
    assert torch.isfinite(out).all(), (
        f"fp4_gemm produced {out.isnan().sum().item()} NaN and "
        f"{out.isinf().sum().item()} Inf at rows={rows}")


@pytest.mark.parametrize("batch", [64, 96, 160])
def test_linear_backward_is_finite_on_partial_blocks(batch):
    """The path that actually failed: grad_weight through MXFP4Linear.

    grad_weight's GEMM reduces over the batch, so a batch that half-fills a
    scale block is exactly the case that returned NaN rows.
    """
    from mxfp4_llm.nn.linear import mxfp4_gelu_mlp

    torch.manual_seed(0)
    fc1, fc2 = mxfp4_gelu_mlp(256, 768, bias=False, round_mode="stochastic",
                              device="cuda")
    fc1.sync_weights()
    fc2.sync_weights()
    x = torch.randn(batch, 256, device="cuda", dtype=torch.bfloat16,
                    requires_grad=True)
    y = fc2(fc1(x))
    y.backward(torch.randn_like(y))
    for name, t in (("fc1.weight.grad", fc1.weight.grad),
                    ("fc2.weight.grad", fc2.weight.grad),
                    ("x.grad", x.grad)):
        assert torch.isfinite(t).all(), (
            f"{name} has {t.isnan().sum().item()} NaN at batch={batch}")
