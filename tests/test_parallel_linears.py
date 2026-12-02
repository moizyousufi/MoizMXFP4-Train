# Copyright (c) 2026 Moiz Yousufi
# SPDX-License-Identifier: Apache-2.0

"""MXFP4ParallelLinears must compute the member layers' math.

With nearest rounding everything is deterministic, so:
  * forward outputs and each member's grad_weight are bit-identical to the
    separate layers (no MX block straddles a member boundary);
  * grad_input differs only by BF16 rounding: the fused GEMM sums the Q/K/V
    contributions in its FP32 accumulator, while the separate path adds three
    BF16 results in BF16.
"""

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _layers(outs, K, round_mode, seed=0):
    from mxfp4_llm.nn.linear import MXFP4Linear
    torch.manual_seed(seed)
    return [MXFP4Linear(K, n, bias=False, round_mode=round_mode, device="cuda")
            for n in outs]


@pytest.mark.parametrize("outs", [(256, 64, 64), (512, 128, 128)])
def test_matches_separate_layers(outs):
    from mxfp4_llm.nn.linear import MXFP4ParallelLinears, mxfp4_parallel_linears
    K, M = 256, 512
    sep = _layers(outs, K, "nearest")
    fus = _layers(outs, K, "nearest")
    for a, b in zip(sep, fus):
        b.weight.data.copy_(a.weight.data)
    group = MXFP4ParallelLinears(fus)

    torch.manual_seed(1)
    x = torch.randn(4, M // 4, K, device="cuda", dtype=torch.bfloat16)
    xa = x.clone().requires_grad_(True)
    xb = x.clone().requires_grad_(True)
    ya = mxfp4_parallel_linears(xa, sep)
    yb = group(xb)
    for p, q in zip(ya, yb):
        assert torch.equal(p, q)

    gs = [torch.randn_like(p) for p in ya]
    torch.autograd.backward(ya, gs)
    torch.autograd.backward(yb, gs)
    for a, b in zip(sep, fus):
        assert torch.equal(a.weight.grad, b.weight.grad)
        assert b.weight.grad.is_contiguous()

    # grad_input: same FP4 operands, different accumulation (FP32 across all
    # members vs three BF16 results added in BF16), so equal to BF16 rounding.
    scale = xa.grad.float().abs().max()
    assert (xa.grad.float() - xb.grad.float()).abs().max() <= 2 ** -6 * scale


def test_members_are_owned_and_synced_once():
    from mxfp4_llm.nn.linear import MXFP4ParallelLinears
    layers = _layers((128, 64, 64), 128, "stochastic")
    group = MXFP4ParallelLinears(layers)
    with pytest.raises(RuntimeError, match="ParallelLinears group"):
        layers[0](torch.randn(32, 128, device="cuda", dtype=torch.bfloat16))
    for layer in layers:
        layer.sync_weights()
    assert group._weight_quantized
    assert all(layer._weight_fp4_packed is None for layer in layers)
    # Not a registered submodule of its members: parameters and traversal unchanged.
    assert all(dict(layer.named_modules()).keys() == {""} for layer in layers)

    # A training step updates the member weights; the group cache must follow.
    x = torch.randn(64, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    before = group(x)[0].detach().clone()
    with torch.no_grad():
        layers[0].weight.mul_(-1)
    layers[0].sync_weights()
    after = group(x)[0].detach()
    assert torch.equal(after, -before)
