# Copyright (c) 2026 Moiz Yousufi
# SPDX-License-Identifier: Apache-2.0

"""A layer's backward frees what its forward saved as soon as it has run, and
its forward keeps the 16-bit input only where backward reads it.

What backward needs from the forward pass is the FP4 copy of the input (for
grad_weight) and, under GELU fusion, the pre-activation. They go through
save_for_backward, so autograd releases them node by node, the way it releases
a BF16 layer's activations. Kept as plain ctx attributes they lived until the
whole graph was freed: memory did not fall as the backward pass went on, a
layer's backward peaked 17-19% above its BF16 counterpart's, and MXFP4 ran out
of memory before BF16 on long sequences (one 262144-token sequence through a
4-layer model fit a 24 GB GPU in BF16 and not in MXFP4).

Lifetimes only: the values are the ones the old code used, which the last test
holds by repeating a backward under retain_graph.
"""

import pytest
import torch

from mxfp4_llm.backends.blackwell import _HAS_NATIVE
from mxfp4_llm.nn.linear import MXFP4Linear

pytestmark = pytest.mark.skipif(not (torch.cuda.is_available() and _HAS_NATIVE),
                                reason="needs a Blackwell GPU and the native extension")

N, H, FFN = 16384, 1024, 4096
MB = 2 ** 20


def _layer(i, o, **kw):
    torch.manual_seed(0)
    layer = MXFP4Linear(i, o, bias=False, round_mode="nearest", device="cuda", **kw)
    layer.sync_weights()
    return layer


def _allocated():
    torch.cuda.synchronize()
    return torch.cuda.memory_allocated()


def test_plain_linear_keeps_the_fp4_copy_not_the_bf16_input():
    """With FP4 grad_weight the node needs the input only as FP4: dropping the
    caller's reference to a 16-bit activation frees it, and backward still has
    what it reads."""
    layer = _layer(H, FFN)
    leaf = torch.randn(N, H, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    grad = torch.randn(N, FFN, device="cuda", dtype=torch.bfloat16)

    (g_ref,) = torch.autograd.grad(layer(leaf * 1), leaf, grad)      # input alive throughout

    x = leaf * 1                                                     # an activation: nothing else holds it
    y = layer(x)
    before = _allocated()
    nbytes = x.numel() * 2
    del x
    assert before - _allocated() >= 0.9 * nbytes                     # the layer was not what kept it
    (g,) = torch.autograd.grad(y, leaf, grad)
    assert torch.equal(g, g_ref)


def test_mlp_pair_memory_falls_during_the_backward_pass():
    """fc1 -> GELU -> fc2 as the fused pair the model uses. After backward,
    with the output (and so the graph) still referenced, the pre-activation
    and both FP4 input copies are gone."""
    fc1 = _layer(H, FFN, grad_through_gelu=True)
    fc2 = _layer(FFN, H, gelu_input=True, gelu_input_chain=False)
    leaf = torch.randn(N, H, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    grad = torch.randn(N, H, device="cuda", dtype=torch.bfloat16)
    for _ in range(2):                                               # warm workspaces
        fc2(fc1(leaf * 1)).backward(grad)
        leaf.grad = fc1.weight.grad = fc2.weight.grad = None

    base = _allocated()
    y = fc2(fc1(leaf * 1))
    held = _allocated() - base
    pre_activation = N * FFN * 2
    fp4_copies = (N * H + N * FFN) // 2
    assert held >= y.numel() * 2 + pre_activation + fp4_copies       # the forward does keep them

    y.backward(grad)
    left = _allocated() - base                                       # y, its graph object and three gradients
    gradients = (leaf.numel() + fc1.weight.numel() + fc2.weight.numel()) * 2
    assert left <= y.numel() * 2 + gradients + 8 * MB, (held / MB, left / MB)
    assert held - left >= 0.9 * (pre_activation + fp4_copies) - gradients


def test_retain_graph_still_keeps_them():
    """Released by autograd, not by the layer: under retain_graph they stay,
    and a second backward gives the first one's gradients."""
    fc1 = _layer(H, FFN, grad_through_gelu=True)
    fc2 = _layer(FFN, H, gelu_input=True, gelu_input_chain=False)
    leaf = torch.randn(1024, H, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    grad = torch.randn(1024, H, device="cuda", dtype=torch.bfloat16)
    y = fc2(fc1(leaf * 1))
    params = (leaf, fc1.weight, fc2.weight)
    first = torch.autograd.grad(y, params, grad, retain_graph=True)
    second = torch.autograd.grad(y, params, grad)
    for a, b in zip(first, second):
        assert torch.equal(a, b)
    with pytest.raises(RuntimeError):
        torch.autograd.grad(y, params, grad)
