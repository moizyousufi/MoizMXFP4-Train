# Copyright (c) 2026 Moiz Yousufi
# SPDX-License-Identifier: Apache-2.0

"""Shared Q/K/V input quantization preserves the independent linear operators."""

from unittest.mock import patch

import pytest
import torch

import mxfp4_llm.nn.linear as linear


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("requires_input_grad", [False, True])
@pytest.mark.parametrize("strided", [False, True])
@pytest.mark.parametrize("bias", [False, True])
def test_shared_outputs_and_gradients_match(requires_input_grad, strided, bias):
    torch.manual_seed(42)
    layers = torch.nn.ModuleList([
        linear.MXFP4Linear(128, n, bias=bias, device="cuda") for n in (128, 64, 64)
    ])
    reference = torch.nn.ModuleList([
        linear.MXFP4Linear(128, n, bias=bias, device="cuda") for n in (128, 64, 64)
    ])
    with torch.no_grad():
        for a, b in zip(layers, reference):
            b.weight.copy_(a.weight)
            if bias:
                b.bias.copy_(a.bias)
    for layer in (*layers, *reference):
        layer.sync_weights()
    x = torch.randn(2, 32, 256 if strided else 128, device="cuda", dtype=torch.bfloat16)
    if strided:
        x = x[..., ::2]
    x.requires_grad_(requires_input_grad)
    y = x.detach().clone().requires_grad_(requires_input_grad)
    quantize = linear.quantize_dual_output
    with patch.object(linear, "quantize_dual_output", wraps=quantize) as calls:
        outputs = linear.mxfp4_parallel_linears(x, layers)
        assert calls.call_count == 1
    expected = tuple(layer(y) for layer in reference)
    for a, b in zip(outputs, expected):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    gradients = tuple(torch.randn_like(a) for a in outputs)
    # Unused nearest-mode RNG draws differ in forward; isolate backward seeds.
    torch.manual_seed(19)
    torch.autograd.backward(outputs, gradients)
    torch.manual_seed(19)
    torch.autograd.backward(expected, gradients)
    for a, b in zip(layers.parameters(), reference.parameters()):
        torch.testing.assert_close(a.grad, b.grad, rtol=0, atol=0)
    if requires_input_grad:
        torch.testing.assert_close(x.grad, y.grad, rtol=0, atol=0)
    # There is no stale cache shared with a later invocation.
    z = x.detach() * 2
    for a, b in zip(linear.mxfp4_parallel_linears(z, layers), (m(z) for m in reference)):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_cpu_linears_use_their_regular_forward():
    layers = [torch.nn.Linear(8, n) for n in (8, 4, 4)]
    x = torch.randn(2, 8)
    for a, b in zip(linear.mxfp4_parallel_linears(x, layers), (m(x) for m in layers)):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("case", ["partial_batch", "gelu", "pre_hook"])
def test_unsupported_case_uses_independent_path(case):
    layers = torch.nn.ModuleList([
        linear.MXFP4Linear(128, 64, device="cuda", gelu_input=case == "gelu")
        for _ in range(3)
    ])
    if case == "pre_hook":
        layers[0].register_forward_pre_hook(lambda module, args: (args[0] * 2,))
    for layer in layers:
        layer.sync_weights()
    x = torch.randn(33 if case == "partial_batch" else 64, 128,
                    device="cuda", dtype=torch.bfloat16)
    for a, b in zip(linear.mxfp4_parallel_linears(x, layers), (m(x) for m in layers)):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
