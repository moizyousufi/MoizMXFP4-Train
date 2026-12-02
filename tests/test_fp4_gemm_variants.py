# Copyright (c) 2026 Moiz Yousufi
# SPDX-License-Identifier: Apache-2.0

"""The selectable builds of the FP4 GEMM kernel (fp4_gemm_set_variant).

On data-center Blackwell the same GEMM exists with different footprints on the
SM: with or without the source-operand (C) path, with the TMA epilogue or the
direct one, with a fixed or a filled pipeline, with the dynamic or the static
tile scheduler. They share the main loop and the FP32 -> BF16 conversion, so
every variant must produce the default kernel's output bit for bit -- the plain
product and the accumulating one (beta = 1).

Consumer Blackwell has a single kernel: only "default" is accepted there, and
the equality checks are skipped.
"""

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

BF = torch.bfloat16
VARIANTS = ["nosrc", "lean4", "lean8", "direct", "lean8s", "lean6s", "directs", "nosrcd"]


def _kernels():
    from mxfp4_llm.backends.blackwell import _load_cuda_kernels
    return _load_cuda_kernels()


def _datacenter():
    return torch.cuda.get_device_capability()[0] == 10


@pytest.fixture(autouse=True)
def _restore_variant():
    yield
    _kernels().fp4_gemm_set_variant("default")


def _operands(M, K, N, seed=0):
    from mxfp4_llm.backends.blackwell import quantize_dual_output
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(M, K, device="cuda", generator=g).to(BF)
    w = (torch.randn(N, K, device="cuda", generator=g) / K ** 0.5).to(BF)
    xa, sxa, _, _ = quantize_dual_output(x, stoch_A=False, stoch_B=False)
    wa, swa, _, _ = quantize_dual_output(w, stoch_A=False, stoch_B=False)
    return (xa, wa, sxa, swa, M, K, N), g


def test_selector():
    k = _kernels()
    assert k.fp4_gemm_variant() == "default"
    with pytest.raises(RuntimeError, match="unknown variant"):
        k.fp4_gemm_set_variant("fastest")
    if _datacenter():
        for name in VARIANTS:
            k.fp4_gemm_set_variant(name)
            assert k.fp4_gemm_variant() == name
    else:
        for name in VARIANTS:
            with pytest.raises(RuntimeError, match="consumer Blackwell"):
                k.fp4_gemm_set_variant(name)
        assert k.fp4_gemm_variant() == "default"
    k.fp4_gemm_set_variant("default")
    assert k.fp4_gemm_variant() == "default"


# Shapes that exercise a partial last tile in each dimension as well as whole
# 256x256 tiles, a shallow K and a deep one.
SHAPES = [(1024, 512, 768), (2048, 4096, 1024), (416, 1024, 608), (4096, 256, 2048)]


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("shape", SHAPES, ids=lambda s: "x".join(map(str, s)))
def test_variant_equals_default(variant, shape):
    if not _datacenter():
        pytest.skip("variants exist on data-center Blackwell (sm_100a) only")
    k = _kernels()
    args, g = _operands(*shape)
    M, N = shape[0], shape[2]
    k.fp4_gemm_set_variant("default")
    ref = k.fp4_gemm(*args)
    base = torch.randn(M, N, device="cuda", generator=g).to(BF)
    ref_acc = base.clone()
    k.fp4_gemm(*args, out=ref_acc, beta=1.0)
    assert ref.float().abs().max() > 0 and torch.isfinite(ref.float()).all()

    k.fp4_gemm_set_variant(variant)
    got = k.fp4_gemm(*args)
    assert torch.equal(got, ref)
    buf = torch.full_like(ref, float("nan"))
    k.fp4_gemm(*args, out=buf)                       # beta = 0 must not read the buffer
    assert torch.equal(buf, ref)
    acc = base.clone()
    k.fp4_gemm(*args, out=acc, beta=1.0)
    assert torch.equal(acc, ref_acc)


@pytest.mark.parametrize("variant", VARIANTS)
def test_variant_trains_a_layer_like_default(variant):
    """Forward, grad_input and grad_weight through MXFP4Linear, with and
    without a gradient sink, against the default kernel."""
    if not _datacenter():
        pytest.skip("variants exist on data-center Blackwell (sm_100a) only")
    from mxfp4_llm.nn.linear import (MXFP4Linear, attach_grad_sinks, detach_grad_sinks,
                                     set_grad_sink_mode)
    k = _kernels()
    torch.manual_seed(0)
    layer = MXFP4Linear(512, 1024, bias=False, round_mode="nearest").cuda()
    xs = [torch.randn(1024, 512, device="cuda").to(BF) for _ in range(2)]

    def run(sink):
        layer.weight.grad = None
        (attach_grad_sinks if sink else detach_grad_sinks)(layer)
        outs = []
        for i, x in enumerate(xs):
            if sink:
                set_grad_sink_mode("assign" if i == 0 else "add")
            inp = x.clone().requires_grad_(True)
            y = layer(inp)
            y.float().pow(2).mean().backward()
            outs += [y.detach().clone(), inp.grad.clone()]
        set_grad_sink_mode(None)
        outs.append(layer.weight.grad.clone())
        detach_grad_sinks(layer)
        return outs

    for sink in (False, True):
        k.fp4_gemm_set_variant("default")
        ref = run(sink)
        k.fp4_gemm_set_variant(variant)
        got = run(sink)
        for r, g_ in zip(ref, got):
            assert torch.equal(r, g_)
