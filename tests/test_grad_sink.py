# Copyright (c) 2026 Moiz Yousufi
# SPDX-License-Identifier: Apache-2.0

"""Gradient accumulation inside the grad_weight GEMM.

``fp4_gemm(..., out=, beta=)`` writes a product into an existing buffer or adds
it to the buffer's contents in the epilogue. With a gradient sink
(``attach_grad_sinks``) and ``set_grad_sink_mode``, a layer's grad_weight goes
straight into ``weight.grad`` that way and autograd accumulates nothing.

What must hold:
  * ``out=`` with beta = 0 is the plain product, byte for byte;
  * beta = 1 is the product added to the buffer before a single BF16 rounding,
    so it is within one BF16 ulp of rounding the product and then adding;
  * one micro-batch under "assign" equals autograd's gradient exactly, for a
    plain layer, the fused GELU pair and a fused Q/K/V group;
  * several micro-batches ("assign", then "add") match autograd's accumulated
    gradient to BF16 rounding;
  * a weight that also receives gradient through autograd (a tied embedding
    upstream of the layer) ends with both contributions;
  * the same sequence captured in a CUDA graph replays to the same gradients.
"""

import pytest
import torch
import torch.nn.functional as F

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

BF = torch.bfloat16


def _kernels():
    from mxfp4_llm.backends.blackwell import _load_cuda_kernels
    return _load_cuda_kernels()


@pytest.fixture(autouse=True)
def _restore_mode():
    from mxfp4_llm.nn.linear import set_grad_sink_mode
    yield
    set_grad_sink_mode(None)


def _ulp(t):
    """BF16 unit in the last place of each element of an f32 tensor."""
    return torch.ldexp(torch.ones_like(t), torch.frexp(t.abs())[1] - 8)


def _operands(M=1024, K=512, N=256, seed=0):
    from mxfp4_llm.backends.blackwell import quantize_dual_output
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(M, K, device="cuda", generator=g).to(BF)
    w = (torch.randn(N, K, device="cuda", generator=g) / K ** 0.5).to(BF)
    xa, sxa, _, _ = quantize_dual_output(x, stoch_A=False, stoch_B=False)
    wa, swa, _, _ = quantize_dual_output(w, stoch_A=False, stoch_B=False)
    return (xa, wa, sxa, swa, M, K, N), g


def test_out_buffer_is_the_plain_product():
    k = _kernels()
    args, _ = _operands()
    ref = k.fp4_gemm(*args)
    buf = torch.full_like(ref, float("nan"))
    ret = k.fp4_gemm(*args, out=buf)
    assert ret.data_ptr() == buf.data_ptr()
    assert torch.equal(buf, ref)


def test_beta_accumulates_before_rounding():
    k = _kernels()
    args, g = _operands()
    ref = k.fp4_gemm(*args).float()
    base = torch.randn(ref.shape, device="cuda", generator=g).to(BF)
    acc = base.clone()
    k.fp4_gemm(*args, out=acc, beta=1.0)
    two_step = base.float() + ref                    # exact sum of the two BF16 values
    # acc = BF16(base + exact product); the product's own rounding (<= 1/2 ulp
    # of the product) is the only thing the two can differ by, plus acc's.
    tol = 0.5 * _ulp(ref) + 0.5 * _ulp(acc.float()) + 1e-30
    assert ((acc.float() - two_step).abs() <= tol * 1.001).all()
    assert not torch.equal(acc, base)

    three = base.clone()
    for _ in range(3):
        k.fp4_gemm(*args, out=three, beta=1.0)
    want = base.float() + 3 * ref
    assert ((three.float() - want).abs() <= 3 * (_ulp(want) + _ulp(ref))).all()


def test_beta_needs_a_valid_buffer():
    k = _kernels()
    args, _ = _operands()
    M, N = args[4], args[6]
    with pytest.raises(RuntimeError, match="out"):
        k.fp4_gemm(*args, beta=1.0)
    with pytest.raises(RuntimeError, match="BF16"):
        k.fp4_gemm(*args, out=torch.zeros(M, N, device="cuda"))
    with pytest.raises(RuntimeError, match=r"\[M, N\]"):
        k.fp4_gemm(*args, out=torch.zeros(N, M, device="cuda", dtype=BF))
    with pytest.raises(RuntimeError, match=r"\[M, N\]"):
        k.fp4_gemm(*args, out=torch.zeros(M, 2 * N, device="cuda", dtype=BF)[:, ::2])


# ---------------------------------------------------------------------------
# Layers
# ---------------------------------------------------------------------------

def _mlp(H=256, F_=1024, seed=0):
    from mxfp4_llm.nn.linear import mxfp4_gelu_mlp
    torch.manual_seed(seed)
    fc1, fc2 = mxfp4_gelu_mlp(H, F_, bias=False, round_mode="nearest")
    return fc1.cuda(), fc2.cuda()


def _batches(n, rows, H, seed=1):
    g = torch.Generator(device="cuda").manual_seed(seed)
    return [torch.randn(rows, H, device="cuda", generator=g).to(BF) for _ in range(n)]


def _run(layers, forward, batches, sink):
    """Accumulated weight gradients over the micro-batches, as f32 copies."""
    from mxfp4_llm.nn.linear import attach_grad_sinks, detach_grad_sinks, set_grad_sink_mode
    owner = torch.nn.ModuleList(layers)
    for p in owner.parameters():
        p.grad = None
    if sink:
        attach_grad_sinks(owner)
    else:
        detach_grad_sinks(owner)
    for i, x in enumerate(batches):
        if sink:
            set_grad_sink_mode("assign" if i == 0 else "add")
        x = x.clone().requires_grad_(True)       # an MLP's input carries a gradient
        forward(x).float().pow(2).mean().backward()
    set_grad_sink_mode(None)
    grads = [layer.weight.grad.float().clone() for layer in layers]
    detach_grad_sinks(owner)
    return grads


def test_single_microbatch_is_autograds_gradient():
    fc1, fc2 = _mlp()
    batches = _batches(1, 256, 256)
    fwd = lambda x: fc2(fc1(x))
    ref = _run([fc1, fc2], fwd, batches, sink=False)
    got = _run([fc1, fc2], fwd, batches, sink=True)
    for r, g in zip(ref, got):
        assert r.abs().max() > 0
        assert torch.equal(r, g)


def test_sink_overwrites_stale_gradients():
    """"assign" must not need zeroed buffers: the previous step's gradients
    are simply replaced."""
    from mxfp4_llm.nn.linear import attach_grad_sinks, set_grad_sink_mode
    fc1, fc2 = _mlp()
    owner = torch.nn.ModuleList([fc1, fc2])
    (x,) = _batches(1, 256, 256)
    ref = _run([fc1, fc2], lambda t: fc2(fc1(t)), [x], sink=False)
    for p in owner.parameters():
        p.grad = None
    attach_grad_sinks(owner)
    for p in owner.parameters():
        p.grad.fill_(123.0)
    set_grad_sink_mode("assign")
    fc2(fc1(x.clone().requires_grad_(True))).float().pow(2).mean().backward()
    assert torch.equal(fc1.weight.grad.float(), ref[0])
    assert torch.equal(fc2.weight.grad.float(), ref[1])


def _rounding_bound(layers, fwd, batches):
    """Per layer, how far two BF16 accumulations of the same micro-batch
    gradients can drift apart: every partial sum is bounded by the sum of the
    contributions' magnitudes, and each of the n additions rounds twice on
    autograd's path (product, then sum) and once on the sink's."""
    per = [_run(layers, fwd, [b], sink=False) for b in batches]
    bounds = []
    for j in range(len(layers)):
        scale = sum(p[j].abs() for p in per)
        bounds.append(2 * len(batches) * _ulp(scale) + 1e-30)
    return bounds


def test_accumulation_matches_autograd():
    fc1, fc2 = _mlp()
    batches = _batches(4, 256, 256)
    fwd = lambda x: fc2(fc1(x))
    ref = _run([fc1, fc2], fwd, batches, sink=False)
    got = _run([fc1, fc2], fwd, batches, sink=True)
    for r, g, tol in zip(ref, got, _rounding_bound([fc1, fc2], fwd, batches)):
        assert ((r - g).abs() <= tol).all()
        cos = F.cosine_similarity(r.flatten(), g.flatten(), dim=0).item()
        assert cos > 0.99999


def test_parallel_group_shares_one_sink():
    from mxfp4_llm.nn.linear import MXFP4Linear, MXFP4ParallelLinears
    torch.manual_seed(3)
    K, outs = 256, (256, 64, 64)
    layers = [MXFP4Linear(K, o, bias=False, round_mode="nearest").cuda() for o in outs]
    group = MXFP4ParallelLinears(layers)
    fwd = lambda x: torch.cat(group(x), dim=-1)
    batches = _batches(3, 256, K)
    ref = _run(layers, fwd, batches[:1], sink=False)
    got = _run(layers, fwd, batches[:1], sink=True)
    for r, g in zip(ref, got):
        assert r.abs().max() > 0 and torch.equal(r, g)
    ref = _run(layers, fwd, batches, sink=False)
    got = _run(layers, fwd, batches, sink=True)
    for r, g, tol in zip(ref, got, _rounding_bound(layers, fwd, batches)):
        assert ((r - g).abs() <= tol).all()


def test_group_sink_is_one_buffer_with_member_views():
    from mxfp4_llm.nn.linear import MXFP4Linear, MXFP4ParallelLinears, attach_grad_sinks
    layers = [MXFP4Linear(128, o, bias=False).cuda() for o in (128, 32, 32)]
    group = MXFP4ParallelLinears(layers)
    owner = torch.nn.ModuleList(layers)
    assert attach_grad_sinks(owner) == 1
    sink = group._grad_sink
    assert tuple(sink.shape) == (192, 128)
    row = 0
    for layer in layers:
        assert layer.weight.grad.data_ptr() == sink[row:row + layer.out_features].data_ptr()
        row += layer.out_features

    # A caller's flat gradient buffer (data-parallel all-reduce) is kept as is.
    for p in owner.parameters():
        p.grad = None
    flat = torch.zeros(192 * 128 + 7, device="cuda", dtype=BF)
    off = 7
    for layer in layers:
        n = layer.weight.numel()
        layer.weight.grad = flat[off:off + n].view_as(layer.weight)
        off += n
    assert attach_grad_sinks(owner) == 1
    assert group._grad_sink.data_ptr() == flat[7:].data_ptr()
    assert tuple(group._grad_sink.shape) == (192, 128)


def test_tied_weight_keeps_both_contributions():
    """An LM head whose weight is also an embedding table upstream."""
    from mxfp4_llm.nn.linear import (MXFP4Linear, attach_grad_sinks, detach_grad_sinks,
                                     set_grad_sink_mode)
    torch.manual_seed(5)
    V, H = 512, 256
    head = MXFP4Linear(H, V, bias=False, round_mode="nearest").cuda()
    ids = torch.randint(0, V, (3, 256), device="cuda")

    def loss(i):
        h = F.embedding(i, head.weight)              # the tied use, upstream
        return head(torch.tanh(h)).float().pow(2).mean()

    head.weight.grad = None
    for i in ids:
        loss(i).backward()
    ref = head.weight.grad.float().clone()

    head.weight.grad = None
    attach_grad_sinks(head)
    for n, i in enumerate(ids):
        set_grad_sink_mode("assign" if n == 0 else "add")
        loss(i).backward()
    got = head.weight.grad.float()
    assert head.weight.grad.data_ptr() == head._grad_sink.data_ptr()
    # Six BF16 additions per path (three GEMM products, three embedding
    # gradients); bound their rounding by the largest value either path holds.
    scale = torch.maximum(ref.abs(), got.abs()).max()
    assert ((ref - got).abs() <= 12 * _ulp(scale)).all()
    assert F.cosine_similarity(ref.flatten(), got.flatten(), dim=0).item() > 0.9999
    detach_grad_sinks(head)


def test_guards():
    from mxfp4_llm.nn.linear import (MXFP4Linear, attach_grad_sinks, check_grad_sinks,
                                     set_grad_sink_mode)
    a = MXFP4Linear(128, 128, bias=False).cuda()
    b = MXFP4Linear(128, 128, bias=False).cuda()
    b.weight = a.weight
    with pytest.raises(ValueError, match="shared"):
        attach_grad_sinks(torch.nn.ModuleList([a, b]))
    with pytest.raises(ValueError):
        set_grad_sink_mode("accumulate")

    c = MXFP4Linear(128, 128, bias=False).cuda()
    attach_grad_sinks(c)
    check_grad_sinks(c)
    c.weight.grad = None                              # zero_grad(set_to_none=True)
    with pytest.raises(RuntimeError, match="sink"):
        check_grad_sinks(c)


def test_default_mode_is_untouched_by_an_attached_sink():
    """With the mode at None a sink is inert: autograd accumulates as before."""
    from mxfp4_llm.nn.linear import attach_grad_sinks
    fc1, fc2 = _mlp(seed=7)
    batches = _batches(2, 256, 256, seed=8)
    fwd = lambda x: fc2(fc1(x))
    ref = _run([fc1, fc2], fwd, batches, sink=False)
    owner = torch.nn.ModuleList([fc1, fc2])
    for p in owner.parameters():
        p.grad = None
    attach_grad_sinks(owner)                           # zeros, mode stays None
    for x in batches:
        fwd(x.clone().requires_grad_(True)).float().pow(2).mean().backward()
    for layer, r in zip((fc1, fc2), ref):
        assert torch.equal(layer.weight.grad.float(), r)


def test_cuda_graph_replays_assign_then_add():
    from mxfp4_llm.nn.linear import attach_grad_sinks, detach_grad_sinks, set_grad_sink_mode
    fc1, fc2 = _mlp(seed=11)
    owner = torch.nn.ModuleList([fc1, fc2])
    for layer in owner:
        layer.reuse_weight_cache = True
    static = torch.stack(_batches(3, 256, 256, seed=12))
    fwd = lambda x: fc2(fc1(x))

    def body():
        for i in range(static.shape[0]):
            set_grad_sink_mode("assign" if i == 0 else "add")
            fwd(static[i].clone().requires_grad_(True)).float().pow(2).mean().backward()

    for p in owner.parameters():
        p.grad = None
    attach_grad_sinks(owner)
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        body()                                         # warm-up outside the capture
    torch.cuda.current_stream().wait_stream(side)
    torch.cuda.synchronize()
    eager = [layer.weight.grad.float().clone() for layer in owner]

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        body()
    for _ in range(2):                                 # stale gradients must not matter
        for layer in owner:
            layer.weight.grad.fill_(7.0)
        graph.replay()
        torch.cuda.synchronize()
        for layer, e in zip(owner, eager):
            assert torch.equal(layer.weight.grad.float(), e)

    static.copy_(torch.stack(_batches(3, 256, 256, seed=13)))
    graph.replay()
    torch.cuda.synchronize()
    replayed = [layer.weight.grad.float().clone() for layer in owner]
    body()
    torch.cuda.synchronize()
    for layer, r in zip(owner, replayed):
        assert torch.equal(layer.weight.grad.float(), r)
    detach_grad_sinks(owner)
