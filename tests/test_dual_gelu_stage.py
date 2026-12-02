# Copyright (c) 2026 Moiz Yousufi
# SPDX-License-Identifier: Apache-2.0

"""The BF16-staged fused-GELU dual quantizer (MXFP4_GELU_STAGE=bf16).

It evaluates the activation with the f32 functions the default kernel uses,
rounds each result to BF16 into the staged tile, and from there runs the plain
kernel's packed phases. Its definition is therefore

    quantize_dual_output(BF16(f(x)))            (the plain kernel)

and that is what is pinned here, byte for byte, in every mode: GELU forward
and backward, exact and tanh.approx evaluation, nearest and stochastic
rounding. `dual_act_reference` returns BF16(f(x)) from the same device code.

Against the default f32 staging the two differ only where rounding f(x) to
BF16 crosses an FP4 decision boundary: a fraction of a percent of the codes,
each to a neighbouring code. Shapes the 128x128 tile does not cover keep the
f32 kernel.
"""

import numpy as np
import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

BF = torch.bfloat16
# E2M1 magnitude index of each 3-bit code value: neighbours differ by one.
_ORDER = {0.0: 0, 0.5: 1, 1.0: 2, 1.5: 3, 2.0: 4, 3.0: 5, 4.0: 6, 6.0: 7}
_MAG = np.array([0., .5, 1., 1.5, 2., 3., 4., 6.])


def _kernels():
    from mxfp4_llm.backends.blackwell import _load_cuda_kernels
    return _load_cuda_kernels()


@pytest.fixture(autouse=True)
def _restore_selection():
    yield
    k = _kernels()
    k.dual_set_kernel(0)
    k.dual_set_sr(-1)
    k.dual_set_gelu(-1)
    k.dual_set_gelu_stage(-1)


def _data(M=512, N=1024, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = (torch.randn(M, N, device="cuda", generator=g) * 1.5).to(BF)
    grad = (torch.randn(M, N, device="cuda", generator=g) * 1e-3).to(BF)
    return x, grad


def _fused(stage, x, pre=None, stoch=False, seed=None):
    from mxfp4_llm.backends.blackwell import quantize_dual_output
    _kernels().dual_set_gelu_stage(stage)
    if pre is None:
        out = quantize_dual_output(x, stoch_A=False, stoch_B=False, gelu=True)
    else:
        out = quantize_dual_output(x, stoch_A=stoch, stoch_B=stoch, gelu_bwd_pre=pre, seed=seed)
    torch.cuda.synchronize()
    return out


def _sr_modes():
    k = _kernels()
    modes = [0]
    try:
        k.dual_set_sr(1)
        modes.append(1)
    except RuntimeError:
        pass
    k.dual_set_sr(-1)
    return modes


@pytest.mark.parametrize("gelu_mode", [0, 1], ids=["exact", "fast"])
def test_forward_is_plain_quantization_of_the_bf16_activation(gelu_mode):
    from mxfp4_llm.backends.blackwell import quantize_dual_output
    k = _kernels()
    k.dual_set_gelu(gelu_mode)
    x, _ = _data()
    got = _fused(1, x)
    assert k.dual_gelu_stage() == 1
    want = quantize_dual_output(k.dual_act_reference(x), stoch_A=False, stoch_B=False)
    for g, w in zip(got, want):
        assert torch.equal(g, w)


@pytest.mark.parametrize("gelu_mode", [0, 1], ids=["exact", "fast"])
@pytest.mark.parametrize("stoch", [False, True], ids=["nearest", "stochastic"])
def test_backward_is_plain_quantization_of_the_bf16_gradient(gelu_mode, stoch):
    from mxfp4_llm.backends.blackwell import quantize_dual_output
    k = _kernels()
    k.dual_set_gelu(gelu_mode)
    x, grad = _data(seed=1)
    for sr in (_sr_modes() if stoch else [0]):
        k.dual_set_sr(sr)
        seed = 4321 if stoch else None
        got = _fused(1, grad, pre=x, stoch=stoch, seed=seed)
        want = quantize_dual_output(k.dual_act_reference(grad, x), stoch_A=stoch, stoch_B=stoch,
                                    seed=seed)
        for g, w in zip(got, want):
            assert torch.equal(g, w)


def test_reference_is_the_activation_rounded_to_bf16():
    """dual_act_reference against a float64 tanh-form GELU and its derivative:
    one BF16 step, plus the f32 evaluation's own error. That error is absolute,
    not relative: 0.5*x*(1 + tanh) cancels for negative x, and tanh.approx
    carries ~2^-11."""
    k = _kernels()
    x, grad = _data(seed=2)
    xd, gd = x.double(), grad.double()
    C, A = 0.7978845608028654, 0.044715
    t = torch.tanh(C * (xd + A * xd ** 3))
    f_ref = 0.5 * xd * (1 + t)
    d_ref = 0.5 * (1 + t) + 0.5 * xd * (1 - t * t) * C * (1 + 3 * A * xd * xd)
    step = lambda v: torch.ldexp(torch.ones_like(v), torch.frexp(v.abs())[1] - 8)
    for gelu_mode, f_abs, d_abs in ((0, 2e-6, 4e-6), (1, 2e-3, 4e-3)):
        k.dual_set_gelu(gelu_mode)
        fwd = k.dual_act_reference(x).double()
        assert ((fwd - f_ref).abs() <= 0.51 * step(f_ref) + f_abs).all()
        bwd = k.dual_act_reference(grad, x).double()
        want = gd * d_ref
        assert ((bwd - want).abs() <= 0.51 * step(want) + d_abs * gd.abs()).all()


def _codes(packed):
    p = packed.cpu().numpy()
    return np.stack([p >> 4, p & 15], axis=-1).reshape(-1)


@pytest.mark.parametrize("backward", [False, True], ids=["forward", "backward"])
def test_differs_from_f32_staging_only_at_rounding_boundaries(backward):
    x, grad = _data(seed=3)
    args = dict(x=grad, pre=x) if backward else dict(x=x)
    a = _fused(0, **args)
    b = _fused(1, **args)
    scales_equal = (a[1] == b[1]).float().mean().item()
    assert scales_equal > 0.98
    for i in (0, 2):
        ca, cb = _codes(a[i]), _codes(b[i])
        diff = ca != cb
        assert 0 < diff.mean() < 0.02
        # Where the block scale is the same, a differing code is a neighbour.
        if i == 0 and scales_equal == 1.0:
            ia = np.array([_ORDER[m] for m in _MAG[ca[diff] & 7]])
            ib = np.array([_ORDER[m] for m in _MAG[cb[diff] & 7]])
            same_sign = (ca[diff] >> 3) == (cb[diff] >> 3)
            near_zero = (ia <= 1) & (ib <= 1)
            assert ((np.abs(ia - ib) == 1) & (same_sign | near_zero) | near_zero).all()


def test_shapes_outside_the_tile_keep_f32_staging():
    """A 64-row multiple that is not a 128 multiple: only qdual_v4_act covers
    it, so selecting bf16 changes nothing."""
    x, grad = _data(M=192, N=256, seed=4)
    for args in (dict(x=x), dict(x=grad, pre=x)):
        a = _fused(0, **args)
        b = _fused(1, **args)
        for p, q in zip(a, b):
            assert torch.equal(p, q)


def test_stage_selector():
    k = _kernels()
    k.dual_set_gelu_stage(0)
    assert k.dual_gelu_stage() == 0
    k.dual_set_gelu_stage(1)
    assert k.dual_gelu_stage() == 1
    with pytest.raises(RuntimeError):
        k.dual_set_gelu_stage(2)


def test_training_pair_runs_with_bf16_staging():
    """mxfp4_gelu_mlp end to end: finite gradients, close to the f32 staging's."""
    from mxfp4_llm.nn.linear import mxfp4_gelu_mlp
    k = _kernels()
    torch.manual_seed(0)
    fc1, fc2 = mxfp4_gelu_mlp(256, 1024, bias=False, round_mode="nearest")
    fc1, fc2 = fc1.cuda(), fc2.cuda()
    x = torch.randn(256, 256, device="cuda").to(BF)
    grads = []
    for stage in (0, 1):
        k.dual_set_gelu_stage(stage)
        for p in (fc1.weight, fc2.weight):
            p.grad = None
        inp = x.clone().requires_grad_(True)
        fc2(fc1(inp)).float().pow(2).mean().backward()
        grads.append([fc1.weight.grad.float().clone(), fc2.weight.grad.float().clone(),
                      inp.grad.float().clone()])
    for a, b in zip(*grads):
        assert torch.isfinite(b).all()
        cos = torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), dim=0).item()
        assert cos > 0.99
