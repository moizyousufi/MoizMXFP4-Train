# Copyright (c) 2026 Moiz Yousufi
# SPDX-License-Identifier: Apache-2.0

"""
Tests for the FP4 grad_weight path in MXFP4Linear (the `_use_fp4_gradw` gate).

The gate defaults to always-on (_FP4_GRADW_MIN_PARAMS = 0) but is still a
threshold, so these tests drive it in both directions explicitly rather than
relying on the production value — which they did originally, and which broke
when that value changed.

Forward caches the transposed input FP4 that backward consumes, so the two must
agree on the gate. A drift between them silently produces either a wasted
quantize pass or a None deref in backward.
"""

import pytest
import torch

pytest.importorskip("torch")

from mxfp4_llm.nn import linear as linear_mod
from mxfp4_llm.nn.linear import MXFP4Linear
from mxfp4_llm.backends.blackwell import (
    quantize, quantize_dual_output, MXFP4_BLOCK_SIZE, _HAS_NATIVE,
)

cuda_only = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
native_only = pytest.mark.skipif(not _HAS_NATIVE, reason="requires native FP4 extension")



@pytest.fixture
def low_gradw_threshold(monkeypatch):
    """Lower the FP4 grad_weight gate so small test layers take the path."""
    monkeypatch.setattr(linear_mod, "_FP4_GRADW_MIN_PARAMS", 1)
    yield


@cuda_only
@native_only
@pytest.mark.parametrize("batch,in_f,out_f", [(1024, 512, 256), (2048, 1024, 512)])
def test_dual_output_matches_separate_quantize(batch, in_f, out_f):
    """quantize_dual_output must be bit-identical to the two quantize() calls
    the forward pass used to make. This is the correctness gate for replacing
    the .t().contiguous() + second quantize with a single fused pass."""
    x = torch.randn(batch, in_f, device="cuda", dtype=torch.bfloat16)

    ref_A, ref_sA = quantize(x.reshape(-1), round_mode="nearest",
                             scale_cols=in_f // MXFP4_BLOCK_SIZE)
    ref_B, ref_sB = quantize(x.t().contiguous().reshape(-1), round_mode="nearest",
                             scale_cols=batch // MXFP4_BLOCK_SIZE)

    got_A, got_sA, got_B, got_sB = quantize_dual_output(x, stoch_A=False, stoch_B=False)

    assert torch.equal(ref_A, got_A), "row-major packed FP4 differs"
    assert torch.equal(ref_sA, got_sA), "row-major scales differ"
    assert torch.equal(ref_B, got_B), "col-major packed FP4 differs"
    assert torch.equal(ref_sB, got_sB), "col-major scales differ"


@cuda_only
@native_only
def test_gate_agrees_between_forward_and_backward(low_gradw_threshold):
    """Forward caches the transposed input only when the gate is on; backward
    dereferences it only when the gate is on. They must agree."""
    fn = linear_mod._use_fp4_gradw
    # Gate on: all constraints satisfied.
    assert fn(True, 1024, 512, 256)
    # use_native=False disables it (software path has no dual-output kernel).
    assert not fn(False, 1024, 512, 256)
    # Non-multiple-of-32 batch or in_features violate quantize_dual_output's
    # contract (it asserts M % 32 == 0 and N % 32 == 0).
    assert not fn(True, 1000, 512, 256)
    assert not fn(True, 1024, 500, 256)


@cuda_only
@native_only
def test_gradients_finite_and_correlated(low_gradw_threshold):
    """End-to-end forward+backward through the FP4 grad_weight path.

    FP4 gradients are lossy, so this checks they are finite and strongly
    correlated with the BF16 reference rather than close in absolute terms.
    """
    batch, in_f, out_f = 2048, 1024, 512
    torch.manual_seed(0)

    layer = MXFP4Linear(in_f, out_f, bias=False, round_mode="stochastic",
                        device="cuda")
    layer.sync_weights()

    x = torch.randn(batch, in_f, device="cuda", dtype=torch.bfloat16,
                    requires_grad=True)
    out = layer(x)
    assert out.shape == (batch, out_f)

    grad_out = torch.randn_like(out)
    out.backward(grad_out)

    assert layer.weight.grad is not None, "grad_weight was not produced"
    assert x.grad is not None, "grad_input was not produced"
    assert torch.isfinite(layer.weight.grad).all(), "grad_weight has non-finite values"
    assert torch.isfinite(x.grad).all(), "grad_input has non-finite values"

    ref_gw = torch.mm(grad_out.t().float(), x.detach().float())
    got_gw = layer.weight.grad.float()
    corr = torch.corrcoef(torch.stack([ref_gw.flatten(), got_gw.flatten()]))[0, 1]
    assert corr > 0.9, f"grad_weight correlation with BF16 reference too low: {corr:.4f}"


@cuda_only
@native_only
@pytest.mark.parametrize("out_f,in_f", [(256, 512), (2048, 1024)])
def test_sync_weights_fast_path_matches_slow_path(out_f, in_f, monkeypatch):
    """sync_weights() has a fast path (one dual-output pass) and a slow path
    (two quantizes + a BF16 transpose + two to_blocked launches). They feed the
    forward and grad_input GEMMs, so they must produce identical caches."""
    layer = MXFP4Linear(in_f, out_f, bias=False, device="cuda")

    layer.sync_weights()   # fast path
    fast = (layer._weight_fp4_packed.clone(), layer._weight_fp4_scales.clone(),
            layer._weight_fp4_packed_bwd.clone(), layer._weight_fp4_scales_bwd.clone())

    monkeypatch.setattr(linear_mod, "_HAS_NATIVE", False)
    layer.sync_weights()   # slow path
    slow = (layer._weight_fp4_packed, layer._weight_fp4_scales,
            layer._weight_fp4_packed_bwd, layer._weight_fp4_scales_bwd)

    names = ("fwd packed", "fwd scales", "bwd packed", "bwd scales")
    for name, f, s in zip(names, fast, slow):
        assert f.shape == s.shape, f"{name}: shape {tuple(f.shape)} vs {tuple(s.shape)}"
        assert torch.equal(f, s), f"{name}: {(f != s).sum().item()} elements differ"


@cuda_only
@native_only
def test_forward_output_unaffected_by_gate(low_gradw_threshold, monkeypatch):
    """The row-major FP4 fed to the forward GEMM is identical whether the gate
    is on or off, so forward output must not depend on the gate."""
    batch, in_f, out_f = 1024, 512, 256
    torch.manual_seed(0)

    layer = MXFP4Linear(in_f, out_f, bias=False, round_mode="stochastic",
                        device="cuda")
    layer.sync_weights()
    x = torch.randn(batch, in_f, device="cuda", dtype=torch.bfloat16)

    with torch.no_grad():
        out_gate_on = layer(x).clone()

    # Raise the threshold just past this layer -> gate off. Set explicitly
    # rather than restoring the production value, which is 0 (always on).
    monkeypatch.setattr(linear_mod, "_FP4_GRADW_MIN_PARAMS", in_f * out_f + 1)
    with torch.no_grad():
        out_gate_off = layer(x).clone()

    assert torch.equal(out_gate_on, out_gate_off), \
        "forward output changed with the grad_weight gate"


@cuda_only
@native_only
def test_stochastic_dual_output_unbiased():
    """quantize_dual_output's stochastic path must satisfy E[dequant(x)] == x.

    The RNG is batched — two hashes per eight elements, one byte each — rather
    than one splitmix32 per element, so this cannot be checked by comparing
    bytes against a reference. Unbiasedness is the property that matters, and
    the byte->noise mapping must be mid-tread: a mid-riser mapping has mean
    -step/2 and would pull every rounding decision toward zero.
    """
    B = MXFP4_BLOCK_SIZE
    e2m1 = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6.,
                         -0., -.5, -1., -1.5, -2., -3., -4., -6.],
                        device="cuda", dtype=torch.float32)

    M, N = 256, 256
    torch.manual_seed(0)
    x = torch.randn(M, N, device="cuda", dtype=torch.bfloat16) * 0.7
    xf = x.float()

    # Per-block scale, replicating compute_scale_dual on the row-major axis.
    amax = xf.abs().reshape(M, N // B, B).amax(-1)
    # Mirrors compute_scale in the kernels: 2^(floor(log2(absmax)) - E2M1_EMAX),
    # then bump if the block's absmax still exceeds E2M1's largest magnitude.
    # E2M1_EMAX is 2 and that magnitude is 6.0, not 3.0 -- this reference used to
    # say 3.0 with no offset, which modelled a scale 4x too large and therefore a
    # quantizer that only ever reached five of the format's eight magnitudes.
    exp = torch.floor(torch.log2(amax.clamp(min=1e-30))) - 2
    exp = torch.where((amax / torch.exp2(exp)) > 6.0, exp + 1, exp)
    exp = torch.where(amax == 0, torch.zeros_like(exp), exp)
    scale = torch.exp2(exp).repeat_interleave(B, dim=1)

    trials = 256
    acc = torch.zeros(M, N, device="cuda", dtype=torch.float64)
    for s in range(trials):
        packed, _, _, _ = quantize_dual_output(x, stoch_A=True, stoch_B=True, seed=s + 1)
        by = packed.reshape(M, N // 2)
        dec = torch.empty(M, N, device="cuda", dtype=torch.float32)
        dec[:, 0::2] = e2m1[(by >> 4).long()]     # even element -> HIGH nibble
        dec[:, 1::2] = e2m1[(by & 0xF).long()]
        acc += (dec * scale).double()

    bias = (acc / trials - xf.double()).mean().item()
    rms = xf.double().std().item()
    assert abs(bias) / rms < 2e-3, \
        f"stochastic rounding is biased: signed mean error {bias:.3e} vs rms {rms:.3f}"


@cuda_only
@native_only
def test_rht_cancels_in_the_gemm():
    """The fused RHT rotates along the contraction dimension, where it cancels:
    (Rx)(Rw)^T = x R^T R w^T = x w^T. Both operands must therefore agree, and if
    they do not the GEMM result is garbage rather than merely less accurate.

    This pins the operand pairing — Phase A of both x and w rotate along their
    shared K — which is the part that would silently break if the sign derivation
    or the phase-to-axis mapping drifted.
    """
    from mxfp4_llm.backends.blackwell import _load_cuda_kernels
    k = _load_cuda_kernels()
    M, K, N = 1024, 1024, 512
    torch.manual_seed(0)
    x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(N, K, device="cuda", dtype=torch.bfloat16)
    ref = x.float() @ w.float().t()

    err = {}
    for rht in (False, True):
        xa, sxa, _, _ = quantize_dual_output(x, stoch_A=False, stoch_B=False, rht=rht)
        wa, swa, _, _ = quantize_dual_output(w, stoch_A=False, stoch_B=False, rht=rht)
        c = k.fp4_gemm(xa, wa, sxa, swa, M, K, N)
        err[rht] = ((c.float() - ref).norm() / ref.norm()).item()

    # A non-cancelling rotation lands near 1.0; a cancelling one tracks the
    # no-RHT baseline closely.
    assert err[True] < err[False] * 1.10, (
        f"RHT does not cancel: error {err[True]:.4f} vs {err[False]:.4f} without")


@cuda_only
@native_only
def test_rht_reduces_error_on_heavy_tailed_input():
    """RHT earns its cost by flattening the within-block distribution, which
    lowers the block absmax and leaves more precision for everything else in the
    block. That only matters when the input has outliers — on Gaussian data it is
    a no-op, which is why this test injects them explicitly.
    """
    from mxfp4_llm.backends.blackwell import _load_cuda_kernels
    k = _load_cuda_kernels()
    M, K, N = 2048, 2048, 1024
    torch.manual_seed(0)
    x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
    x = torch.where(torch.rand(M, K, device="cuda") < 0.01, x * 20.0, x).to(torch.bfloat16)
    w = torch.randn(N, K, device="cuda", dtype=torch.bfloat16)
    ref = x.float() @ w.float().t()

    err = {}
    for rht in (False, True):
        xa, sxa, _, _ = quantize_dual_output(x, stoch_A=False, stoch_B=False, rht=rht)
        wa, swa, _, _ = quantize_dual_output(w, stoch_A=False, stoch_B=False, rht=rht)
        c = k.fp4_gemm(xa, wa, sxa, swa, M, K, N)
        err[rht] = ((c.float() - ref).norm() / ref.norm()).item()

    assert err[True] < err[False] * 0.97, (
        f"RHT gave no benefit on outlier data: {err[True]:.4f} vs {err[False]:.4f}")
