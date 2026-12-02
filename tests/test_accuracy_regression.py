# Copyright (c) 2026 Moiz Yousufi
# SPDX-License-Identifier: Apache-2.0

"""
Accuracy regression bounds for the MXFP4 training path.

The kernel tests elsewhere check bit-exactness against a reference. These check
something different and complementary: that the *numerical quality* of a full
layer's forward and gradients stays where we measured it. A kernel change can be
bit-exact against its own reference and still be wrong; it can also be a
deliberate numerics change (the batched RNG, RHT) that no bit comparison covers.

Bounds are set well clear of measured values so stochastic rounding — which
draws a fresh seed per call — does not make them flaky. They are tripwires for
regressions, not tight specifications.

Measured on RTX 5090, layer 1024x512, batch 2048 (see scripts/accuracy_report.py):
    gauss nearest     forward 10.41 dB   grad_input 10.41 dB   grad_weight 8.40 dB
    gauss stochastic  forward 10.41 dB   grad_input  7.87 dB   grad_weight 6.58 dB
    heavy nearest+rht                                          grad_weight 9.83 dB
"""

import math

import pytest
import torch
import torch.nn.functional as F

pytest.importorskip("torch")

from mxfp4_llm.nn.linear import MXFP4Linear
from mxfp4_llm.backends.blackwell import _HAS_NATIVE

cuda_only = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
native_only = pytest.mark.skipif(not _HAS_NATIVE, reason="requires native FP4 extension")

BATCH, IN_F, OUT_F = 2048, 1024, 512


def _sqnr_db(ref, got):
    err = (got - ref).norm().item()
    return float("inf") if err == 0 else 20.0 * math.log10(ref.norm().item() / err)


def _run(round_mode, use_rht, heavy=False, seed=0):
    """One layer fwd+bwd; returns SQNR and cosine against an fp32 reference."""
    torch.manual_seed(seed)
    layer = MXFP4Linear(IN_F, OUT_F, bias=False, round_mode=round_mode,
                        use_rht=use_rht, device=torch.device("cuda"))
    layer.sync_weights()

    x = torch.randn(BATCH, IN_F, device="cuda", dtype=torch.bfloat16)
    if heavy:
        m = torch.rand(BATCH, IN_F, device="cuda") < 0.01
        x = torch.where(m, x * 20.0, x).to(torch.bfloat16)
    x.requires_grad_(True)

    out = layer(x)
    g = torch.randn_like(out)
    out.backward(g)

    xf, wf, gf = x.detach().float(), layer.weight.detach().float(), g.float()
    pairs = {
        "forward":     (xf @ wf.t(),   out.detach().float()),
        "grad_input":  (gf @ wf,       x.grad.float()),
        "grad_weight": (gf.t() @ xf,   layer.weight.grad.float()),
    }
    return {k: (_sqnr_db(r, o),
                F.cosine_similarity(r.flatten(), o.flatten(), dim=0).item())
            for k, (r, o) in pairs.items()}


@cuda_only
@native_only
@pytest.mark.parametrize("round_mode", ["nearest", "stochastic"])
def test_layer_accuracy_within_bounds(round_mode):
    """Forward and both gradients must stay near their measured quality."""
    m = _run(round_mode, use_rht=False)

    # Forward uses nearest regardless of round_mode, so it is the tightest.
    assert m["forward"][0] > 9.0, f"forward SQNR regressed: {m['forward'][0]:.2f} dB"

    # Gradients are looser: stochastic trades MSE for unbiasedness and scores
    # ~2.5 dB below nearest by design.
    floor = 9.0 if round_mode == "nearest" else 6.0
    assert m["grad_input"][0] > floor, f"grad_input SQNR: {m['grad_input'][0]:.2f} dB"
    assert m["grad_weight"][0] > floor - 1.0, f"grad_weight SQNR: {m['grad_weight'][0]:.2f} dB"

    # Direction matters more than magnitude for optimization.
    for k, (_, cos) in m.items():
        assert cos > 0.85, f"{k} cosine with fp32 reference too low: {cos:.4f}"


@cuda_only
@native_only
def test_forward_identical_across_round_modes():
    """MXFP4Linear forces nearest for activations and cached weights, so
    round_mode must not change the forward result at all. If this fails,
    stochastic noise has leaked into the forward pass."""
    a = _run("nearest", use_rht=False)["forward"][0]
    b = _run("stochastic", use_rht=False)["forward"][0]
    assert abs(a - b) < 1e-6, f"forward differs by round_mode: {a:.4f} vs {b:.4f} dB"


@cuda_only
@native_only
def test_rht_helps_heavy_tailed_gradients():
    """RHT's whole purpose: flatten within-block distributions so outliers cost
    the rest of the block less precision. grad_weight on heavy-tailed input is
    where that shows up most clearly."""
    off = _run("nearest", use_rht=False, heavy=True)["grad_weight"][0]
    on = _run("nearest", use_rht=True, heavy=True)["grad_weight"][0]
    assert on > off + 0.3, (
        f"RHT gave no benefit on heavy-tailed grad_weight: {on:.2f} vs {off:.2f} dB")


@cuda_only
@native_only
def test_rht_costs_accuracy_on_light_tailed_data():
    """The other side of the same mechanism, pinned deliberately so nobody
    enables RHT by default expecting it to be free. RHT drives blocks toward
    Gaussian, so data already better-conditioned than Gaussian loses precision.
    """
    off = _run("nearest", use_rht=False)["forward"][0]
    on = _run("nearest", use_rht=True)["forward"][0]
    assert on < off, (
        f"RHT no longer costs accuracy on Gaussian data ({on:.2f} vs {off:.2f} dB) — "
        f"if this is a real improvement, update this test and reconsider the default")
