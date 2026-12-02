# Copyright (c) 2026 Moiz Yousufi
# SPDX-License-Identifier: Apache-2.0

"""MXFP4Linear(gelu_input=True) must equal GELU followed by MXFP4Linear.

The MLP's second linear reads a tensor that was just written by a GELU launch,
and quantize_dual_output reads it again. Folding the activation into that read
removes the launch -- 1.722 ms at 70B on B200, 30% of the pair.

The catch is that the layer then takes the *pre*-activation as its input, so its
backward has to carry the gradient through GELU too. Forward and backward must
describe the same function or the gradient is quietly wrong, which is the whole
reason these tests exist: nothing about a mismatched activation derivative
raises, it just trains to a worse model.
"""

import math

import pytest
import torch
import torch.nn.functional as F

from mxfp4_llm.nn.linear import MXFP4Linear


def sqnr_db(ref, got):
    err = (got - ref).norm().item()
    return float("inf") if err == 0 else 20 * math.log10(ref.norm().item() / err)


def build(in_f, out_f, gelu_input, device):
    torch.manual_seed(0)
    layer = MXFP4Linear(in_f, out_f, bias=False, round_mode="nearest",
                        gelu_input=gelu_input, device=device)
    layer.sync_weights()
    return layer


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a Blackwell GPU")
def test_forward_matches_explicit_gelu():
    """Same accuracy against an fp32 reference as the chain it replaces.

    Not bit-identical: the explicit path rounds to BF16 between GELU and
    quantize and the fused one does not, so ~0.4% of elements land on a
    different FP4 code. Equal SQNR is the honest bar -- the fused path must not
    be *worse*, and it is not required to be identical.
    """
    dev = torch.device("cuda")
    B, I, O = 4096, 1024, 512
    x = torch.randn(B, I, device=dev, dtype=torch.bfloat16)

    plain, fused = build(I, O, False, dev), build(I, O, True, dev)
    ref = F.gelu(x.float(), approximate="tanh") @ plain.weight.detach().float().T

    db_plain = sqnr_db(ref, plain(F.gelu(x, approximate="tanh")).detach().float())
    db_fused = sqnr_db(ref, fused(x).detach().float())
    assert db_fused > db_plain - 0.5, (
        f"fused GELU lost accuracy: {db_fused:.2f} dB vs {db_plain:.2f} dB")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a Blackwell GPU")
def test_backward_carries_grad_through_the_activation():
    """grad w.r.t. the pre-activation, using the same GELU the kernel applies.

    A derivative for the wrong GELU variant (erf instead of tanh, say) would
    still produce finite, plausible-looking gradients pointing slightly wrong --
    so this compares against autograd's own tanh-GELU gradient rather than
    merely checking for NaNs.
    """
    dev = torch.device("cuda")
    B, I, O = 2048, 1024, 512
    x = torch.randn(B, I, device=dev, dtype=torch.bfloat16)

    plain, fused = build(I, O, False, dev), build(I, O, True, dev)
    xa = x.clone().requires_grad_(True)
    xb = x.clone().requires_grad_(True)
    ya = plain(F.gelu(xa, approximate="tanh"))
    yb = fused(xb)
    g = torch.randn_like(ya)
    ya.backward(g)
    yb.backward(g)

    assert torch.isfinite(xb.grad).all() and torch.isfinite(fused.weight.grad).all()
    rel_in = ((xa.grad - xb.grad).norm() / xa.grad.norm()).item()
    rel_w = ((plain.weight.grad - fused.weight.grad).norm()
             / plain.weight.grad.norm()).item()
    # FP4's own noise is ~3e-1 relative; these must sit far under it.
    assert rel_in < 0.05, f"grad_input diverged: {rel_in:.3e}"
    assert rel_w < 0.10, f"grad_weight diverged: {rel_w:.3e}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a Blackwell GPU")
def test_it_actually_trains():
    """A wrong activation derivative can still reduce a loss for a while, but a
    two-layer MLP fitting a fixed teacher is enough to catch a sign or scale
    error in the GELU gradient."""
    dev = torch.device("cuda")
    H, FFN, B = 512, 1024, 1024
    torch.manual_seed(0)
    fc1 = MXFP4Linear(H, FFN, bias=False, round_mode="nearest", device=dev)
    fc2 = MXFP4Linear(FFN, H, bias=False, round_mode="nearest",
                      gelu_input=True, device=dev)
    for m in (fc1, fc2):
        m.sync_weights()
    opt = torch.optim.AdamW(list(fc1.parameters()) + list(fc2.parameters()), lr=1e-3)

    g = torch.Generator(device="cpu").manual_seed(5)
    t1 = (torch.randn(FFN, H, generator=g) / H ** 0.5).to(dev, torch.bfloat16)
    t2 = (torch.randn(H, FFN, generator=g) / FFN ** 0.5).to(dev, torch.bfloat16)

    first = last = None
    for step in range(60):
        x = torch.randn(B, H, device=dev, dtype=torch.bfloat16)
        with torch.no_grad():
            y = F.gelu(x @ t1.t()) @ t2.t()
        opt.zero_grad(set_to_none=True)
        loss = F.mse_loss(fc2(fc1(x)), y)      # no explicit GELU: fc2 fuses it
        loss.backward()
        opt.step()
        for m in (fc1, fc2):
            m.sync_weights()
        if step == 0:
            first = loss.item()
        last = loss.item()
    assert last < first * 0.9, f"did not train: {first:.5f} -> {last:.5f}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a Blackwell GPU")
def test_mlp_pair_matches_explicit_gelu_end_to_end():
    """mxfp4_gelu_mlp's pair must equal fc2(gelu(fc1(x))) in value and gradient.

    The two flags are halves of one decision -- fc2 hands the chain rule to fc1,
    fc1 accepts it -- and setting one without the other either drops the
    activation derivative or applies it twice. Neither raises. This compares the
    whole composed MLP against the explicit form so a mismatch cannot hide in
    either layer alone.
    """
    from mxfp4_llm.nn.linear import mxfp4_gelu_mlp

    dev = torch.device("cuda")
    H, FFN, B = 512, 1024, 2048

    torch.manual_seed(0)
    a1 = MXFP4Linear(H, FFN, bias=False, round_mode="nearest", device=dev)
    a2 = MXFP4Linear(FFN, H, bias=False, round_mode="nearest", device=dev)
    torch.manual_seed(0)
    b1, b2 = mxfp4_gelu_mlp(H, FFN, bias=False, round_mode="nearest", device=dev)
    for m in (a1, a2, b1, b2):
        m.sync_weights()

    x = torch.randn(B, H, device=dev, dtype=torch.bfloat16)
    xa = x.clone().requires_grad_(True)
    xb = x.clone().requires_grad_(True)
    ya = a2(F.gelu(a1(xa), approximate="tanh"))
    yb = b2(b1(xb))
    g = torch.randn_like(ya)
    ya.backward(g)
    yb.backward(g)

    assert torch.isfinite(xb.grad).all()
    rel_out = ((ya - yb).norm() / ya.norm()).item()
    rel_in = ((xa.grad - xb.grad).norm() / xa.grad.norm()).item()
    rel_w1 = ((a1.weight.grad - b1.weight.grad).norm()
              / a1.weight.grad.norm()).item()
    # FP4's own noise is ~3e-1; a dropped or doubled activation derivative would
    # be order-1 here, not order-1e-2.
    assert rel_out < 0.10, f"forward diverged: {rel_out:.3e}"
    assert rel_in < 0.10, f"grad_input diverged: {rel_in:.3e}"
    assert rel_w1 < 0.15, f"fc1 grad_weight diverged: {rel_w1:.3e}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a Blackwell GPU")
def test_chain_applied_exactly_once():
    """A doubled or dropped chain rule must be detectable, not merely unlikely.

    Builds the two broken wirings deliberately and asserts they diverge from the
    correct one -- otherwise the test above could pass on a tolerance that is
    simply too loose to notice.
    """
    from mxfp4_llm.nn.linear import mxfp4_gelu_mlp

    dev = torch.device("cuda")
    H, FFN, B = 512, 1024, 1024
    x = torch.randn(B, H, device=dev, dtype=torch.bfloat16)

    def run(fc1_chain, fc2_chain):
        torch.manual_seed(0)
        f1 = MXFP4Linear(H, FFN, bias=False, round_mode="nearest",
                         grad_through_gelu=fc1_chain, device=dev)
        f2 = MXFP4Linear(FFN, H, bias=False, round_mode="nearest",
                         gelu_input=True, gelu_input_chain=fc2_chain, device=dev)
        f1.sync_weights(); f2.sync_weights()
        xi = x.clone().requires_grad_(True)
        y = f2(f1(xi))
        y.backward(torch.ones_like(y))
        return xi.grad.float()

    correct = run(True, False)          # fc1 chains, fc2 does not
    dropped = run(False, False)         # nobody chains
    doubled = run(True, True)           # both chain
    assert ((dropped - correct).norm() / correct.norm()).item() > 0.05
    assert ((doubled - correct).norm() / correct.norm()).item() > 0.05
