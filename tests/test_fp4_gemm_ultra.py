# Copyright (c) 2026 Moiz Yousufi
# SPDX-License-Identifier: Apache-2.0

"""The B300 GEMM variants, "ultra" and "ultratma" (sm_103a builds only).

CUTLASS's Blackwell Ultra FP4 main loop in its MXFP4 form, with the direct
epilogue ("ultra") or the TMA one ("ultratma"). It reads the operands the
quantizers write for the sm_100 kernels. On the first B300 it ran on, its
outputs equalled the sm_100 kernel's bit for bit at every shape here and in
an MLP's forward and gradients, so equality is what these tests require: a
failure means the two now sum in different orders (check the printed
relative error, under 1e-2 for a legitimate reordering, and update the
engine's notes) or something is wrong (a scale-factor layout or operand
orientation error is off by O(1)).

Everywhere else, selecting it must fail loudly instead of falling back.
"""

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

BF = torch.bfloat16
TOL = 1e-2          # relative Frobenius error of the BF16 outputs
ULTRA = ["ultra", "ultratma"]


def _kernels():
    from mxfp4_llm.backends.blackwell import _load_cuda_kernels
    return _load_cuda_kernels()


def _b300():
    return torch.cuda.get_device_capability() == (10, 3)


@pytest.fixture(autouse=True)
def _restore():
    yield
    k = _kernels()
    k.fp4_gemm_set_variant("default")
    k.fp4_gemm_set_schedule("heuristic", 1)


def _operands(M, K, N, seed=0):
    from mxfp4_llm.backends.blackwell import quantize_dual_output
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(M, K, device="cuda", generator=g).to(BF)
    w = (torch.randn(N, K, device="cuda", generator=g) / K ** 0.5).to(BF)
    xa, sxa, _, _ = quantize_dual_output(x, stoch_A=False, stoch_B=False)
    wa, swa, _, _ = quantize_dual_output(w, stoch_A=False, stoch_B=False)
    return (xa, wa, sxa, swa, M, K, N), g


def _rel(got, ref):
    return ((got.float() - ref.float()).norm() / ref.float().norm()).item()


@pytest.mark.parametrize("variant", ULTRA)
def test_ultra_only_on_b300(variant):
    k = _kernels()
    if _b300():
        k.fp4_gemm_set_variant(variant)
        assert k.fp4_gemm_variant() == variant
    else:
        # B200 names the build it needs; consumer Blackwell has only "default".
        with pytest.raises(RuntimeError, match="sm_103a|consumer Blackwell"):
            k.fp4_gemm_set_variant(variant)
        assert k.fp4_gemm_variant() == "default"


# Partial last tiles in M and N, K both below and above the main loop's
# 768-deep tile and not a multiple of it (512, 1024, 4096, 8192), and the
# 768-multiples a width-6144 layer has.
SHAPES = [(1024, 512, 768), (2048, 4096, 1024), (416, 1024, 608), (4096, 256, 2048),
          (1024, 8192, 4096), (2048, 6144, 3072), (8192, 1536, 1024)]


@pytest.mark.parametrize("variant", ULTRA)
@pytest.mark.parametrize("shape", SHAPES, ids=lambda s: "x".join(map(str, s)))
def test_ultra_matches_sm100_kernel(shape, variant):
    if not _b300():
        pytest.skip("the ultra kernel exists in sm_103a (B300) builds only")
    k = _kernels()
    args, g = _operands(*shape)
    M, N = shape[0], shape[2]
    ref = k.fp4_gemm(*args)
    base = torch.randn(M, N, device="cuda", generator=g).to(BF)
    ref_acc = base.clone()
    k.fp4_gemm(*args, out=ref_acc, beta=1.0)

    k.fp4_gemm_set_variant(variant)
    got = k.fp4_gemm(*args)
    assert torch.isfinite(got.float()).all()
    err = _rel(got, ref)
    print(f"{variant} vs sm_100 kernel {shape}: relative error {err:.2e}, "
          f"{(got != ref).float().mean().item():.2%} of outputs differ")
    assert err < TOL
    assert torch.equal(got, ref)
    assert torch.equal(k.fp4_gemm(*args), got)              # deterministic
    buf = torch.full_like(ref, float("nan"))
    k.fp4_gemm(*args, out=buf)                              # beta = 0 must not read the buffer
    assert torch.equal(buf, got)
    acc = base.clone()
    k.fp4_gemm(*args, out=acc, beta=1.0)
    assert _rel(acc, ref_acc) < TOL
    for schedule in (("m", 8), ("n", 4)):                   # the order changes nothing within a kernel
        k.fp4_gemm_set_schedule(*schedule)
        assert torch.equal(k.fp4_gemm(*args), got)


@pytest.mark.parametrize("variant", ULTRA)
def test_ultra_trains_an_mlp_like_the_sm100_kernel(variant):
    """Forward, grad_input and grad_weight of the fused-GELU MLP pair."""
    if not _b300():
        pytest.skip("the ultra kernel exists in sm_103a (B300) builds only")
    from mxfp4_llm.nn.linear import mxfp4_gelu_mlp
    k = _kernels()
    torch.manual_seed(0)
    fc1, fc2 = mxfp4_gelu_mlp(1024, 4096, bias=False, round_mode="nearest")
    fc1, fc2 = fc1.cuda(), fc2.cuda()
    x = torch.randn(2048, 1024, device="cuda").to(BF)

    def run():
        fc1.weight.grad = fc2.weight.grad = None
        inp = x.clone().requires_grad_(True)
        y = fc2(fc1(inp))
        y.float().pow(2).mean().backward()
        return [y.detach().clone(), inp.grad.clone(), fc1.weight.grad.clone(),
                fc2.weight.grad.clone()]

    k.fp4_gemm_set_variant("nosrc")
    ref = run()
    k.fp4_gemm_set_variant(variant)
    got = run()
    for name, r, g_ in zip(("output", "grad_input", "fc1 grad_weight", "fc2 grad_weight"), ref, got):
        err = _rel(g_, r)
        print(f"{variant} vs nosrc, {name}: relative error {err:.2e}")
        assert err < TOL, name
        assert torch.equal(g_, r), name
