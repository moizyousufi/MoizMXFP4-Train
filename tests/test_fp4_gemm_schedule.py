# Copyright (c) 2026 Moiz Yousufi
# SPDX-License-Identifier: Apache-2.0

"""Tile order of the FP4 GEMM (fp4_gemm_set_schedule).

The persistent tile scheduler visits output tiles in raster order, along M
or along N, and a swizzle of S walks S rows (or columns) together. Only the
order changes: each tile runs the same main loop over the same K blocks, so
every setting must reproduce the default output bit for bit -- the plain
product and the accumulating one (beta = 1), on every kernel variant.
"""

import os
import subprocess
import sys

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

BF = torch.bfloat16
SCHEDULES = [("m", 1), ("n", 1), ("heuristic", 2), ("heuristic", 8), ("m", 4), ("n", 8), ("n", 16)]
# A partial last tile in each dimension as well as whole tiles, a shallow K
# and a deep one, more tile rows than columns and the other way round.
SHAPES = [(1024, 512, 768), (2048, 4096, 1024), (416, 1024, 608), (4096, 256, 2048),
          (768, 512, 4096)]


def _kernels():
    from mxfp4_llm.backends.blackwell import _load_cuda_kernels
    return _load_cuda_kernels()


def _datacenter():
    return torch.cuda.get_device_capability()[0] == 10


@pytest.fixture(autouse=True)
def _restore():
    yield
    k = _kernels()
    k.fp4_gemm_set_schedule("heuristic", 1)
    k.fp4_gemm_set_variant("default")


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
    assert k.fp4_gemm_schedule() == ("heuristic", 1)
    for raster, swizzle in SCHEDULES:
        k.fp4_gemm_set_schedule(raster, swizzle)
        assert k.fp4_gemm_schedule() == (raster, swizzle)
    k.fp4_gemm_set_schedule("n", 4)
    with pytest.raises(RuntimeError, match="unknown raster order"):
        k.fp4_gemm_set_schedule("diagonal", 1)
    for swizzle in (0, 3, 32):
        with pytest.raises(RuntimeError, match="swizzle must be"):
            k.fp4_gemm_set_schedule("m", swizzle)
    assert k.fp4_gemm_schedule() == ("n", 4)           # a rejected call changes nothing
    k.fp4_gemm_set_schedule("heuristic", 1)
    assert k.fp4_gemm_schedule() == ("heuristic", 1)


@pytest.mark.parametrize("schedule", SCHEDULES, ids=lambda s: f"{s[0]}{s[1]}")
@pytest.mark.parametrize("shape", SHAPES, ids=lambda s: "x".join(map(str, s)))
def test_schedule_equals_default(schedule, shape):
    k = _kernels()
    args, g = _operands(*shape)
    M, N = shape[0], shape[2]
    ref = k.fp4_gemm(*args)
    base = torch.randn(M, N, device="cuda", generator=g).to(BF)
    ref_acc = base.clone()
    k.fp4_gemm(*args, out=ref_acc, beta=1.0)
    assert ref.float().abs().max() > 0 and torch.isfinite(ref.float()).all()

    k.fp4_gemm_set_schedule(*schedule)
    assert torch.equal(k.fp4_gemm(*args), ref)
    acc = base.clone()
    k.fp4_gemm(*args, out=acc, beta=1.0)
    assert torch.equal(acc, ref_acc)


@pytest.mark.parametrize("variant", ["nosrc", "lean8", "lean8s", "directs", "nosrcd"])
def test_schedule_on_each_variant(variant):
    """The dynamic and the static scheduler both take the order."""
    if not _datacenter():
        pytest.skip("variants exist on data-center Blackwell (sm_100a) only")
    k = _kernels()
    args, g = _operands(2048, 1024, 4096)
    ref = k.fp4_gemm(*args)
    base = torch.randn(2048, 4096, device="cuda", generator=g).to(BF)
    ref_acc = base.clone()
    k.fp4_gemm(*args, out=ref_acc, beta=1.0)
    k.fp4_gemm_set_variant(variant)
    for schedule in (("n", 8), ("m", 4), ("heuristic", 16)):
        k.fp4_gemm_set_schedule(*schedule)
        assert torch.equal(k.fp4_gemm(*args), ref)
        acc = base.clone()
        k.fp4_gemm(*args, out=acc, beta=1.0)
        assert torch.equal(acc, ref_acc)


def test_schedule_trains_an_mlp_like_default():
    """Forward, grad_input and grad_weight of the fused-GELU MLP pair."""
    from mxfp4_llm.nn.linear import mxfp4_gelu_mlp
    k = _kernels()
    torch.manual_seed(0)
    fc1, fc2 = mxfp4_gelu_mlp(512, 2048, bias=False, round_mode="nearest")
    fc1, fc2 = fc1.cuda(), fc2.cuda()
    x = torch.randn(1024, 512, device="cuda").to(BF)

    def run():
        fc1.weight.grad = fc2.weight.grad = None
        inp = x.clone().requires_grad_(True)
        y = fc2(fc1(inp))
        y.float().pow(2).mean().backward()
        return [y.detach().clone(), inp.grad.clone(), fc1.weight.grad.clone(),
                fc2.weight.grad.clone()]

    ref = run()
    k.fp4_gemm_set_schedule("n", 8)
    got = run()
    for r, g_ in zip(ref, got):
        assert torch.equal(r, g_)


def _schedule_in_subprocess(env_update):
    code = ("from mxfp4_llm.backends.blackwell import _load_cuda_kernels as load\n"
            "print('SCHEDULE', load().fp4_gemm_schedule())\n")
    env = {k: v for k, v in os.environ.items() if k not in ("MXFP4_GEMM_RASTER", "MXFP4_GEMM_SWIZZLE")}
    env.update(env_update)
    return subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True,
                          timeout=600)


def test_environment_sets_the_initial_schedule():
    ok = _schedule_in_subprocess({"MXFP4_GEMM_RASTER": "n", "MXFP4_GEMM_SWIZZLE": "8"})
    assert ok.returncode == 0, ok.stderr[-2000:]
    assert "SCHEDULE ('n', 8)" in ok.stdout
    bad = _schedule_in_subprocess({"MXFP4_GEMM_SWIZZLE": "3"})
    assert bad.returncode != 0 and "MXFP4_GEMM_SWIZZLE" in bad.stderr
