# Copyright (c) 2026 Moiz Yousufi
# SPDX-License-Identifier: Apache-2.0

"""Reusable native buffers must preserve numerics and autograd lifetimes."""
import pytest
import torch

from mxfp4_llm.backends.blackwell import quantize_dual_output
from mxfp4_llm.nn.linear import MXFP4Linear

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.mark.parametrize("shape", [(32, 64), (128, 256)])
@pytest.mark.parametrize("stochastic,rht", [(False, False), (True, False), (False, True)])
def test_reused_buffers_match_fresh_including_padding(shape, stochastic, rht):
    x = torch.randn(shape, device="cuda", dtype=torch.bfloat16)
    buffers = quantize_dual_output(x, seed=5)
    pointers = [t.data_ptr() for t in buffers]
    for t in buffers:
        t.fill_(255)  # Padding must be cleared as well as logical bytes written.
    expected = quantize_dual_output(x, stochastic, stochastic, seed=9, rht=rht)
    actual = quantize_dual_output(x, stochastic, stochastic, seed=9, rht=rht, out=buffers)
    assert pointers == [t.data_ptr() for t in actual]
    for a, b in zip(actual, expected):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_invalid_output_buffers_rejected_before_mutation():
    x = torch.randn(128, 128, device="cuda", dtype=torch.bfloat16)
    buffers = list(quantize_dual_output(x, seed=5))
    for replacement in (buffers[:3], [buffers[0], buffers[1], buffers[0], buffers[3]],
                        [buffers[0][:-1], *buffers[1:]]):
        versions = [t._version for t in buffers]
        with pytest.raises(RuntimeError, match="out"):
            quantize_dual_output(x, seed=5, out=replacement)
        assert versions == [t._version for t in buffers]


@pytest.mark.parametrize("compiled", [False, True])
def test_cache_reuse_preserves_training_updates(compiled):
    torch.manual_seed(123)
    fresh = MXFP4Linear(128, 128, device="cuda")
    reuse = MXFP4Linear(128, 128, device="cuda", reuse_weight_cache=True)
    reuse.load_state_dict(fresh.state_dict())
    optimizers = [torch.optim.SGD(m.parameters(), lr=0.01) for m in (fresh, reuse)]
    fresh.sync_weights()
    reuse.sync_weights()
    runners = [torch.compile(m) if compiled else m for m in (fresh, reuse)]
    pointer = reuse._weight_fp4_packed_bwd.data_ptr()
    for step in range(3):
        x = torch.randn(64, 128, device="cuda", dtype=torch.bfloat16)
        results = []
        for model, runner, optimizer in zip((fresh, reuse), runners, optimizers):
            inp = x.clone().requires_grad_()
            optimizer.zero_grad(set_to_none=True)
            torch.manual_seed(500 + step)
            y = runner(inp)
            y.float().square().mean().backward()
            results.append((y.detach(), inp.grad.clone(), model.weight.grad.clone(),
                            model.bias.grad.clone()))
            optimizer.step()
            model.sync_weights()
        for a, b in zip(*results):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        torch.testing.assert_close(fresh.weight, reuse.weight, rtol=0, atol=0)
        assert reuse._weight_fp4_packed_bwd.data_ptr() == pointer


def test_sync_rejects_backward_using_overwritten_cache():
    model = MXFP4Linear(128, 128, device="cuda", reuse_weight_cache=True)
    x = torch.randn(64, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    y = model(x)
    model.sync_weights()
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        y.float().sum().backward()
