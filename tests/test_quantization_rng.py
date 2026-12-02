# Copyright (c) 2026 Moiz Yousufi
# SPDX-License-Identifier: Apache-2.0

"""Deterministic quantization must not disturb stochastic-gradient seeds."""

import pytest
import torch

from mxfp4_llm.backends import blackwell as backend

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def _quantize(kind, x, stochastic, seed=None):
    mode = "stochastic" if stochastic else "nearest"
    if kind == "dual":
        return backend.quantize_dual_output(x, stoch_A=stochastic, stoch_B=stochastic, seed=seed)
    if kind == "native":
        return backend.quantize_native(x, round_mode=mode, seed=seed)
    if kind == "software":
        return backend.quantize(x, round_mode=mode, use_native=False, seed=seed)
    return backend.layernorm_quantize(x, torch.ones(x.shape[-1], device=x.device),
                                     round_mode=mode, seed=seed)


@pytest.mark.parametrize("kind", ["dual", "native", "software", "layernorm"])
def test_nearest_does_not_advance_rng_and_matches_explicit_seed(kind):
    backend._load_cuda_kernels()
    x = torch.randn(128, 128, device="cuda", dtype=torch.bfloat16)
    torch.manual_seed(123)
    cpu_before, gpu_before = torch.get_rng_state(), torch.cuda.get_rng_state()
    actual = _quantize(kind, x, False)
    assert torch.equal(cpu_before, torch.get_rng_state())
    assert torch.equal(gpu_before, torch.cuda.get_rng_state())
    expected = _quantize(kind, x, False, seed=314)
    for a, b in zip(actual, expected):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


@pytest.mark.parametrize("kind", ["dual", "native", "software", "layernorm"])
def test_stochastic_advances_cpu_rng_and_explicit_seed_is_reproducible(kind):
    backend._load_cuda_kernels()
    x = torch.randn(128, 128, device="cuda", dtype=torch.bfloat16)
    torch.manual_seed(123)
    before = torch.get_rng_state()
    first = _quantize(kind, x, True)
    assert not torch.equal(before, torch.get_rng_state())
    second = _quantize(kind, x, True)
    assert not torch.equal(first[0], second[0])
    before = torch.get_rng_state()
    a = _quantize(kind, x, True, seed=314)
    b = _quantize(kind, x, True, seed=314)
    assert torch.equal(before, torch.get_rng_state())
    for left, right in zip(a, b):
        torch.testing.assert_close(left, right, rtol=0, atol=0)


@pytest.mark.parametrize("a,b", [(False, True), (True, False)])
def test_either_stochastic_orientation_requires_rng(a, b):
    x = torch.randn(128, 128, device="cuda", dtype=torch.bfloat16)
    before = torch.get_rng_state()
    backend.quantize_dual_output(x, stoch_A=a, stoch_B=b)
    assert not torch.equal(before, torch.get_rng_state())
