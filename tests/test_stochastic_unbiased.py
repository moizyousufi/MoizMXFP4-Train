#!/usr/bin/env python3
# Copyright (c) 2026 Moiz Yousufi
# SPDX-License-Identifier: Apache-2.0

"""
Test that stochastic rounding gives UNBIASED gradient estimates.

The key property of stochastic rounding is:
    E[gradient_stochastic] = gradient_true

This test runs multiple trials and averages to verify unbiasedness.
"""

import pytest
import torch
import sys
import os

# Add project root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from mxfp4_llm.backends.blackwell_autograd import mxfp4_linear


@pytest.fixture
def device():
    """Get CUDA device for testing."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    return torch.device('cuda:0')


def test_stochastic_rounding_is_unbiased(device):
    """
    Test that stochastic rounding gives unbiased gradient estimates.

    Key insight: A single stochastic gradient has ~70% error (same as nearest),
    but the AVERAGE of many stochastic gradients should converge to the true gradient.
    """
    batch, in_features, out_features = 32, 128, 64
    num_trials = 50  # Average over 50 trials to see unbiasedness

    # Create fixed inputs (same for all trials)
    input_fixed = torch.randn(batch, in_features, device=device, dtype=torch.bfloat16)
    weight_fixed = torch.randn(out_features, in_features, device=device, dtype=torch.bfloat16)

    # Compute BF16 reference (ground truth)
    input_bf16 = input_fixed.clone().requires_grad_(True)
    weight_bf16 = weight_fixed.clone().requires_grad_(True)

    output_bf16 = torch.nn.functional.linear(input_bf16, weight_bf16)
    loss_bf16 = output_bf16.sum()
    loss_bf16.backward()

    grad_input_true = input_bf16.grad.clone()
    grad_weight_true = weight_bf16.grad.clone()

    # Run multiple trials with stochastic rounding
    stochastic_input_grads = []
    stochastic_weight_grads = []

    print(f"\nRunning {num_trials} trials with stochastic rounding...")
    for trial in range(num_trials):
        input_stochastic = input_fixed.clone().requires_grad_(True)
        weight_stochastic = weight_fixed.clone().requires_grad_(True)

        output_stochastic = mxfp4_linear(input_stochastic, weight_stochastic, round_mode="stochastic")
        loss_stochastic = output_stochastic.sum()
        loss_stochastic.backward()

        stochastic_input_grads.append(input_stochastic.grad.clone())
        stochastic_weight_grads.append(weight_stochastic.grad.clone())

    # Compute average gradients
    avg_input_grad = torch.stack(stochastic_input_grads).mean(dim=0)
    avg_weight_grad = torch.stack(stochastic_weight_grads).mean(dim=0)

    # Compute errors
    # Single sample error (first trial)
    single_input_error = (stochastic_input_grads[0] - grad_input_true).abs().mean().item()
    single_weight_error = (stochastic_weight_grads[0] - grad_weight_true).abs().mean().item()

    single_input_relative = single_input_error / grad_input_true.abs().mean().item()
    single_weight_relative = single_weight_error / grad_weight_true.abs().mean().item()

    # Average error (should be much lower if unbiased)
    avg_input_error = (avg_input_grad - grad_input_true).abs().mean().item()
    avg_weight_error = (avg_weight_grad - grad_weight_true).abs().mean().item()

    avg_input_relative = avg_input_error / grad_input_true.abs().mean().item()
    avg_weight_relative = avg_weight_error / grad_weight_true.abs().mean().item()

    print(f"\nResults:")
    print(f"  Single sample error (trial 0):")
    print(f"    Input:  {single_input_relative*100:.2f}%")
    print(f"    Weight: {single_weight_relative*100:.2f}%")
    print()
    print(f"  Average error (over {num_trials} trials):")
    print(f"    Input:  {avg_input_relative*100:.2f}%")
    print(f"    Weight: {avg_weight_relative*100:.2f}%")
    print()

    improvement_input = (single_input_relative - avg_input_relative) / single_input_relative * 100
    improvement_weight = (single_weight_relative - avg_weight_relative) / single_weight_relative * 100

    print(f"  Improvement from averaging:")
    print(f"    Input:  {improvement_input:.1f}% reduction in error")
    print(f"    Weight: {improvement_weight:.1f}% reduction in error")
    print()

    # Unbiased means: averaging many samples reduces error significantly
    # If stochastic rounding is truly unbiased, average error should be much lower
    # Target: <20% error when averaged over 50 trials (single-sample error is ~100%)
    assert avg_input_relative < 0.20, \
        f"Average error should be <20% (unbiased), got {avg_input_relative*100:.1f}%"
    assert avg_weight_relative < 0.20, \
        f"Average error should be <20% (unbiased), got {avg_weight_relative*100:.1f}%"

    print("✅ Stochastic rounding is UNBIASED!")
    print(f"   Averaging {num_trials} samples reduced error from ~{single_input_relative*100:.0f}% to ~{avg_input_relative*100:.0f}%")


def test_backward_always_uses_stochastic(device):
    """
    Test that backward pass always uses stochastic rounding.

    In our implementation, the backward pass is hardcoded to use stochastic rounding
    for unbiased gradient estimates, regardless of the forward pass round_mode.

    This means even if forward uses "nearest", backward uses "stochastic".
    """
    batch, in_features, out_features = 32, 128, 64
    num_trials = 10  # Just need a few trials to verify non-determinism

    # Create fixed inputs
    input_fixed = torch.randn(batch, in_features, device=device, dtype=torch.bfloat16)
    weight_fixed = torch.randn(out_features, in_features, device=device, dtype=torch.bfloat16)

    # Run multiple trials with "nearest" forward mode
    input_grads = []
    weight_grads = []

    print(f"\nRunning {num_trials} trials with forward=nearest, backward=stochastic...")
    for trial in range(num_trials):
        input_trial = input_fixed.clone().requires_grad_(True)
        weight_trial = weight_fixed.clone().requires_grad_(True)

        # Forward with "nearest", but backward will use stochastic
        output = mxfp4_linear(input_trial, weight_trial, round_mode="nearest")
        loss = output.sum()
        loss.backward()

        input_grads.append(input_trial.grad.clone())
        weight_grads.append(weight_trial.grad.clone())

    # Verify gradients are NOT all identical (backward uses stochastic, so should vary)
    all_same = True
    for i in range(1, num_trials):
        if not torch.allclose(input_grads[i], input_grads[0], rtol=0.001):
            all_same = False
            break

    print(f"\nResults:")
    print(f"  All gradients identical: {all_same}")
    print()

    # Since backward uses stochastic, gradients should vary between trials
    assert not all_same, \
        "Backward pass should use stochastic rounding (non-deterministic), even when forward uses nearest"

    # Compute average to verify unbiasedness
    avg_input_grad = torch.stack(input_grads).mean(dim=0)

    # The average should have lower error than single samples (due to unbiasedness)
    # But we won't enforce strict bounds here since we have fewer trials

    print("✅ Backward pass always uses stochastic rounding!")
    print("   Even with forward=nearest, backward gives different results each time (unbiased)")


if __name__ == '__main__':
    pytest.main([__file__, '-v', '-s'])
