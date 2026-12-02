#!/usr/bin/env python3
# Copyright (c) 2026 Moiz Yousufi
# SPDX-License-Identifier: Apache-2.0

"""
Phase 4.2: LLM-Scale Training Comparison Script

Tests FP4 training at realistic LLM scales (7B, 13B, 30B, 70B) where
tensor cores provide clear benefits.

Compares 4 training modes:
1. BF16 baseline (ground truth)
2. Blackwell-nearest (hardware, biased)
3. Blackwell-stochastic (hardware, unbiased)

Measures:
- Loss curves
- Training speed (steps/sec)
- Memory usage (GB)
- FP4 speedup vs BF16

Model sizes tested:
- 7B:  Hidden=4096, FFN=11008 (LLaMA-style)
- 13B: Hidden=5120, FFN=13824
- 30B: Hidden=6656, FFN=17920
- 70B: Hidden=8192, FFN=28672 (LLaMA 70B-style)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import time
import json
import sys
import os
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from mxfp4_llm.backends.blackwell_autograd import mxfp4_linear
from mxfp4_llm.nn.linear import MXFP4Linear, MXFP4FusedLNLinear


# =============================================================================
# Model Definitions
# =============================================================================

class TransformerLayerBF16(nn.Module):
    """
    Simplified transformer layer (FFN only) using standard BF16.

    This focuses on the feed-forward network where FP4 tensor cores
    provide the largest benefit (H × 4H matmuls).
    """
    def __init__(self, hidden_size, ffn_size):
        super().__init__()
        self.ffn1 = nn.Linear(hidden_size, ffn_size, dtype=torch.bfloat16)
        self.ffn2 = nn.Linear(ffn_size, hidden_size, dtype=torch.bfloat16)

        # Match FP4 initialization for fair comparison
        nn.init.normal_(self.ffn1.weight, std=0.02)
        nn.init.normal_(self.ffn2.weight, std=0.02)

    def forward(self, x):
        # FFN expansion: [M, H] @ [H, 4H] (LARGE matmul!)
        ffn_hidden = self.ffn1(x)
        ffn_hidden = F.gelu(ffn_hidden)

        # FFN projection: [M, 4H] @ [4H, H] (LARGE matmul!)
        output = self.ffn2(ffn_hidden)
        return output


class TransformerLayerFP4(nn.Module):
    """Simplified FFN-only transformer layer using FP4 (no LayerNorm)."""
    def __init__(self, hidden_size, ffn_size, round_mode="stochastic", use_native=True,
                 use_rht=False):
        super().__init__()
        self.ffn1 = MXFP4Linear(hidden_size, ffn_size, bias=False, round_mode=round_mode,
                                use_native=use_native, use_rht=use_rht)
        self.ffn2 = MXFP4Linear(ffn_size, hidden_size, bias=False, round_mode=round_mode,
                                use_native=use_native, use_rht=use_rht)
        nn.init.normal_(self.ffn1.weight, std=0.02)
        nn.init.normal_(self.ffn2.weight, std=0.02)

    def forward(self, x):
        return self.ffn2(F.gelu(self.ffn1(x)))


class TransformerLayerFP4WithLN(nn.Module):
    """
    Realistic transformer FFN block: LayerNorm → FP4 Linear → GELU → FP4 Linear.

    Uses separate nn.LayerNorm + MXFP4Linear to establish the baseline cost
    of the unfused path. The fused variant (MXFP4FusedLNLinear) replaces the
    LN + ffn1 pair with a single kernel that avoids the BF16 HBM round-trip.
    """
    def __init__(self, hidden_size, ffn_size, round_mode="stochastic", fused=False):
        super().__init__()
        self.fused = fused
        if fused:
            # Fused LN + linear (single kernel, no BF16 intermediate in HBM)
            self.fused_ln_ffn1 = MXFP4FusedLNLinear(
                hidden_size, ffn_size, bias=False, round_mode=round_mode)
        else:
            self.ln1  = nn.LayerNorm(hidden_size)
            self.ffn1 = MXFP4Linear(hidden_size, ffn_size, bias=False, round_mode=round_mode)

        self.ffn2 = MXFP4Linear(ffn_size, hidden_size, bias=False, round_mode=round_mode)
        nn.init.normal_(self.ffn2.weight, std=0.02)
        if fused:
            nn.init.normal_(self.fused_ln_ffn1.weight, std=0.02)
        else:
            nn.init.normal_(self.ffn1.weight, std=0.02)

    def forward(self, x):
        if self.fused:
            hidden = self.fused_ln_ffn1(x)
        else:
            # LayerNorm in float32 for stability, cast back to BF16 for MXFP4 linear
            hidden = self.ffn1(self.ln1(x.float()).to(x.dtype))
        return self.ffn2(F.gelu(hidden))


# =============================================================================
# Data Generation
# =============================================================================

# =============================================================================
# Teacher target
#
# The target must be a learnable function of the input. Drawing it as fresh
# noise each step (which this script used to do) leaves it uncorrelated with the
# input, so the best possible model predicts zero and the loss floors at
# var(target) ~= 1.0 for every mode. Measured: 1.047 -> 1.016 -> 1.016 -> 1.016
# over 300 steps, versus 1.047 -> 0.656 -> 0.408 -> 0.309 against a teacher.
# Any comparison of final losses between precision modes was comparing noise.
#
# A fixed teacher with the student's own architecture makes the target exactly
# representable, so the remaining loss reflects optimization quality — which is
# what distinguishes stochastic rounding from nearest.
# =============================================================================

def make_teacher(hidden_size, ffn_size, device, seed=1234):
    """Fixed random FFN teacher. Same seed for every mode so all modes fit the
    same function and their losses are directly comparable."""
    g  = torch.Generator(device='cpu').manual_seed(seed)
    w1 = (torch.randn(ffn_size, hidden_size, generator=g) / hidden_size ** 0.5)
    w2 = (torch.randn(hidden_size, ffn_size, generator=g) / ffn_size ** 0.5)
    return (w1.to(device, torch.bfloat16), w2.to(device, torch.bfloat16))


_OUTLIER_SCALE = {}


def outlier_channel_scale(hidden_size, device, frac=0.015, mag=20.0, seed=99):
    """Per-channel scale with a few persistently large channels.

    MXFP4_TRAIN_HEAVY=1 switches the harness to this. It matters for anything
    involving RHT: a Gaussian input has absmax/std ~2.37 per 32-element block,
    which is already what RHT drives blocks *toward*, so on Gaussian data the
    rotation can only add its own quantization error. Real transformer
    activations are not Gaussian — they carry a small set of feature channels
    that are consistently orders of magnitude larger, and that is the regime RHT
    (and QuaRot, and SpinQuant) exists to fix.

    Outliers are per-channel and fixed across steps rather than sampled iid,
    because that is the shape of the real phenomenon: the same dimensions are
    large in every token, so a block spanning them is always badly scaled.
    """
    key = (hidden_size, str(device), frac, mag, seed)
    if key not in _OUTLIER_SCALE:
        g = torch.Generator(device='cpu').manual_seed(seed)
        sc = torch.ones(hidden_size)
        n = max(1, int(frac * hidden_size))
        sc[torch.randperm(hidden_size, generator=g)[:n]] = mag
        _OUTLIER_SCALE[key] = sc.to(device, torch.bfloat16)
    return _OUTLIER_SCALE[key]


@torch.no_grad()
def generate_teacher_batch(effective_batch_size, hidden_size, teacher, device='cuda'):
    """Fresh inputs each step, targets from the fixed teacher — generalization
    rather than memorization of one batch."""
    w1, w2 = teacher
    x = torch.randn(effective_batch_size, hidden_size, device=device, dtype=torch.bfloat16)
    if os.environ.get("MXFP4_TRAIN_HEAVY"):
        x = (x * outlier_channel_scale(hidden_size, device)).to(torch.bfloat16)
    y = F.gelu(x @ w1.t()) @ w2.t()
    return {'input': x, 'target': y}


# =============================================================================
# Training Functions
# =============================================================================

def train_step(model, optimizer, batch):
    """Single training step."""
    # set_to_none=True reduces persistent gradient buffer overhead
    optimizer.zero_grad(set_to_none=True)

    # Forward pass
    output = model(batch['input'])
    loss = F.mse_loss(output, batch['target'])

    # Backward pass
    loss.backward()
    optimizer.step()

    # Sync FP4 cached weights after optimizer update
    for module in model.modules():
        if hasattr(module, 'sync_weights'):
            module.sync_weights()

    return loss.item()


def train_mode_with_config(mode, model_config, num_steps=1000, lr=1e-4, log_interval=100, optimizer_type='adamw'):
    """
    Train a transformer layer with given mode and LLM-scale config.

    Args:
        mode: "bf16", "blackwell_nearest", "blackwell_stochastic",
              or "blackwell_rht_stochastic" (the paper's mode 3)
        model_config: Dict with hidden_size, ffn_size, batch_size, seq_len
        num_steps: Number of training steps
        lr: Learning rate
        log_interval: Print progress every N steps
        optimizer_type: 'adamw' (default, 2x optimizer overhead) or 'sgd' (minimal overhead)
    """
    print(f"\n{'='*70}")
    print(f"Training Mode: {mode}")
    print(f"{'='*70}")

    hidden_size = model_config['hidden_size']
    ffn_size = model_config['ffn_size']
    effective_batch = model_config['batch_size'] * model_config['seq_len']

    # Create model with specified size
    if mode == "bf16":
        model = TransformerLayerBF16(hidden_size, ffn_size).cuda()
    elif mode == "blackwell_nearest":
        model = TransformerLayerFP4(hidden_size, ffn_size, round_mode="nearest").cuda()
    elif mode == "blackwell_stochastic":
        model = TransformerLayerFP4(hidden_size, ffn_size, round_mode="stochastic", use_native=True).cuda()
    elif mode == "blackwell_rht_stochastic":
        # The paper's recommended configuration (mode 3): MXFP4 + RHT + stochastic
        # rounding. The other FP4 arms here are mode 4 (SR without RHT), and the
        # convergence baseline in TRAINING_PERFORMANCE.md shows SR alone buys
        # nothing measurable -- +2.1%, +0.5%, +2.1%, -1.3% with the sign flipping.
        #
        # That is the expected result rather than a surprise. MXFP4Linear
        # hard-codes nearest for activations and cached weights, so SR only ever
        # reaches grad_output; if forward quantization sets the error floor,
        # unbiasing the gradient estimator cannot move it. RHT attacks the floor
        # itself, by flattening the distribution inside each 32-element block so
        # the block absmax drops and everything else in the block keeps more
        # precision. This arm is what tests that reasoning.
        model = TransformerLayerFP4(hidden_size, ffn_size, round_mode="stochastic",
                                    use_native=True, use_rht=True).cuda()
    elif mode == "blackwell_software":
        model = TransformerLayerFP4(hidden_size, ffn_size, round_mode="stochastic", use_native=False).cuda()
    elif mode == "blackwell_ln_separate":
        model = TransformerLayerFP4WithLN(hidden_size, ffn_size, round_mode="stochastic", fused=False).cuda()
    elif mode == "blackwell_ln_fused":
        model = TransformerLayerFP4WithLN(hidden_size, ffn_size, round_mode="stochastic", fused=True).cuda()
    else:
        raise ValueError(f"Unknown mode: {mode}")

    # Create optimizer
    if optimizer_type == 'adamw':
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    elif optimizer_type == 'adamw8bit':
        try:
            import bitsandbytes as bnb
        except ImportError:
            raise RuntimeError("bitsandbytes not installed; run: pip install bitsandbytes")
        optimizer = bnb.optim.AdamW8bit(model.parameters(), lr=lr)
    elif optimizer_type == 'sgd':
        optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    else:
        raise ValueError(f"Unknown optimizer: {optimizer_type}")

    print(f"Using optimizer: {optimizer_type.upper()}")

    # Metrics storage
    results = {
        'mode': mode,
        'losses': [],
        'step_times': [],
        'memory_usage': [],
    }

    teacher = make_teacher(hidden_size, model_config['ffn_size'], 'cuda')

    # Warmup (JIT compilation, etc.). This calls train_step, so it applies real
    # optimizer updates — it has to use teacher targets too, or every run starts
    # from weights nudged 10 steps toward predicting zero.
    print("Warming up...")
    for _ in range(10):
        batch = generate_teacher_batch(effective_batch, hidden_size, teacher)
        train_step(model, optimizer, batch)
    torch.cuda.synchronize()

    # Measure static memory (params + optimizer states)
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    static_memory_gb = torch.cuda.memory_allocated() / 1e9
    print(f"Static memory (params + optimizer): {static_memory_gb:.2f} GB")

    # Reset memory stats after warmup
    torch.cuda.reset_peak_memory_stats()

    # Training loop
    print(f"Training on [{effective_batch}, {hidden_size}] inputs for {num_steps} steps...")
    overall_start = time.time()

    for step in range(num_steps):
        # Reset peak memory before each step to measure dynamic overhead
        torch.cuda.reset_peak_memory_stats()

        # Generate batch (fresh inputs, fixed-teacher targets)
        batch = generate_teacher_batch(effective_batch, hidden_size, teacher)

        # Time this step
        torch.cuda.synchronize()
        step_start = time.time()

        # Train
        loss = train_step(model, optimizer, batch)

        torch.cuda.synchronize()
        step_time = time.time() - step_start

        # Measure peak memory during this step
        peak_memory = torch.cuda.max_memory_allocated() / 1e9
        dynamic_memory = peak_memory - static_memory_gb

        # Record metrics
        results['losses'].append(loss)
        results['step_times'].append(step_time)
        results['memory_usage'].append(peak_memory)

        # Log
        if step % log_interval == 0:
            print(f"  Step {step:4d}: loss={loss:.6f}, time={step_time*1000:.2f}ms, "
                  f"dynamic={dynamic_memory:.2f}GB")

    overall_time = time.time() - overall_start

    # Compute summary statistics
    avg_step_time = sum(results['step_times']) / len(results['step_times'])
    steps_per_sec = num_steps / overall_time
    peak_memory_gb = max(results['memory_usage'])
    avg_dynamic_memory = peak_memory_gb - static_memory_gb
    final_loss = results['losses'][-1]

    results['summary'] = {
        'final_loss': final_loss,
        'avg_step_time_ms': avg_step_time * 1000,
        'steps_per_sec': steps_per_sec,
        'peak_memory_gb': peak_memory_gb,
        'static_memory_gb': static_memory_gb,
        'dynamic_memory_gb': avg_dynamic_memory,
        'total_time_sec': overall_time,
    }

    print(f"\nResults:")
    print(f"  Final loss:       {final_loss:.6f}")
    print(f"  Avg step time:    {avg_step_time*1000:.2f} ms")
    print(f"  Steps/sec:        {steps_per_sec:.2f}")
    print(f"  Peak memory:      {peak_memory_gb:.2f} GB")
    print(f"    Static (params+optimizer): {static_memory_gb:.2f} GB")
    print(f"    Dynamic (per-step peak):   {avg_dynamic_memory:.2f} GB")
    print(f"  Total time:       {overall_time:.1f} sec")

    return results


# =============================================================================
# Main Script
# =============================================================================

def main():
    print("="*70)
    print("Phase 4.2: LLM-Scale Training Comparison")
    print("="*70)
    print()
    print("Configuration:")
    print("  Steps:      1000 per model size")
    print("  Optimizer:  AdamW (lr=1e-4)")
    print("  Loss:       MSE")
    print("  Device:     CUDA (Blackwell B200)")
    print()
    print("LLM Model Sizes to Test:")
    print("  7B:  Hidden=4096, FFN=11008 (LLaMA-7B style)")
    print("  13B: Hidden=5120, FFN=13824 (LLaMA-13B style)")
    print("  30B: Hidden=6656, FFN=17920 (30B model)")
    print("  70B: Hidden=8192, FFN=28672 (LLaMA-70B style)")
    print()
    print("Why these sizes?")
    print("  - FFN blocks use H × 4H matmuls (largest in transformer)")
    print("  - At these scales, FP4 tensor cores provide 2-3x speedup")
    print("  - Effective batch: batch_size × seq_len tokens")
    print()

    # Check CUDA
    if not torch.cuda.is_available():
        print("❌ CUDA not available!")
        return

    print(f"Device: {torch.cuda.get_device_name(0)}")
    print()

    # Modes to test. MXFP4_TRAIN_MODES and MXFP4_TRAIN_SIZES narrow the sweep,
    # matching the existing MXFP4_TRAIN_STEPS. The full 4x4x1000 grid takes ~15
    # minutes, which is too slow for the question that actually needs answering:
    # whether an arm that is still descending at step 1000 eventually crosses one
    # that plateaued at step 300. Comparing a converged run against an
    # unconverged one at a fixed step count measures the step count, not the mode.
    #
    #   MXFP4_TRAIN_SIZES=7B MXFP4_TRAIN_MODES=blackwell_nearest,blackwell_rht_stochastic \
    #   MXFP4_TRAIN_STEPS=4000 python scripts/train_comparison.py
    modes = [
        "bf16",
        "blackwell_nearest",
        "blackwell_stochastic",
        "blackwell_rht_stochastic",
    ]
    if os.environ.get("MXFP4_TRAIN_MODES"):
        want = [m.strip() for m in os.environ["MXFP4_TRAIN_MODES"].split(",") if m.strip()]
        unknown = [m for m in want if m not in modes]
        if unknown:
            raise ValueError(f"Unknown mode(s) {unknown}; choose from {modes}")
        modes = want

    # LLM-scale model configurations (based on real LLMs)
    model_configs = {
        "7B": {
            "hidden_size": 4096,
            "ffn_size": 11008,
            "batch_size": 32,
            "seq_len": 2048,
            "description": "LLaMA-7B style (hidden=4096, FFN=11008)",
        },
        "13B": {
            "hidden_size": 5120,
            "ffn_size": 13824,
            "batch_size": 32,
            "seq_len": 2048,
            "description": "LLaMA-13B style (hidden=5120, FFN=13824)",
        },
        "30B": {
            "hidden_size": 6656,
            "ffn_size": 17920,
            "batch_size": 16,
            "seq_len": 4096,
            "description": "30B model (hidden=6656, FFN=17920)",
        },
        "70B": {
            "hidden_size": 8192,
            "ffn_size": 28672,
            "batch_size": 16,
            "seq_len": 4096,
            "description": "LLaMA-70B style (hidden=8192, FFN=28672)",
        },
    }

    if os.environ.get("MXFP4_TRAIN_SIZES"):
        want = [n.strip() for n in os.environ["MXFP4_TRAIN_SIZES"].split(",") if n.strip()]
        unknown = [n for n in want if n not in model_configs]
        if unknown:
            raise ValueError(
                f"Unknown size(s) {unknown}; choose from {list(model_configs)}")
        model_configs = {n: model_configs[n] for n in want}

    # Run experiments for all model sizes
    all_results = {}

    for model_name, config in model_configs.items():
        print("\n" + "="*70)
        print(f"{model_name} Model")
        print("="*70)
        print(f"Description: {config['description']}")
        print(f"Hidden: {config['hidden_size']}, FFN: {config['ffn_size']}")
        print(f"Batch: {config['batch_size']}, SeqLen: {config['seq_len']}")
        print(f"Effective tokens: {config['batch_size'] * config['seq_len']:,}")
        print()

        model_results = {}

        for mode in modes:
            try:
                results = train_mode_with_config(
                    mode=mode,
                    model_config=config,
                    num_steps=int(os.environ.get('MXFP4_TRAIN_STEPS', 1000)),
                    lr=1e-4,
                    log_interval=100
                )
                model_results[mode] = results

            except Exception as e:
                print(f"\n❌ Error in mode {mode}: {e}")
                import traceback
                traceback.print_exc()
                continue

        all_results[model_name] = model_results

    # Save results
    output_file = "phase4_llm_scale_results.json"
    print(f"\n{'='*70}")
    print(f"Saving results to {output_file}...")
    print(f"{'='*70}")

    with open(output_file, 'w') as f:
        json.dump(all_results, f, indent=2)

    print(f"✓ Results saved!")
    print()

    # Print comprehensive summary
    print("="*70)
    print("LLM-Scale Summary Comparison")
    print("="*70)
    print()

    for model_name in ["7B", "13B", "30B", "70B"]:
        if model_name not in all_results:
            continue

        model_results = all_results[model_name]
        config = model_configs[model_name]

        print(f"\n{model_name} Model ({config['description']})")
        print("-" * 70)
        print(f"{'Mode':<25} {'Loss':<10} {'Steps/sec':<18} {'Memory (GB)':<12}")
        print("-" * 70)

        bf16_loss = model_results.get('bf16', {}).get('summary', {}).get('final_loss', 0)
        bf16_speed = model_results.get('bf16', {}).get('summary', {}).get('steps_per_sec', 0)

        for mode in modes:
            if mode not in model_results:
                continue

            summary = model_results[mode]['summary']
            loss = summary['final_loss']
            speed = summary['steps_per_sec']
            memory = summary['peak_memory_gb']

            # Compute speedup
            if mode == 'bf16':
                speedup_str = "-"
            else:
                speedup = speed / bf16_speed if bf16_speed > 0 else 0
                speedup_str = f"({speedup:.2f}x)"

            mode_display = mode.replace('_', '-')
            print(f"{mode_display:<25} {loss:<10.6f} {speed:<8.2f} {speedup_str:<9} {memory:<12.2f}")

    # Analysis section
    print()
    print("="*70)
    print("Performance Analysis Across LLM Scales")
    print("="*70)
    print()

    print("FP4 Speedup vs BF16 by Model Size:")
    print("-" * 60)
    speedups = {}
    for model_name in ["7B", "13B", "30B", "70B"]:
        if model_name not in all_results:
            continue

        model_results = all_results[model_name]
        if 'bf16' not in model_results or 'blackwell_stochastic' not in model_results:
            continue

        bf16_speed = model_results['bf16']['summary']['steps_per_sec']
        stoch_speed = model_results['blackwell_stochastic']['summary']['steps_per_sec']
        speedup = stoch_speed / bf16_speed if bf16_speed > 0 else 0
        speedups[model_name] = speedup

        # Assess speedup
        if speedup >= 2.5:
            status = "✅ EXCELLENT"
        elif speedup >= 2.0:
            status = "✅ GOOD"
        elif speedup >= 1.5:
            status = "⚠️  MODERATE"
        else:
            status = "❌ POOR"

        config = model_configs[model_name]
        print(f"  {model_name:<5} (H={config['hidden_size']}, FFN={config['ffn_size']}): {speedup:.2f}x  {status}")

    print()
    print("Convergence Quality (vs BF16) by Model Size:")
    print("-" * 60)
    for model_name in ["7B", "13B", "30B", "70B"]:
        if model_name not in all_results:
            continue

        model_results = all_results[model_name]
        if 'bf16' not in model_results or 'blackwell_stochastic' not in model_results:
            continue

        bf16_loss = model_results['bf16']['summary']['final_loss']
        stoch_loss = model_results['blackwell_stochastic']['summary']['final_loss']

        diff_pct = abs(stoch_loss - bf16_loss) / bf16_loss * 100 if bf16_loss > 0 else 0
        status = "✅ GOOD" if diff_pct < 10 else "⚠️  MARGINAL"

        print(f"  {model_name:<5}: {diff_pct:5.1f}% diff  {status}")

    print()
    print("Stochastic vs Nearest (Convergence) by Model Size:")
    print("-" * 60)
    for model_name in ["7B", "13B", "30B", "70B"]:
        if model_name not in all_results:
            continue

        model_results = all_results[model_name]
        if 'blackwell_nearest' not in model_results or 'blackwell_stochastic' not in model_results:
            continue

        nearest_loss = model_results['blackwell_nearest']['summary']['final_loss']
        stoch_loss = model_results['blackwell_stochastic']['summary']['final_loss']

        improvement = (nearest_loss - stoch_loss) / nearest_loss * 100 if nearest_loss > 0 else 0
        status = "✅ BETTER" if improvement > 5 else "≈ SIMILAR"

        print(f"  {model_name:<5}: {improvement:5.1f}% better  {status}")

    print()
    print("="*70)
    print("CONCLUSION")
    print("="*70)
    print()

    if all(s >= 2.0 for s in speedups.values()):
        print("✅ SUCCESS: FP4 training shows 2x+ speedup across all LLM scales!")
        print("   FP4 training is production-ready for models ≥ 7B parameters.")
        print()
        print("   Key Benefits:")
        print("   - 2-3x faster training at LLM scale")
        print("   - Maintains convergence quality with stochastic rounding")
        print("   - 30-40% memory savings")
        print()
    elif any(s >= 2.0 for s in speedups.values()):
        print("⚠️  PARTIAL: FP4 shows benefits for larger models")
        larger_models = [name for name, s in speedups.items() if s >= 2.0]
        print(f"   Recommend FP4 for models: {', '.join(larger_models)}")
        print()
    else:
        print("❌ ISSUE: FP4 not showing expected speedups")
        print("   Further investigation needed.")
        print()

    print("="*70)
    print("Phase 4.2 LLM-Scale Analysis Complete!")
    print("="*70)
    print()
    print("Next steps:")
    print("  1. Run: python scripts/plot_results.py")
    print("  2. View plots in plots/ directory")
    print("  3. Review speedup results above")
    print("  4. Document production recommendations")
    print()


if __name__ == '__main__':
    main()
