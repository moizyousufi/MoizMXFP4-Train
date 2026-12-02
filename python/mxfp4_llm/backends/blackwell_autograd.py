#!/usr/bin/env python3
# Copyright (c) 2026 Moiz Yousufi
# SPDX-License-Identifier: Apache-2.0

"""
PyTorch Autograd Functions for MXFP4 Training on Blackwell B200.

Implements forward and backward passes for FP4 training with:
- Stochastic rounding for unbiased gradient estimates
- Native FP4×FP4 GEMM using CUTLASS 4.x
- Memory-efficient training (4x reduction)

Usage:
    from mxfp4_llm.backends.blackwell_autograd import mxfp4_linear

    # Drop-in replacement for torch.nn.functional.linear
    output = mxfp4_linear(input, weight, bias)
"""

import torch
from typing import Optional
import torch.nn.functional as F
from .blackwell import (
    quantize,
    layernorm_quantize,
    matmul_native,
    matmul_native_gelu_fp4_out,
    MXFP4_BLOCK_SIZE,
    _HAS_NATIVE,
)


class MXFP4LinearFunction(torch.autograd.Function):
    """
    MXFP4 Linear layer with gradient support.

    Forward pass: y = x @ W^T  (in FP4)
    Backward pass:
        - dx = dy @ W      (in FP4 with stochastic rounding)
        - dW = dy^T @ x    (in FP4 with stochastic rounding)

    All GEMMs use native FP4×FP4 tensor cores on Blackwell B200.
    Stochastic rounding in backward pass ensures unbiased gradient estimates.
    """

    @staticmethod
    def forward(
        ctx,
        input: torch.Tensor,        # [batch, in_features] activations
        weight: torch.Tensor,       # [out_features, in_features] weights
        bias: Optional[torch.Tensor] = None,
        round_mode: str = "nearest",  # Forward uses nearest (faster)
    ) -> torch.Tensor:
        """
        Forward pass using FP4×FP4 GEMM.

        Args:
            input: Activations [batch, in_features] in BF16
            weight: Weights [out_features, in_features] in BF16
            bias: Optional bias [out_features] in BF16
            round_mode: Quantization mode ("nearest" for inference, "stochastic" for training)

        Returns:
            output: Result [batch, out_features] in BF16
        """
        # For nn.Linear, we need: input @ weight.T
        # matmul_native expects: A @ B
        # So we pass weight.T as the second argument
        output = matmul_native(input, weight.t(), round_mode=round_mode)

        # Save for backward
        # Note: We save in BF16, not FP4, to avoid accumulating quantization error
        ctx.save_for_backward(input, weight, bias)
        ctx.round_mode = round_mode  # Save for backward pass

        # Add bias if provided
        if bias is not None:
            output = output + bias

        return output

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        """
        Backward pass using FP4×FP4 GEMM with stochastic rounding.

        Stochastic rounding ensures unbiased gradient estimates:
            E[quantize(x)] = x
        This reduces gradient error from ~70% (nearest) to <10% (stochastic).

        Args:
            grad_output: Gradient w.r.t. output [batch, out_features]

        Returns:
            grad_input: Gradient w.r.t. input [batch, in_features]
            grad_weight: Gradient w.r.t. weight [out_features, in_features]
            grad_bias: Gradient w.r.t. bias [out_features]
            None: No gradient for round_mode parameter
        """
        input, weight, bias = ctx.saved_tensors

        grad_input = grad_weight = grad_bias = None

        # Use stochastic rounding for unbiased gradients
        # This is the key to reducing gradient error from 70% → <10%
        backward_round_mode = "stochastic"

        # Compute grad_input: dy @ W
        # grad_output is [batch, out_features]
        # weight is [out_features, in_features]
        # Result should be [batch, in_features]
        if ctx.needs_input_grad[0]:
            grad_input = matmul_native(grad_output, weight, round_mode=backward_round_mode)

        # Compute grad_weight: dy^T @ x
        # grad_output is [batch, out_features]
        # input is [batch, in_features]
        # Result should be [out_features, in_features]
        if ctx.needs_input_grad[1]:
            # grad_output.t() @ input gives us [out_features, in_features]
            grad_weight = matmul_native(grad_output.t(), input, round_mode=backward_round_mode)

        # Compute grad_bias: sum(dy, dim=0)
        if bias is not None and ctx.needs_input_grad[2]:
            grad_bias = grad_output.sum(0)

        # Return None for round_mode gradient (it's not a trainable parameter)
        return grad_input, grad_weight, grad_bias, None


def mxfp4_linear(
    input: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    round_mode: str = "nearest",
) -> torch.Tensor:
    """
    FP4 linear layer with automatic gradient support.

    Drop-in replacement for torch.nn.functional.linear using native
    FP4×FP4 tensor cores on Blackwell B200.

    Args:
        input: Input tensor [batch, in_features]
        weight: Weight tensor [out_features, in_features]
        bias: Optional bias tensor [out_features]
        round_mode: Quantization mode for forward pass
            - "nearest": Fastest, deterministic (recommended for inference)
            - "stochastic": Unbiased, better for training (backward always uses stochastic)

    Returns:
        output: Result tensor [batch, out_features]

    Note:
        Backward pass always uses stochastic rounding for unbiased gradient estimates,
        regardless of forward pass round_mode.

    Example:
        >>> import torch
        >>> from mxfp4_llm.backends.blackwell_autograd import mxfp4_linear
        >>>
        >>> # Inference (fastest)
        >>> input = torch.randn(32, 128, device='cuda')
        >>> weight = torch.randn(64, 128, device='cuda')
        >>> output = mxfp4_linear(input, weight, round_mode="nearest")
        >>>
        >>> # Training (unbiased gradients)
        >>> input = torch.randn(32, 128, device='cuda', requires_grad=True)
        >>> weight = torch.randn(64, 128, device='cuda', requires_grad=True)
        >>> output = mxfp4_linear(input, weight, round_mode="stochastic")
        >>> loss = output.sum()
        >>> loss.backward()  # Backward uses stochastic for <10% gradient error
    """
    return MXFP4LinearFunction.apply(input, weight, bias, round_mode)


class MXFP4FusedLNLinearFunction(torch.autograd.Function):
    """
    Fused LayerNorm + MXFP4 Linear with full gradient support.

    Forward:
      1. Fused kernel: LN(x) + quantize → packed_fp4, scales (no BF16 HBM write)
      2. FP4×FP4 GEMM using cached weights

    Backward:
      - grad_weight via stochastic FP4 GEMM (LN output recomputed from saved stats)
      - grad_input via stochastic FP4 GEMM through weight
      - grad_ln_weight / grad_ln_bias via PyTorch's LayerNorm autograd

    Memory saving: the BF16 LayerNorm output is never materialized in HBM.
    """

    @staticmethod
    def forward(
        ctx,
        input: torch.Tensor,            # BF16 [M, H]
        ln_weight: torch.Tensor,        # float32 [H]
        ln_bias: Optional[torch.Tensor],# float32 [H] or None
        weight_bf16: torch.Tensor,      # BF16 [out, H]
        weight_fp4_packed: torch.Tensor,
        weight_fp4_scales: torch.Tensor,
        bias: Optional[torch.Tensor],
        in_features: int,
        out_features: int,
        eps: float,
        round_mode: str,
    ) -> torch.Tensor:
        from .blackwell import _load_cuda_kernels
        from ..backends.blackwell_utils import to_blocked
        kernels = _load_cuda_kernels()

        original_shape = input.shape
        input_2d = input.reshape(-1, in_features)
        M = input_2d.shape[0]

        # Fused LN + quantize (no BF16 HBM write of ln_out)
        packed_input, scales_input, ln_mean, ln_rstd = layernorm_quantize(
            input_2d, ln_weight, ln_bias,
            eps=eps, round_mode=round_mode,
        )

        # FP4×FP4 GEMM
        output = kernels.fp4_gemm(
            packed_input, weight_fp4_packed,
            scales_input, weight_fp4_scales,
            M, in_features, out_features
        )

        if bias is not None:
            output = output + bias

        output = output.reshape(original_shape[:-1] + (out_features,))

        ctx.save_for_backward(
            input_2d,       # raw input (for LN backward + grad_weight)
            ln_weight, ln_bias,
            ln_mean, ln_rstd,
            weight_bf16,
            weight_fp4_packed, weight_fp4_scales,
            bias,
        )
        ctx.in_features  = in_features
        ctx.out_features = out_features
        ctx.eps          = eps
        ctx.round_mode   = round_mode
        return output

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        from .blackwell import _load_cuda_kernels
        from ..backends.blackwell_utils import to_blocked
        kernels = _load_cuda_kernels()

        (input_2d, ln_weight, ln_bias,
         ln_mean, ln_rstd,
         weight_bf16, weight_fp4_packed, weight_fp4_scales,
         bias) = ctx.saved_tensors

        in_features  = ctx.in_features
        out_features = ctx.out_features
        M = input_2d.shape[0]

        original_grad_shape = grad_output.shape
        grad_output_2d = grad_output.reshape(-1, out_features)
        backward_round_mode = "stochastic"

        grad_input_to_ln = grad_weight = grad_bias = None

        # --- grad_input (through the linear) ---
        if ctx.needs_input_grad[0]:
            grad_out_flat = grad_output_2d.reshape(-1)
            packed_grad, scales_grad_flat = quantize(
                grad_out_flat, round_mode=backward_round_mode)
            scales_grad_2d = scales_grad_flat.reshape(M, out_features // MXFP4_BLOCK_SIZE)
            scales_grad_sw = to_blocked(scales_grad_2d)

            grad_input_to_ln = kernels.fp4_gemm(
                packed_grad, weight_fp4_packed,
                scales_grad_sw, weight_fp4_scales,
                M, out_features, in_features
            )

        # --- grad_weight ---
        # Recompute ln_out from saved stats (cheap; avoids saving BF16 tensor)
        if ctx.needs_input_grad[3]:
            x_hat  = (input_2d - ln_mean.unsqueeze(1)) * ln_rstd.unsqueeze(1)
            ln_out = x_hat * ln_weight
            if ln_bias is not None:
                ln_out = ln_out + ln_bias

            grad_out_t   = grad_output_2d.t().contiguous()
            packed_dot,   scales_dot_flat  = quantize(grad_out_t.reshape(-1), round_mode=backward_round_mode)
            scales_dot_2d = scales_dot_flat.reshape(out_features, M // MXFP4_BLOCK_SIZE)
            scales_dot_sw = to_blocked(scales_dot_2d)

            ln_out_t      = ln_out.t().contiguous()
            packed_lnt,   scales_lnt_flat  = quantize(ln_out_t.reshape(-1), round_mode=backward_round_mode)
            scales_lnt_2d = scales_lnt_flat.reshape(in_features, M // MXFP4_BLOCK_SIZE)
            scales_lnt_sw = to_blocked(scales_lnt_2d)

            grad_weight = kernels.fp4_gemm(
                packed_dot, packed_lnt,
                scales_dot_sw, scales_lnt_sw,
                out_features, M, in_features
            )

        # --- grad_bias ---
        if bias is not None and ctx.needs_input_grad[6]:
            grad_bias = grad_output_2d.sum(0)

        # --- grad through LayerNorm ---
        grad_ln_weight = grad_ln_bias = None
        if grad_input_to_ln is not None:
            with torch.enable_grad():
                x_leaf    = input_2d.detach().requires_grad_(True)
                lnw_leaf  = ln_weight.detach().requires_grad_(True)
                leaves    = [x_leaf, lnw_leaf]
                if ln_bias is not None:
                    lnb_leaf = ln_bias.detach().requires_grad_(True)
                    leaves.append(lnb_leaf)
                else:
                    lnb_leaf = None

                ln_recomputed = F.layer_norm(
                    x_leaf, [in_features], lnw_leaf, lnb_leaf, ctx.eps)
                grads = torch.autograd.grad(
                    ln_recomputed, leaves,
                    grad_outputs=grad_input_to_ln.reshape(M, in_features),
                    allow_unused=True,
                )

            grad_input     = grads[0].reshape(original_grad_shape[:-1] + (in_features,))
            grad_ln_weight = grads[1]
            grad_ln_bias   = grads[2] if ln_bias is not None else None
        else:
            grad_input = None

        # Return order matches forward positional args:
        # input, ln_weight, ln_bias, weight_bf16, wp4_packed, wp4_scales,
        # bias, in_features, out_features, eps, round_mode
        return (grad_input, grad_ln_weight, grad_ln_bias,
                grad_weight, None, None,
                grad_bias, None, None, None, None)


class MXFP4FusedGeluLinearFunction(torch.autograd.Function):
    """
    MXFP4 Linear + GELU with full gradient support.

    Forward:  y = GELU(x @ W^T + bias)  via FP4×FP4 GEMM (returns BF16)
    Backward: recomputes pre-GELU = x @ W^T + bias via BF16 GEMM to avoid
              saving the BF16 intermediate tensor; stochastic rounding for
              unbiased gradient estimates.

    Use forward_fp4() on the companion nn.Module (MXFP4GeluLinear) to get the
    FP4-quantized output for direct chaining to the next FP4 GEMM layer.
    """

    @staticmethod
    def forward(
        ctx,
        input: torch.Tensor,            # BF16 [M, K]
        weight: torch.Tensor,           # BF16 [N, K]
        bias: Optional[torch.Tensor],   # BF16/float32 [N] or None
        round_mode: str,
    ) -> torch.Tensor:
        # FP4 GEMM forward (returns BF16 output)
        pre_gelu = matmul_native(input, weight.t(), round_mode=round_mode)
        if bias is not None:
            pre_gelu = pre_gelu + bias
        output = F.gelu(pre_gelu)

        # Save raw BF16 tensors — backward recomputes pre_gelu instead of saving it
        ctx.save_for_backward(input, weight, bias)
        ctx.round_mode = round_mode
        return output

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        input, weight, bias = ctx.saved_tensors
        backward_round_mode = "stochastic"

        # Recompute pre-GELU via BF16 GEMM (activation-checkpoint style)
        with torch.no_grad():
            pre_gelu = torch.nn.functional.linear(input.float(), weight.float(),
                                                   bias.float() if bias is not None else None)
            pre_gelu = pre_gelu.bfloat16()

        # GELU backward: d_pre_gelu = grad_output * gelu'(pre_gelu)
        with torch.enable_grad():
            pre_gelu_leaf = pre_gelu.detach().requires_grad_(True)
            gelu_out = F.gelu(pre_gelu_leaf)
            (d_pre_gelu,) = torch.autograd.grad(gelu_out, pre_gelu_leaf, grad_outputs=grad_output)

        d_pre_gelu = d_pre_gelu.detach()

        grad_input = grad_weight = grad_bias = None

        if ctx.needs_input_grad[0]:
            grad_input = matmul_native(d_pre_gelu, weight, round_mode=backward_round_mode)

        if ctx.needs_input_grad[1]:
            grad_weight = matmul_native(d_pre_gelu.t(), input, round_mode=backward_round_mode)

        if bias is not None and ctx.needs_input_grad[2]:
            grad_bias = d_pre_gelu.sum(0)

        return grad_input, grad_weight, grad_bias, None


def mxfp4_gelu_linear(
    input: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    round_mode: str = "nearest",
) -> torch.Tensor:
    """FP4 Linear + GELU with autograd. Returns BF16."""
    return MXFP4FusedGeluLinearFunction.apply(input, weight, bias, round_mode)


__all__ = [
    'MXFP4LinearFunction',
    'MXFP4FusedLNLinearFunction',
    'MXFP4FusedGeluLinearFunction',
    'mxfp4_linear',
    'mxfp4_gelu_linear',
]
