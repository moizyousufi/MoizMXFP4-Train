#!/usr/bin/env python3
# Copyright (c) 2026 Moiz Yousufi
# SPDX-License-Identifier: Apache-2.0

"""
MXFP4 Linear Layer with Dual-Cached Quantized Weights.

Caches the weight matrix in two orientations so neither the forward pass
nor the grad_input backward pass requires on-the-fly weight quantization:

  Forward:     input [M,K]  @ weight    [N,K]^T → output [M,N]
               B_stored = weight    [out, in],  scales [out, in//32]
  Grad-input:  grad   [M,K] @ weight.T [N,K]^T → grad_input [M,N]
               B_stored = weight.T [in, out],   scales [in, out//32]

Only grad_weight (= grad_output.T @ input) still quantizes on the fly
because both operands change every step.

Usage:
    from mxfp4_llm.nn.linear import MXFP4Linear

    # Drop-in replacement for nn.Linear
    layer = MXFP4Linear(4096, 11008, round_mode="stochastic")
    output = layer(input)
"""

import os
import torch
import torch.nn as nn
from typing import Optional
from ..backends.blackwell import (
    quantize,
    quantize_dual_output,
    _load_cuda_kernels,
    MXFP4_BLOCK_SIZE,
    _HAS_NATIVE,
)
from ..backends.blackwell_utils import to_blocked
from ..backends.blackwell_autograd import MXFP4FusedLNLinearFunction, MXFP4FusedGeluLinearFunction
from ..backends.blackwell import matmul_native_gelu_fp4_out

# Minimum weight element count (out_features * in_features) for the FP4
# grad_weight path. Below this, quantization overhead exceeds the GEMM savings
# and backward falls back to BF16 torch.mm. Forward and backward must agree on
# this gate — forward caches the transposed input FP4 that backward consumes.
#
# Taking the path is not free: forward must emit the input in both orientations
# so backward can skip re-quantizing it, which costs forward time to save more
# in backward. That trade only pays above a certain layer size.
#
# The cutoff depends on how fast quantize_dual_output is, so it moves whenever
# that kernel changes. History on B200 (scripts/profile_full_training_step.py,
# batch=16 x seq=4096):
#
#   Against the scalar-load kernel, 200M was right:
#     30B (6656x17920 = 119M): forward 0.26 -> 0.38, backward 0.54 -> 0.45.
#                              Net zero — 0.91s either way.
#     70B (8192x28672 = 235M): 1.90 -> 1.60s. Clear win.
#
#   The vectorized kernel is 1.85-2.82x faster, so 100M was tried next. At 30B
#   (119M) the gate turned out to be pure upside: forward did NOT rise (0.21 ->
#   0.20s -- emitting both orientations is now nearly free), while backward fell
#   0.56 -> 0.41s from the FP4 grad_weight GEMM. 30B went 1.42x -> 1.82x.
#
# Sweeping the floor to 0 on B200 then showed every measured size wins with the
# path always on, so there is no floor left to keep (30B and 70B sit above both
# thresholds and were unchanged, which validates the comparison):
#     7B  (4096x11008 =  45M): 0.34 -> 0.33s, 1.41x -> 1.47x
#     13B (5120x13824 =  71M): 0.52 -> 0.45s, 1.40x -> 1.66x  (bwd 0.35 -> 0.28)
#     30B (119M) and 70B (235M): unchanged, controls
#
# 45M is the smallest layer measured. Below that the grad_weight GEMM
# ([out, batch] @ [batch, in]) has fewer output tiles and could stop filling the
# GPU, so a floor may still be wanted for small models -- set one with:
#
#   MXFP4_GRADW_MIN_PARAMS=45000000 python scripts/profile_full_training_step.py
#
# Run-to-run noise on one box is about +/-0.04x, so treat smaller differences
# as noise when retuning this.
_FP4_GRADW_MIN_PARAMS = int(os.environ.get("MXFP4_GRADW_MIN_PARAMS", 0))

_COMPILE_BOUNDARY = os.environ.get("MXFP4_COMPILE_BOUNDARY", "trace")
if _COMPILE_BOUNDARY not in ("trace", "opaque"):
    raise ValueError("MXFP4_COMPILE_BOUNDARY must be 'trace' or 'opaque'")


# Where a layer's grad_weight goes.
#
# None (default): backward returns it and autograd accumulates it into
# weight.grad -- with gradient accumulation that is a weight-sized BF16
# read-add-write per micro-batch per layer, and on B200 it is 3.5% of an
# H=8192 step (LLM_Project/benchmarks/20261130_power_audit.md).
#
# "assign" / "add": a layer that has a gradient sink (attach_grad_sinks) writes
# its grad_weight straight into the sink -- which IS weight.grad -- from the
# grad_weight GEMM's epilogue: "assign" overwrites (the first micro-batch of an
# optimizer step), "add" accumulates (C = A@B + C, the later ones). Backward
# then returns no weight gradient, so autograd adds nothing. The sum is formed
# in the GEMM's FP32 accumulator and rounded to BF16 once, where autograd
# rounds the product and the sum separately.
_GRAD_SINK_MODE = None


def set_grad_sink_mode(mode: Optional[str]) -> None:
    """Select what backward does with grad_weight for layers that have a sink:
    None (return it to autograd), "assign" (overwrite the sink) or "add"
    (accumulate into it). Read when backward runs, so set it before each
    ``loss.backward()``: "assign" for the first micro-batch of an optimizer
    step, "add" for the rest."""
    global _GRAD_SINK_MODE
    if mode not in (None, "assign", "add"):
        raise ValueError("grad sink mode must be None, 'assign' or 'add'")
    _GRAD_SINK_MODE = mode


def grad_sink_mode() -> Optional[str]:
    return _GRAD_SINK_MODE


def _native_boundary(fn):
    """Keep the cached native operation out of Dynamo when explicitly requested.

    The surrounding model still compiles. This avoids repeatedly tracing and
    resuming inside PyBind-based operations; it is not CUDA graph capture.
    """
    return torch.compiler.disable(fn) if _COMPILE_BOUNDARY == "opaque" else fn


try:
    from torch.distributed.tensor import DTensor as _DTensor
except ImportError:                                  # a torch without DTensor
    _DTensor = None


def _refuse_dtensor(weight: torch.Tensor) -> None:
    """Refuse a weight that FSDP2 (``fully_shard``) has sharded.

    Outside a forward pass FSDP2 leaves each parameter as a DTensor: it reports
    the whole ``[out, in]`` shape, but this rank's storage holds only its own
    rows, so a shape check passes and the native quantize reads past the end of
    the storage (an illegal memory access, measured 2026-12-05).
    """
    if _DTensor is not None and isinstance(weight, _DTensor):
        raise RuntimeError(
            "sync_weights() got a sharded DTensor weight: under FSDP2 "
            "(fully_shard) a parameter outside a forward pass holds only this "
            "rank's rows of the [out, in] matrix. Unshard the FSDP module that "
            "owns the layer first, then reshard it:\n"
            "    owner.unshard()\n"
            "    layer.sync_weights()\n"
            "    owner.reshard()\n"
            "Every rank must do this for the same modules in the same order: "
            "unshard() is a collective."
        )


def _require_rht_shapes(batch_size: int, in_features: int, out_features: int) -> None:
    """RHT only works if *every* operand of a GEMM carries the same rotation.

    The rotation is applied inside quantize_dual_output, which needs both of its
    dimensions to be multiples of 32. If a tensor cannot take that path while its
    GEMM partner already has, the two disagree and the rotation stops cancelling —
    which yields silently wrong results, not an error. So this refuses up front.
    """
    B = MXFP4_BLOCK_SIZE
    bad = [n for n, v in (("batch", batch_size), ("in_features", in_features),
                          ("out_features", out_features)) if v % B != 0]
    if bad:
        raise ValueError(
            f"use_rht=True requires {', '.join(bad)} to be a multiple of {B} "
            f"(got batch={batch_size}, in={in_features}, out={out_features}). "
            f"RHT must be applied to every operand of a GEMM or it stops cancelling."
        )


def _use_fp4_gradw(use_native: bool, batch_size: int,
                   in_features: int, out_features: int) -> bool:
    """Whether the FP4 grad_weight path applies. Must give the same answer in
    forward (where the transposed input is cached) and backward (where it is used)."""
    return (
        use_native
        and batch_size % MXFP4_BLOCK_SIZE == 0
        and in_features % MXFP4_BLOCK_SIZE == 0
        and out_features * in_features >= _FP4_GRADW_MIN_PARAMS
    )


class MXFP4Linear(nn.Module):
    """
    FP4 Linear layer with dual-cached quantized weights for fast training.

    Key features:
    - Weights stored in BF16 (self.weight) for optimizer compatibility
    - weight [out, in] cached in FP4 for forward pass
    - weight.T [in, out] cached in FP4 for backward grad_input
    - Quantization happens once per sync_weights() call
    - Forward and grad_input use cached FP4 weights (no per-step quantization!)

    Args:
        in_features: Input dimension
        out_features: Output dimension
        bias: Whether to include bias term
        round_mode: Quantization mode ("nearest" or "stochastic")
        auto_sync: Automatically sync weights after optimizer.step()
        reuse_weight_cache: Reuse native weight buffers on sync (default False).
            Finish every backward using the current cache before syncing. A
            later backward through an overwritten cache raises a version error.
        use_rht: Apply a fused Random Hadamard Transform along each GEMM's
            contraction dimension. Decorrelates within each 32-element scale
            block, lowering the block absmax so outliers cost the rest of the
            block less precision. Requires all dimensions to be multiples of 32.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        round_mode: str = "stochastic",
        auto_sync: bool = False,
        use_native: bool = True,
        use_rht: bool = False,
        gelu_input: bool = False,
        gelu_input_chain: bool = True,
        grad_through_gelu: bool = False,
        device=None,
        dtype=None,
        reuse_weight_cache: bool = False,
    ):
        super().__init__()

        factory_kwargs = {'device': device, 'dtype': dtype or torch.bfloat16}

        self.in_features = in_features
        self.out_features = out_features
        self.round_mode = round_mode
        self.auto_sync = auto_sync
        # Opt-in: sync must follow ALL backwards consuming the current cache.
        self.reuse_weight_cache = reuse_weight_cache
        self.use_native = use_native
        # Random Hadamard Transform, fused into the quantize kernel. Off by
        # default: it changes numerics, and it is only correct when every operand
        # of every GEMM in this layer carries it — see _require_rht_shapes.
        self.use_rht = use_rht
        # Fold GELU into this layer's input quantize. The layer then expects the
        # PRE-activation as input and returns grad w.r.t. that, so `fc2(gelu(h))`
        # becomes `fc2(h)` with gelu_input=True -- one fewer full pass over h.
        self.gelu_input = gelu_input
        # gelu_input_chain=False hands the chain rule to the producing layer,
        # which owns the pre-activation and can fuse it into a quantize it is
        # already doing. The two flags are halves of one decision: exactly one
        # layer in the pair must chain, or the gradient is wrong in one
        # direction or counted twice. mxfp4_gelu_mlp() wires them together.
        self.gelu_input_chain = gelu_input_chain
        self.grad_through_gelu = grad_through_gelu
        if use_rht:
            # Fail at construction rather than at the first forward.
            _require_rht_shapes(MXFP4_BLOCK_SIZE, in_features, out_features)

        # Master weights in BF16 (trainable parameter)
        self.weight = nn.Parameter(
            torch.empty((out_features, in_features), **factory_kwargs)
        )

        if bias:
            self.bias = nn.Parameter(torch.empty(out_features, **factory_kwargs))
        else:
            self.register_parameter('bias', None)

        # Forward cache: weight [out, in] with scales [out, in//32]
        # B_stored layout for fp4_gemm: [N=out, K=in], blocks span K (in_features)
        self.register_buffer('_weight_fp4_packed', None)
        self.register_buffer('_weight_fp4_scales', None)

        # Backward cache: weight.T [in, out] with scales [in, out//32]
        # B_stored layout for fp4_gemm: [N=in, K=out], blocks span K (out_features)
        # Used for grad_input = grad_output @ weight: [batch,out] @ [out,in] → [batch,in]
        self.register_buffer('_weight_fp4_packed_bwd', None)
        self.register_buffer('_weight_fp4_scales_bwd', None)

        self._weight_quantized = False
        # The tensor grad_weight is written into under set_grad_sink_mode();
        # the same object as self.weight.grad. See attach_grad_sinks().
        self._grad_sink = None

        # Load CUDA kernels
        self._kernels = _load_cuda_kernels()

        # Initialize weights
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Initialize weights using Kaiming uniform initialization."""
        nn.init.kaiming_uniform_(self.weight, a=5**0.5)
        if self.bias is not None:
            fan_in = self.in_features
            bound = 1 / (fan_in ** 0.5) if fan_in > 0 else 0
            nn.init.uniform_(self.bias, -bound, bound)

    def sync_weights(self) -> None:
        """
        Quantize master weights to FP4 in both orientations and cache.

        Forward cache  — weight [out, in]:  blocks span in  (K for forward GEMM)
        Backward cache — weight.T [in, out]: blocks span out (K for grad_input GEMM)

        Call after optimizer.step(), or rely on auto_sync=True.
        """
        group = self.__dict__.get("_parallel_group")
        if group is not None:
            # A fused group owns this weight's FP4 cache; refresh it once, from
            # its first member, so the per-layer sync count is unchanged.
            if group.leader is self:
                group.sync_weights()
            return

        # FSDP2 first: its sharded weight passes the shape check below.
        _refuse_dtensor(self.weight)
        if not self.weight.is_cuda:
            return

        # The weight must be the whole [out, in] matrix. Under FSDP FULL_SHARD it
        # is not: outside a forward pass the parameter is a 1-D slice of the local
        # shard (use_orig_params=True) or a size-0 tensor (use_orig_params=False),
        # and sync_weights() is specified to run after optimizer.step(), which is
        # exactly outside a forward pass.
        #
        # Both quantize paths already reject that -- the native one with
        # "input must be 2D [M, N]" and the software one with a reshape error on
        # the scale matrix -- so this is not a correctness hole. It is a message
        # that says nothing about FSDP for a failure whose only cause is FSDP.
        expected = (self.out_features, self.in_features)
        if tuple(self.weight.shape) != expected:
            raise RuntimeError(
                f"sync_weights() needs the full weight {expected}, got "
                f"{tuple(self.weight.shape)}.\n"
                "Under FSDP FULL_SHARD the parameter is only whole inside a "
                "forward pass. Refresh the caches inside a summon context:\n"
                "    with FSDP.summon_full_params(model, writeback=False):\n"
                "        for m in model.modules():\n"
                "            if isinstance(m, MXFP4Linear):\n"
                "                m.sync_weights()\n"
                "NO_SHARD and SHARD_GRAD_OP keep parameters whole and need no "
                "special handling."
            )

        if self.out_features % MXFP4_BLOCK_SIZE != 0:
            raise ValueError(
                f"out_features={self.out_features} must be divisible by {MXFP4_BLOCK_SIZE} "
                f"for FP4 grad_input computation."
            )

        # Fast path: one read of the weight produces both orientations with
        # TMEM-swizzled scales already in place.
        #   A = weight   [out, in], blocks span in  -> forward GEMM
        #   B = weight.T [in, out], blocks span out -> grad_input GEMM
        # The slow path below reads the weight twice, materializes a full BF16
        # transpose, and launches to_blocked() twice. This runs after every
        # optimizer.step(), so that cost lands in the optimizer component.
        # Verified bit-identical to the slow path on real 7B/70B weight shapes.
        #
        # Always nearest: cached weights are deterministic (stochastic adds noise
        # without benefit for pre-quantized weights that the optimizer will update).
        if self.use_rht:
            # The slow path below cannot rotate, so a fallback here would leave the
            # weight caches unrotated while the activations are rotated.
            if not (self.use_native and _HAS_NATIVE
                    and self.weight.dtype == torch.bfloat16):
                raise RuntimeError(
                    "use_rht=True requires the native dual-output path "
                    "(use_native=True, built extension, BF16 weights)."
                )
            _require_rht_shapes(MXFP4_BLOCK_SIZE, self.in_features, self.out_features)

        if (self.use_native and _HAS_NATIVE
                and self.weight.dtype == torch.bfloat16
                and self.in_features % MXFP4_BLOCK_SIZE == 0):
            out = None
            if self.reuse_weight_cache and self._weight_quantized:
                out = (self._weight_fp4_packed, self._weight_fp4_scales,
                       self._weight_fp4_packed_bwd, self._weight_fp4_scales_bwd)
            (self._weight_fp4_packed, self._weight_fp4_scales,
             self._weight_fp4_packed_bwd, self._weight_fp4_scales_bwd) = \
                quantize_dual_output(self.weight.detach().contiguous(),
                                     stoch_A=False, stoch_B=False, rht=self.use_rht,
                                     out=out)
            self._weight_quantized = True
            return

        # --- Forward cache: weight [out, in] ---
        # CUTLASS fp4_gemm B_stored [N=out, K=in]: blocks of 32 along in.
        packed_fwd, scales_fwd = quantize(
            self.weight.reshape(-1),
            block_size=MXFP4_BLOCK_SIZE,
            round_mode="nearest",
            use_native=self.use_native,
        )
        scales_fwd_2d = scales_fwd.reshape(self.out_features, self.in_features // MXFP4_BLOCK_SIZE)
        self._weight_fp4_packed = packed_fwd
        self._weight_fp4_scales = to_blocked(scales_fwd_2d)

        # --- Backward cache: weight.T [in, out] ---
        # CUTLASS fp4_gemm B_stored [N=in, K=out]: blocks of 32 along out.
        # Required for grad_input = grad_output @ weight where K = out_features.
        weight_t = self.weight.t().contiguous()
        packed_bwd, scales_bwd = quantize(
            weight_t.reshape(-1),
            block_size=MXFP4_BLOCK_SIZE,
            round_mode="nearest",
            use_native=self.use_native,
        )
        scales_bwd_2d = scales_bwd.reshape(self.in_features, self.out_features // MXFP4_BLOCK_SIZE)
        self._weight_fp4_packed_bwd = packed_bwd
        self._weight_fp4_scales_bwd = to_blocked(scales_bwd_2d)

        self._weight_quantized = True

    @_native_boundary
    def forward(self, input: torch.Tensor, *, _quantized_input=None) -> torch.Tensor:
        if self.__dict__.get("_parallel_group") is not None:
            raise RuntimeError(
                "this MXFP4Linear belongs to an MXFP4ParallelLinears group, whose "
                "fused cache replaces its own; call the group instead")
        if not self._weight_quantized:
            self.sync_weights()

        return MXFP4LinearCachedFunction.apply(
            input,
            self.weight,                   # BF16 master weight (receives grad_weight)
            self._weight_fp4_packed,       # [out, in] for forward GEMM
            self._weight_fp4_scales,
            self._weight_fp4_packed_bwd,   # [in, out] for grad_input GEMM
            self._weight_fp4_scales_bwd,
            self.bias,
            self.in_features,
            self.out_features,
            self.round_mode,
            self.use_native,
            self.use_rht,
            self.gelu_input,
            self.gelu_input_chain,
            self.grad_through_gelu,
            _quantized_input,
            self._grad_sink,
        )

    def extra_repr(self) -> str:
        return (
            f'in_features={self.in_features}, '
            f'out_features={self.out_features}, '
            f'bias={self.bias is not None}, '
            f'round_mode={self.round_mode}, '
            f'cached={self._weight_quantized}'
        )


@_native_boundary
def mxfp4_parallel_linears(input: torch.Tensor, layers):
    """Project one input through independent linears with one shared quantization.

    Both input orientations are quantized along their original reduction axes.
    Sharing is local to this invocation, never cached across inputs or steps.
    Unsupported shapes/transforms retain the individual layer paths.
    """
    layers = tuple(layers)
    if not layers:
        return ()
    width = input.shape[-1]
    rows = input.numel() // width
    eligible = (input.is_cuda and input.dtype == torch.bfloat16 and _HAS_NATIVE
                and not nn.modules.module._global_forward_pre_hooks
                and not nn.modules.module._global_forward_hooks
                and all(isinstance(layer, MXFP4Linear)
                        and layer.in_features == width and layer.use_native
                        and not layer._forward_pre_hooks and not layer._forward_hooks
                        and not layer.use_rht and not layer.gelu_input
                        and not layer.grad_through_gelu
                        and _use_fp4_gradw(layer.use_native, rows, width, layer.out_features)
                        for layer in layers))
    if not eligible:
        return tuple(layer(input) for layer in layers)
    quantized = quantize_dual_output(input.reshape(rows, width).contiguous(),
                                    stoch_A=False, stoch_B=False)
    return tuple(layer(input, _quantized_input=quantized) for layer in layers)


class _GradSink(torch.autograd.Function):
    """A [sum(out), in] stand-in for the concatenated member weights.

    MXFP4LinearCachedFunction takes the BF16 weight only as the tensor that
    receives grad_weight. It never reads the values; the GEMMs use the FP4
    caches. So the stand-in is a one-element broadcast rather than a
    concatenation, and its gradient is split back into the member weights.
    """

    @staticmethod
    def forward(ctx, *weights):
        ctx.splits = [w.shape[0] for w in weights]
        return weights[0].new_empty(1).expand(sum(ctx.splits), weights[0].shape[1])

    @staticmethod
    def backward(ctx, grad):
        return tuple(torch.split(grad, ctx.splits, dim=0))


class MXFP4ParallelLinears(nn.Module):
    """Several bias-free MXFP4Linears on one input, run as ONE linear.

    Q/K/V projections are the case this exists for. As separate layers they
    cost:
    - three forward GEMMs and three grad_output quantizes, K/V at 512 columns,
      small enough to leave most SMs idle;
    - three grad_input GEMMs whose results are summed by two BF16 adds.

    Concatenated along out_features, the forward is one GEMM and the backward
    is one dual quantize, one grad_input GEMM with K = sum(out) (the sum happens
    in the FP32 accumulator) and one grad_weight GEMM whose rows split into the
    members' gradients.

    The math is the member layers' math. MXFP4 blocks never straddle a member
    boundary (every out_features is a multiple of 32), so the forward output
    and the forward and backward weight caches equal the separate layers'. Only
    grad_input changes, and it gets more exact: one FP32 accumulation instead of
    three BF16 results added in BF16.

    Parameters stay in the member layers, so checkpoints and optimizers are
    unchanged. The group is deliberately not a registered submodule. It owns a
    fused cache of the concatenated weight; the members' own caches are not
    maintained while they belong to it, and calling a member directly raises.
    The first member's sync_weights() refreshes the group.
    """

    def __init__(self, layers):
        super().__init__()
        layers = tuple(layers)
        if len(layers) < 2:
            raise ValueError("MXFP4ParallelLinears needs at least two layers")
        first = layers[0]
        for layer in layers:
            if not isinstance(layer, MXFP4Linear):
                raise TypeError("members must be MXFP4Linear")
            if (layer.in_features != first.in_features or layer.bias is not None
                    or not layer.use_native or layer.use_rht or layer.gelu_input
                    or layer.grad_through_gelu or layer.round_mode != first.round_mode
                    or layer.out_features % MXFP4_BLOCK_SIZE):
                raise ValueError(
                    "members must share in_features and round_mode, be native, and "
                    "have no bias, RHT or GELU fusion; out_features % 32 == 0")
            if layer.__dict__.get("_parallel_group") is not None:
                raise ValueError("layer already belongs to a parallel group")
        # Plain attributes, not submodules: the parameters' state_dict paths and
        # the model's module traversal (and its sync count) stay as they were.
        object.__setattr__(self, "_members", layers)
        object.__setattr__(self, "leader", first)
        self.in_features = first.in_features
        self.splits = [layer.out_features for layer in layers]
        self.out_features = sum(self.splits)
        self.reuse_weight_cache = all(layer.reuse_weight_cache for layer in layers)
        for name in ("_weight_fp4_packed", "_weight_fp4_scales",
                     "_weight_fp4_packed_bwd", "_weight_fp4_scales_bwd"):
            self.register_buffer(name, None, persistent=False)
        self._weight_quantized = False
        # [sum(out), in] gradient of the concatenated weight; the members'
        # weight.grad are its row slices. See attach_grad_sinks().
        self._grad_sink = None
        for layer in layers:
            object.__setattr__(layer, "_parallel_group", self)
            layer._weight_quantized = False
            for name in ("_weight_fp4_packed", "_weight_fp4_scales",
                         "_weight_fp4_packed_bwd", "_weight_fp4_scales_bwd"):
                setattr(layer, name, None)      # release the members' caches

    @property
    def members(self):
        return self._members

    @property
    def round_mode(self) -> str:
        # Read from the members at call time, so changing a layer's
        # round_mode after grouping still applies. They must agree.
        modes = {layer.round_mode for layer in self._members}
        if len(modes) != 1:
            raise ValueError(f"parallel group members disagree on round_mode: {modes}")
        return modes.pop()

    def sync_weights(self) -> None:
        """Quantize the concatenated weight in both orientations."""
        for layer in self._members:
            _refuse_dtensor(layer.weight)
        weight = torch.cat([layer.weight.detach() for layer in self._members], dim=0)
        out = None
        if self.reuse_weight_cache and self._weight_quantized:
            out = (self._weight_fp4_packed, self._weight_fp4_scales,
                   self._weight_fp4_packed_bwd, self._weight_fp4_scales_bwd)
        (self._weight_fp4_packed, self._weight_fp4_scales,
         self._weight_fp4_packed_bwd, self._weight_fp4_scales_bwd) = \
            quantize_dual_output(weight, stoch_A=False, stoch_B=False, out=out)
        self._weight_quantized = True

    @_native_boundary
    def forward(self, input: torch.Tensor, split: bool = True):
        """Member outputs as a tuple, or with ``split=False`` the concatenated
        ``[..., sum(out)]`` tensor. Splitting in the caller's compiled code
        lets Inductor fuse the backward concatenation into its producers,
        instead of an eager SplitBackward copy (0.21 ms per 808M step on B200)."""
        if not self._weight_quantized:
            self.sync_weights()
        width = input.shape[-1]
        rows = input.numel() // width
        if width != self.in_features or not _use_fp4_gradw(True, rows, width, self.out_features):
            raise ValueError(f"MXFP4ParallelLinears needs rows % 32 == 0 (got {rows}) "
                             f"and in_features {self.in_features}")
        quantized = quantize_dual_output(input.reshape(rows, width).contiguous(),
                                         stoch_A=False, stoch_B=False)
        weight = _GradSink.apply(*[layer.weight for layer in self._members])
        out = MXFP4LinearCachedFunction.apply(
            input, weight,
            self._weight_fp4_packed, self._weight_fp4_scales,
            self._weight_fp4_packed_bwd, self._weight_fp4_scales_bwd,
            None, self.in_features, self.out_features, self.round_mode,
            True, False, False, True, False, quantized, self._grad_sink,
        )
        return torch.split(out, self.splits, dim=-1) if split else out

    def extra_repr(self) -> str:
        return f"in_features={self.in_features}, splits={self.splits}"


def _adjacent_rows(grads):
    """The [sum(rows), in] tensor that `grads` are consecutive row slices of,
    or None if they are not laid out that way in one storage."""
    first = grads[0]
    if any(g is None or g.dtype != first.dtype or g.dim() != 2 or not g.is_contiguous()
           or g.shape[1] != first.shape[1] for g in grads):
        return None
    storage, offset = first.untyped_storage().data_ptr(), first.storage_offset()
    for g in grads:
        if g.untyped_storage().data_ptr() != storage or g.storage_offset() != offset:
            return None
        offset += g.numel()
    rows = sum(g.shape[0] for g in grads)
    flat = first.as_strided((rows * first.shape[1],), (1,))
    return flat.view(rows, first.shape[1])


def attach_grad_sinks(module: nn.Module) -> int:
    """Give every MXFP4Linear weight under ``module`` a gradient sink, so that
    under ``set_grad_sink_mode("assign" | "add")`` its grad_weight GEMM writes
    into ``weight.grad`` directly. Returns the number of sinks.

    ``weight.grad`` is kept if it already exists (a view into a caller's flat
    gradient buffer stays one) and allocated as zeros otherwise. A fused
    MXFP4ParallelLinears group gets ONE sink for its concatenated weight; the
    members' ``.grad`` become its row slices (or are used as they are when they
    already sit next to each other in one buffer).

    Rules the caller keeps:

    - never replace or clear these ``.grad`` tensors (``zero_grad(set_to_none=
      True)`` does); the first micro-batch's "assign" makes zeroing unnecessary;
    - one MXFP4Linear per weight. A weight that ALSO receives gradient through
      plain autograd -- an embedding tied to an LM head -- is fine as long as
      the layer's backward runs before that other contribution reaches
      ``.grad`` in every backward pass, which holds when the other use is
      upstream of the layer (autograd then adds to the sink in place);
    - ``torch.autograd.grad`` and hooks do not see a sunk gradient: use
      ``set_grad_sink_mode(None)`` for anything but ``loss.backward()``.
    """
    seen, groups, count = set(), [], 0
    for layer in module.modules():
        if not isinstance(layer, MXFP4Linear):
            continue
        if id(layer.weight) in seen:
            raise ValueError("a weight shared by two MXFP4Linear layers cannot have a gradient sink")
        seen.add(id(layer.weight))
        group = layer.__dict__.get("_parallel_group")
        if group is not None:
            if not any(group is g for g in groups):
                groups.append(group)
            continue
        w = layer.weight
        if not w.is_cuda or w.dtype != torch.bfloat16:
            continue
        if w.grad is None:
            w.grad = torch.zeros_like(w)
        if tuple(w.grad.shape) != (layer.out_features, layer.in_features) or not w.grad.is_contiguous():
            raise ValueError("weight.grad must be a contiguous [out, in] tensor to serve as a sink")
        layer._grad_sink = w.grad
        count += 1
    for group in groups:
        weights = [m.weight for m in group.members]
        if not all(w.is_cuda and w.dtype == torch.bfloat16 for w in weights):
            continue
        sink = _adjacent_rows([w.grad for w in weights]) if all(
            w.grad is not None for w in weights) else None
        if sink is None:
            sink = torch.zeros(group.out_features, group.in_features,
                               dtype=torch.bfloat16, device=weights[0].device)
            row = 0
            for w in weights:
                w.grad = sink[row:row + w.shape[0]]
                row += w.shape[0]
        group._grad_sink = sink
        count += 1
    return count


def detach_grad_sinks(module: nn.Module) -> None:
    """Undo attach_grad_sinks: gradients go back through autograd."""
    for layer in module.modules():
        if isinstance(layer, MXFP4Linear):
            layer._grad_sink = None
            group = layer.__dict__.get("_parallel_group")
            if group is not None:
                group._grad_sink = None


def check_grad_sinks(module: nn.Module) -> None:
    """Raise if a weight's ``.grad`` is no longer the tensor its layer writes
    into (it was cleared or replaced after attach_grad_sinks)."""
    for layer in module.modules():
        if not isinstance(layer, MXFP4Linear):
            continue
        group = layer.__dict__.get("_parallel_group")
        if group is not None:
            sink = group._grad_sink
            if sink is None:
                continue
            row = sum(m.weight.shape[0] for m in group.members[:group.members.index(layer)])
            want = sink[row:row + layer.weight.shape[0]]
        else:
            want = layer._grad_sink
            if want is None:
                continue
        g = layer.weight.grad
        if (g is None or g.shape != want.shape or g.data_ptr() != want.data_ptr()):
            raise RuntimeError(
                "a gradient sink no longer backs weight.grad (was it cleared with "
                "zero_grad(set_to_none=True)?); call attach_grad_sinks() again")


def _gelu_input_grad(grad_out: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Chain grad through the tanh-form GELU, via ATen's fused kernel.

    When MXFP4Linear fuses GELU into its input quantize, the layer's input is the
    pre-activation, so backward has to carry grad through the activation. It must
    be the derivative of the *same* GELU the kernel applies -- torch's
    approximate="tanh" -- or forward and backward describe different functions
    and the gradient is quietly wrong.

    This has to be the fused primitive, not the formula spelled out in torch ops.
    Written as ~10 separate elementwise ops it materialises that many temporaries;
    at 70B each is a 7.5 GB fp32 tensor, roughly 75 GB of traffic per layer, and
    it took backward from 36.8 ms to 88.4. aten::gelu_backward is one pass and is
    what F.gelu's own backward calls.
    """
    return torch.ops.aten.gelu_backward(grad_out, x, approximate="tanh")


def mxfp4_gelu_mlp(hidden_size: int, ffn_size: int, **kwargs):
    """Build the `fc2(gelu(fc1(x)))` pair with GELU fused into both directions.

    Returns (fc1, fc2) to be used as `fc2(fc1(x))` -- no explicit GELU. The
    activation is applied inside fc2's forward quantize and its derivative inside
    fc1's backward quantize, so neither direction launches a kernel that reads
    and writes the whole hidden tensor to apply one pointwise function. At 70B
    that tensor is 3.76 GB and the two launches cost ~2.1 and ~3.5 ms.

    **Only worth it when the input carries a gradient.** The backward half fuses
    into the dual-output quantize, which the layer only takes when grad w.r.t.
    its input is required. In a real transformer that always holds -- the MLP has
    attention upstream. For a standalone block fed by data it does not, the
    backward half cannot fire, and its fallback costs about 18%. Measured on an
    RTX 5090, [16384, 2048] x 5504:

        input requires_grad=False:  unfused 4.525 ms   fused 5.347 ms   -18%
        input requires_grad=True:   unfused 4.485 ms   fused 3.972 ms   +11%

    scripts/profile_full_training_step.py therefore uses the forward fusion alone:
    it profiles one FFN block in isolation with a plain data input.

    This exists because the flags are coupled and getting them wrong is silent.
    `gelu_input_chain=False` on fc2 hands the chain rule to fc1, and
    `grad_through_gelu=True` on fc1 accepts it; set one without the other and the
    gradient is either missing the activation derivative or applying it twice.
    Neither raises, and both merely train to a worse model.
    """
    fc1 = MXFP4Linear(hidden_size, ffn_size, grad_through_gelu=True, **kwargs)
    fc2 = MXFP4Linear(ffn_size, hidden_size, gelu_input=True,
                      gelu_input_chain=False, **kwargs)
    return fc1, fc2


class MXFP4LinearCachedFunction(torch.autograd.Function):
    """
    Autograd function for MXFP4 linear with dual-cached weights.

    Forward arg positions (after ctx):
      [0] input              [1] weight_bf16
      [2] weight_fp4_packed  [3] weight_fp4_scales
      [4] weight_fp4_packed_bwd  [5] weight_fp4_scales_bwd
      [6] bias  [7] in_features  [8] out_features
      [9] round_mode  [10] use_native
    """

    @staticmethod
    def forward(
        ctx,
        input: torch.Tensor,
        weight_bf16: torch.Tensor,
        weight_fp4_packed: torch.Tensor,
        weight_fp4_scales: torch.Tensor,
        weight_fp4_packed_bwd: torch.Tensor,
        weight_fp4_scales_bwd: torch.Tensor,
        bias: Optional[torch.Tensor],
        in_features: int,
        out_features: int,
        round_mode: str,
        use_native: bool,
        use_rht: bool,
        gelu_input: bool,
        gelu_input_chain: bool,
        grad_through_gelu: bool,
        quantized_input,
        grad_sink=None,
    ) -> torch.Tensor:
        kernels = _load_cuda_kernels()
        ctx.grad_sink = grad_sink

        original_shape = input.shape
        input_2d = input.reshape(-1, in_features)
        batch_size = input_2d.shape[0]

        # P0c: For large layers, pre-quantize input in transposed col-major FP4
        # layout so backward can skip the .t().contiguous() copy + quantize.
        use_fp4_gradw = _use_fp4_gradw(use_native, batch_size, in_features, out_features)

        # Always nearest in the forward pass: stochastic rounding adds noise to
        # activations without the unbiasedness benefit (that only applies to gradients).
        if use_rht:
            _require_rht_shapes(batch_size, in_features, out_features)

        # RHT forces the dual-output path even when the grad_weight gate is off:
        # the single-output quantize() has no rotation, so taking it would pair an
        # unrotated activation against a rotated weight cache.
        if quantized_input is not None:
            if not use_fp4_gradw or use_rht or gelu_input or grad_through_gelu:
                raise ValueError("shared input quantization requires plain native linears with FP4 grad_weight")
            packed_input, scales_input_sw, packed_input_T, scales_input_T = quantized_input
        elif use_fp4_gradw or use_rht or gelu_input:
            # One read of input emits both orientations:
            #   A = row-major [batch, in]  (forward GEMM,  scale_cols = in/32)
            #   B = col-major [in, batch]  (grad_weight,   scale_cols = batch/32)
            # Previously this was a row-major quantize plus a full BF16
            # .t().contiguous() materialization feeding a second quantize pass —
            # ~3.5 GB of extra HBM traffic per layer at 70B. Verified bit-identical
            # to the two separate quantize() calls it replaces.
            input_2d = input_2d.contiguous()
            # gelu_input folds the activation into this read. The layer then takes
            # the *pre*-activation as its input, so backward carries grad through
            # GELU as well -- see _gelu_tanh_grad. Saves a full read+write of the
            # activation tensor: 1.722 ms on B200 at 70B, 30% of the pair.
            packed_input, scales_input_sw, packed_input_T, scales_input_T = \
                quantize_dual_output(input_2d, stoch_A=False, stoch_B=False,
                                     rht=use_rht, gelu=gelu_input)
            # Output B only feeds grad_weight; discard it when that path is off.
            if not use_fp4_gradw:
                packed_input_T = scales_input_T = None
        else:
            # scale_cols fuses the to_blocked() swizzle into the quantize kernel.
            packed_input, scales_input_sw = quantize(
                input_2d.reshape(-1),
                block_size=MXFP4_BLOCK_SIZE,
                round_mode="nearest",
                use_native=use_native,
                scale_cols=in_features // MXFP4_BLOCK_SIZE,
            )
            packed_input_T = scales_input_T = None

        # Forward GEMM: input [M=batch, K=in] @ weight [N=out, K=in]^T → [batch, out]
        output = kernels.fp4_gemm(
            packed_input, weight_fp4_packed,
            scales_input_sw, weight_fp4_scales,
            batch_size, in_features, out_features,
        )

        if bias is not None:
            output = output + bias

        output = output.reshape(original_shape[:-1] + (out_features,))

        # grad_through_gelu means this layer's output feeds a GELU that the next
        # layer fused into its forward quantize. The pre-activation the chain
        # rule needs is therefore this layer's own output, so it is kept here
        # rather than passed across the layer boundary. No extra memory: the
        # consumer holds the same tensor alive anyway.
        pre_act = None
        if grad_through_gelu:
            pre_act = output.reshape(-1, out_features)

        # What backward reads, all of it through save_for_backward: autograd
        # then releases each tensor as soon as this node has run, the way it
        # releases a BF16 layer's activations. As plain ctx attributes the FP4
        # copy of the input and the pre-activation stayed alive until the whole
        # graph was freed, so memory did not fall as the backward pass went on
        # and a layer's backward peaked 17-19% above its BF16 counterpart's.
        #
        # The BF16 input itself is only read by the BF16 grad_weight fallback
        # and by the GELU chain rule; where the FP4 copy serves grad_weight it
        # is not kept at all.
        keep_input = not use_fp4_gradw or packed_input_T is None or (gelu_input and gelu_input_chain)
        ctx.save_for_backward(input_2d if keep_input else None,
                              weight_fp4_packed_bwd, weight_fp4_scales_bwd, bias,
                              packed_input_T, scales_input_T, pre_act)
        ctx.in_features = in_features
        ctx.out_features = out_features
        ctx.round_mode = round_mode
        ctx.use_native = use_native
        ctx.use_rht = use_rht
        ctx.gelu_input = gelu_input
        ctx.gelu_input_chain = gelu_input_chain
        ctx.grad_through_gelu = grad_through_gelu

        return output

    @staticmethod
    @_native_boundary
    def backward(ctx, grad_output: torch.Tensor):
        """
        Backward pass using cached FP4 weights for grad_input.

        grad_input  = grad_output @ weight   — uses cached weight.T [in, out]
        grad_weight = grad_output.T @ input  — quantized on-the-fly (both change each step)

        Stochastic rounding throughout for unbiased gradient estimates.
        """
        (input_2d, weight_fp4_packed_bwd, weight_fp4_scales_bwd, bias,
         packed_input_T, scales_input_T, pre_act) = ctx.saved_tensors
        in_features = ctx.in_features
        out_features = ctx.out_features
        use_native = ctx.use_native
        kernels = _load_cuda_kernels()

        original_grad_shape = grad_output.shape
        grad_output_2d = grad_output.reshape(-1, out_features).contiguous()
        batch_size = grad_output_2d.shape[0]

        grad_input = grad_weight = grad_bias = None
        # Use the layer's round_mode for backward gradient quantization.
        # "stochastic" gives unbiased gradient estimates (recommended for training).
        # "nearest" gives biased but lower-variance gradients.
        bwd_mode = ctx.round_mode

        # --- grad_input + grad_weight (grad_output quantization) ---
        #
        # grad_input  = grad_output @ weight.T:  needs grad_output row-major FP4
        # grad_weight = grad_output.T @ input:   needs grad_output col-major FP4
        #
        # FP4 grad_weight only for 30B+ (≥100M weight params); below that the
        # quantize overhead exceeds the GEMM savings. Shared with forward so the
        # cached transposed input is present exactly when this path consumes it.
        use_fp4_gradw = _use_fp4_gradw(use_native, batch_size, in_features, out_features)

        # This layer's output fed a GELU, so the gradient arriving here is w.r.t.
        # gelu(output) and everything below needs it w.r.t. output. Fusing that
        # into the quantize saves a full read and write of the gradient tensor --
        # 2.28 ms on [32768, 13824], 42% of the pair. It only fuses when the dual
        # path is taken and there is no bias, because grad_bias and the BF16
        # fallback read grad_output_2d directly and would see the unchained
        # value; those cases chain up front instead.
        fuse_gelu_bwd = False
        if ctx.grad_through_gelu:
            can_fuse = (ctx.needs_input_grad[0] and use_fp4_gradw
                        and ctx.needs_input_grad[1]
                        and bias is None and not ctx.use_rht
                        and pre_act is not None)
            if can_fuse:
                fuse_gelu_bwd = True
            else:
                grad_output_2d = torch.ops.aten.gelu_backward(
                    grad_output_2d, pre_act.reshape(grad_output_2d.shape),
                    approximate="tanh")

        if ctx.needs_input_grad[0] and use_fp4_gradw and ctx.needs_input_grad[1]:
            # Dual-output: quantize grad_output once → row-major (grad_input) +
            # col-major (grad_weight), eliminating a full stochastic pass + copy.
            stoch = (bwd_mode == "stochastic")
            packed_grad, scales_grad_sw, packed_grad_T, scales_grad_T = \
                quantize_dual_output(
                    grad_output_2d,
                    stoch_A=stoch,
                    stoch_B=stoch,
                    rht=ctx.use_rht,
                    gelu_bwd_pre=(pre_act.reshape(grad_output_2d.shape).contiguous()
                                  if fuse_gelu_bwd else None),
                )
        else:
            # Single-output: only grad_input, or small layer (no FP4 grad_weight).
            if ctx.needs_input_grad[0]:
                packed_grad, scales_grad_sw = quantize(
                    grad_output_2d.reshape(-1),
                    block_size=MXFP4_BLOCK_SIZE,
                    round_mode=bwd_mode,
                    use_native=use_native,
                    scale_cols=out_features // MXFP4_BLOCK_SIZE,
                )
            packed_grad_T = scales_grad_T = None

        if ctx.needs_input_grad[0]:
            # fp4_gemm: A [M=batch, K=out] @ B_stored [N=in, K=out]^T → [batch, in]
            grad_input = kernels.fp4_gemm(
                packed_grad, weight_fp4_packed_bwd,
                scales_grad_sw, weight_fp4_scales_bwd,
                batch_size, out_features, in_features,
            )
            grad_input = grad_input.reshape(original_grad_shape[:-1] + (in_features,))

        if ctx.needs_input_grad[1]:
            if use_fp4_gradw:
                if packed_grad_T is None:
                    # grad_weight needed but we skipped dual-output (needs_input_grad[0] False).
                    # Quantize grad_output col-major separately.
                    packed_grad_T, scales_grad_T = quantize(
                        grad_output_2d.t().contiguous().reshape(-1),
                        block_size=MXFP4_BLOCK_SIZE,
                        round_mode=bwd_mode,
                        use_native=use_native,
                        scale_cols=batch_size // MXFP4_BLOCK_SIZE,
                    )
                # Use P0c cached transposed input if available, else quantize on-the-fly.
                if packed_input_T is None:
                    packed_input_T, scales_input_T = quantize(
                        input_2d.t().contiguous().reshape(-1),
                        block_size=MXFP4_BLOCK_SIZE,
                        round_mode="nearest",
                        use_native=use_native,
                        scale_cols=batch_size // MXFP4_BLOCK_SIZE,
                    )
                sink = ctx.grad_sink if _GRAD_SINK_MODE is not None else None
                if sink is not None:
                    # Straight into weight.grad from the GEMM epilogue; nothing
                    # is returned for autograd to accumulate.
                    kernels.fp4_gemm(
                        packed_grad_T, packed_input_T,
                        scales_grad_T, scales_input_T,
                        out_features, batch_size, in_features,
                        out=sink, beta=1.0 if _GRAD_SINK_MODE == "add" else 0.0,
                    )
                else:
                    grad_weight = kernels.fp4_gemm(
                        packed_grad_T, packed_input_T,
                        scales_grad_T, scales_input_T,
                        out_features, batch_size, in_features,
                    )
            else:
                sink = ctx.grad_sink if _GRAD_SINK_MODE is not None else None
                if sink is None:
                    grad_weight = torch.mm(grad_output_2d.t(), input_2d)
                elif _GRAD_SINK_MODE == "add":
                    sink.addmm_(grad_output_2d.t(), input_2d)
                else:
                    torch.mm(grad_output_2d.t(), input_2d, out=sink)

        # --- grad_bias ---
        if bias is not None and ctx.needs_input_grad[6]:
            grad_bias = grad_output_2d.sum(0)

        # The layer's input is the pre-activation when gelu_input is set, so the
        # gradient the caller expects is w.r.t. that, not w.r.t. gelu(input).
        if ctx.gelu_input and ctx.gelu_input_chain and grad_input is not None:
            shape = grad_input.shape
            grad_input = _gelu_input_grad(
                grad_input.reshape(input_2d.shape), input_2d).reshape(shape)

        # The shared integer quantization and the sink carry no gradient.
        return (grad_input, grad_weight, None, None, None, None, grad_bias,
                None, None, None, None, None, None, None, None, None, None)


class MXFP4FusedLNLinear(nn.Module):
    """
    Fused LayerNorm + MXFP4 Linear layer.

    Drop-in replacement for the pattern:
        x = self.layer_norm(x)      # writes BF16 to HBM
        x = self.fp4_linear(x)      # reads BF16 from HBM, quantizes

    The fused forward pass runs both operations in a single CUDA kernel,
    eliminating the BF16 HBM round-trip. This saves ~30-40% of quantization
    time at LLM scale.

    Args:
        in_features: Input / hidden dimension
        out_features: Output dimension
        bias: Include linear bias
        ln_bias: Include LayerNorm beta (default True)
        eps: LayerNorm epsilon
        round_mode: "nearest" or "stochastic"
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        ln_bias: bool = True,
        eps: float = 1e-5,
        round_mode: str = "stochastic",
        device=None,
        dtype=None,
    ):
        super().__init__()
        factory_bf16 = {'device': device, 'dtype': dtype or torch.bfloat16}
        factory_f32  = {'device': device, 'dtype': torch.float32}

        self.in_features  = in_features
        self.out_features = out_features
        self.eps          = eps
        self.round_mode   = round_mode

        # LayerNorm parameters (float32 for numerical stability)
        self.ln_weight = nn.Parameter(torch.ones(in_features, **factory_f32))
        self.ln_bias   = nn.Parameter(torch.zeros(in_features, **factory_f32)) if ln_bias else None

        # Linear parameters
        self.weight = nn.Parameter(torch.empty((out_features, in_features), **factory_bf16))
        self.bias   = nn.Parameter(torch.empty(out_features, **factory_bf16)) if bias else None

        # Cached FP4 weights (updated via sync_weights())
        self.register_buffer('_weight_fp4_packed', None)
        self.register_buffer('_weight_fp4_scales', None)
        self._weight_quantized = False

        self._kernels = _load_cuda_kernels()
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.weight, a=5**0.5)
        nn.init.ones_(self.ln_weight)
        if self.ln_bias is not None:
            nn.init.zeros_(self.ln_bias)
        if self.bias is not None:
            fan_in = self.in_features
            bound  = 1 / (fan_in ** 0.5) if fan_in > 0 else 0
            nn.init.uniform_(self.bias, -bound, bound)

    def sync_weights(self) -> None:
        """Quantize master weights to FP4 and cache. Call after optimizer.step()."""
        if not self.weight.is_cuda:
            return
        # Quantize weight [out, in] directly so blocks align with K (in_features).
        # Always nearest, matching MXFP4Linear.sync_weights(). This used to pass
        # self.round_mode, which defaults to "stochastic" and so put rounding noise
        # on the cached forward weights — noise with no unbiasedness benefit, since
        # only gradients gain from stochastic rounding.
        packed_w, scales_flat = quantize(self.weight.reshape(-1), round_mode="nearest")
        scales_2d  = scales_flat.reshape(self.out_features, self.in_features // MXFP4_BLOCK_SIZE)
        self._weight_fp4_packed = packed_w
        self._weight_fp4_scales = to_blocked(scales_2d)
        self._weight_quantized  = True

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        if not self._weight_quantized:
            self.sync_weights()

        input_2d = input.reshape(-1, self.in_features)
        return MXFP4FusedLNLinearFunction.apply(
            input_2d,
            self.ln_weight,
            self.ln_bias,
            self.weight,
            self._weight_fp4_packed,
            self._weight_fp4_scales,
            self.bias,
            self.in_features,
            self.out_features,
            self.eps,
            self.round_mode,
        ).reshape(input.shape[:-1] + (self.out_features,))

    def extra_repr(self) -> str:
        return (
            f'in_features={self.in_features}, out_features={self.out_features}, '
            f'ln_bias={self.ln_bias is not None}, bias={self.bias is not None}, '
            f'eps={self.eps}, round_mode={self.round_mode}, cached={self._weight_quantized}'
        )


class MXFP4GeluLinear(nn.Module):
    """
    FP4 Linear + GELU activation, drop-in for the pattern ``y = GELU(linear(x))``.

    Training forward returns BF16 (autograd-compatible).
    ``forward_fp4()`` returns packed FP4 + E8M0 scales for zero-copy chaining to
    the next ``MXFP4Linear`` layer's FP4×FP4 GEMM, eliminating the BF16 HBM
    round-trip between the two linear layers.

    Backward recomputes the pre-GELU BF16 activations via a cheap BF16 GEMM
    (activation-checkpoint style) to avoid saving that large intermediate tensor.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        round_mode: str = "stochastic",
        device=None,
        dtype=None,
    ):
        super().__init__()
        factory = {'device': device, 'dtype': dtype or torch.bfloat16}
        self.in_features  = in_features
        self.out_features = out_features
        self.round_mode   = round_mode

        self.weight = nn.Parameter(torch.empty((out_features, in_features), **factory))
        self.bias   = nn.Parameter(torch.empty(out_features, dtype=torch.float32,
                                                device=device)) if bias else None
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.weight, a=5**0.5)
        if self.bias is not None:
            fan_in = self.in_features
            bound  = 1 / (fan_in ** 0.5) if fan_in > 0 else 0
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        """Training-compatible forward; returns BF16."""
        original_shape = input.shape
        x = input.reshape(-1, self.in_features)
        out = MXFP4FusedGeluLinearFunction.apply(
            x, self.weight, self.bias, self.round_mode
        )
        return out.reshape(original_shape[:-1] + (self.out_features,))

    def forward_fp4(
        self, input: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Inference / FP4-chain forward. Returns (D_fp4, scales_D).

        The returned tensors can be passed directly as A_fp4/scales_A of the
        next ``MXFP4Linear`` layer's ``fp4_gemm`` call without any BF16 HBM
        round-trip.  This is not autograd-tracked; use ``forward()`` during
        training.
        """
        assert input.dim() == 2, "forward_fp4 requires 2D input [M, K]"
        # weight is [out, in]; matmul_native_gelu_fp4_out expects b as [K, N]
        return matmul_native_gelu_fp4_out(input, self.weight.t().contiguous(),
                                          bias=self.bias)

    def extra_repr(self) -> str:
        return (
            f'in_features={self.in_features}, out_features={self.out_features}, '
            f'bias={self.bias is not None}, round_mode={self.round_mode}'
        )


__all__ = ['MXFP4Linear', 'MXFP4FusedLNLinear', 'MXFP4GeluLinear',
           'set_grad_sink_mode', 'grad_sink_mode', 'attach_grad_sinks',
           'detach_grad_sinks', 'check_grad_sinks']
