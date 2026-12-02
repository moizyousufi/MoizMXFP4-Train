#!/usr/bin/env python3
# Copyright (c) 2026 Moiz Yousufi
# SPDX-License-Identifier: Apache-2.0
"""Profile-backed 808M quantization shapes; run each env setting in a fresh process.

MXFP4_DUAL_BIT_SCALE=0/1 selects legacy/bit scale computation.
MXFP4_DUAL_TN_MULT=1/2 selects the existing tile override.
MXFP4_DUAL_WIDE_LOADS=preload/stream selects the opt-in wide-tile load staging.
MXFP4_DUAL_KERNEL=v4 (default) / v3 selects the kernel; MXFP4_SR_IMPL=auto/hw/sw
the v4 stochastic rounding (hardware cvt.rs is sm_100a-only); MXFP4_GELU=fast
(default) / exact the fused GELU evaluation.
Uses random inputs, explicit stochastic seeds, and preallocated outputs.
CUDA event timings are microbenchmarks, not whole-model throughput predictions.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics

import torch

from mxfp4_llm.backends.blackwell import quantize_dual_output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--large", action="store_true",
                        help="also time 65536x28672 (70B-shaped activation/gradient)")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.steps, args.repeats) < 1:
        parser.error("steps and repeats must be positive")
    torch.manual_seed(17)
    records = []
    shapes = [(8192, 2048, "nearest"), (8192, 2048, "stochastic"),
              (8192, 8192, "gelu"), (8192, 8192, "gelu_bwd"),
              (8192, 50304, "stochastic")]
    if args.large:
        shapes += [(65536, 28672, "nearest"), (65536, 28672, "stochastic")]
    for m, n, mode in shapes:
        x = torch.randn(m, n, device="cuda", dtype=torch.bfloat16)
        pre = torch.randn_like(x) if mode == "gelu_bwd" else None
        stoch = mode in ("stochastic", "gelu_bwd")
        kwargs = dict(stoch_A=stoch, stoch_B=stoch, seed=123,
                      gelu=mode == "gelu", gelu_bwd_pre=pre)
        out = quantize_dual_output(x, **kwargs)
        for _ in range(10):
            quantize_dual_output(x, out=out, **kwargs)
        timings = []
        for _ in range(args.repeats):
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            for _ in range(args.steps):
                quantize_dual_output(x, out=out, **kwargs)
            end.record()
            end.synchronize()
            timings.append(start.elapsed_time(end) / args.steps)
        records.append(dict(shape=[m, n], mode=mode, ms=timings,
                            median_ms=statistics.median(timings)))
        del x, pre, out, kwargs
    csrc = Path(__file__).resolve().parents[1] / "csrc/cuda/blackwell"
    source = csrc / "quantize_dual_output.cu"
    from mxfp4_llm.backends.blackwell import _load_cuda_kernels
    config = _load_cuda_kernels().dual_config()
    result = dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__,
                  dual_kernel=f"v{config // 10}",
                  gelu=os.environ.get("MXFP4_GELU", "fast"),
                  sr_impl={0: "sw", 1: "hw-msb", 2: "hw-lsb"}[config % 10],
                  v4_source_sha256=hashlib.sha256(
                      (csrc / "quantize_dual_output_v4.cu").read_bytes()).hexdigest(),
                  bit_scale=os.environ.get("MXFP4_DUAL_BIT_SCALE", "0"),
                  tile_override=os.environ.get("MXFP4_DUAL_TN_MULT"),
                  wide_loads=os.environ.get("MXFP4_DUAL_WIDE_LOADS", "preload"),
                  tile_policy=os.environ.get("MXFP4_DUAL_TILE_POLICY"),
                  source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                  steps=args.steps, repeats=args.repeats, large=args.large, results=records)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
