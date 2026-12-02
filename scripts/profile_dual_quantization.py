#!/usr/bin/env python3
# Copyright (c) 2026 Moiz Yousufi
# SPDX-License-Identifier: Apache-2.0
"""One warmed quantization launch inside a CUDA-profiler capture range."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import torch

from mxfp4_llm.backends.blackwell import _load_cuda_kernels, quantize_dual_output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=8192)
    parser.add_argument("--cols", type=int, default=8192)
    parser.add_argument("--mode", choices=("nearest", "stochastic", "gelu", "gelu_bwd"),
                        default="gelu_bwd")
    parser.add_argument("--capture", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.rows, args.cols) <= 0 or args.rows % 32 or args.cols % 32:
        parser.error("rows and cols must be positive multiples of 32")
    torch.manual_seed(17)
    x = torch.randn(args.rows, args.cols, device="cuda", dtype=torch.bfloat16)
    pre = torch.randn_like(x) if args.mode == "gelu_bwd" else None
    stochastic = args.mode in ("stochastic", "gelu_bwd")
    kwargs = dict(stoch_A=stochastic, stoch_B=stochastic, seed=123,
                  gelu=args.mode == "gelu", gelu_bwd_pre=pre)
    outputs = quantize_dual_output(x, **kwargs)
    for _ in range(10):
        quantize_dual_output(x, out=outputs, **kwargs)
    torch.cuda.synchronize()
    if args.capture:
        torch.cuda.profiler.start()
    try:
        quantize_dual_output(x, out=outputs, **kwargs)
        torch.cuda.synchronize()
    finally:
        if args.capture:
            torch.cuda.profiler.stop()
    binary = Path(_load_cuda_kernels().__file__).resolve()
    metadata = dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__,
                    shape=[args.rows, args.cols], mode=args.mode,
                    bit_scale=os.environ.get("MXFP4_DUAL_BIT_SCALE", "0"),
                    tile_override=os.environ.get("MXFP4_DUAL_TN_MULT"),
                    wide_loads=os.environ.get("MXFP4_DUAL_WIDE_LOADS", "preload"),
                    lineinfo=os.environ.get("MXFP4_CUDA_LINEINFO", "0"),
                    extension=str(binary), binary_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),
                    logical_bytes=args.rows * args.cols * (5.0625 if pre is not None else 3.0625),
                    note="One kernel after ten warmups; preallocated outputs and fixed explicit seed. "
                         "Logical traffic excludes transaction amplification and cache effects.")
    args.output.write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
