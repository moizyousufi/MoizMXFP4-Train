# Copyright (c) 2026 Moiz Yousufi
# SPDX-License-Identifier: Apache-2.0

"""Scale-bit optimization must preserve all four output buffers exactly."""
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch


SNIPPET = r'''
import sys
import torch
from mxfp4_llm.backends.blackwell import quantize_dual_output
torch.manual_seed(912)
outputs = []
# Every BF16 encoding, including tiny values, infinities and NaNs. Each row is
# a complete constant block, exercising every possible BF16 block maximum.
all_bf16 = torch.arange(65536, dtype=torch.int32).to(torch.int16).view(torch.bfloat16)
exhaustive = all_bf16[:, None].expand(-1, 32).contiguous().cuda()
for stochastic in (False, True):
    outputs.extend(t.cpu() for t in quantize_dual_output(
        exhaustive, stochastic, stochastic, seed=123))
for shape in ((32, 96), (256, 384)):
    x = (torch.randn(shape) * 4).to('cuda', torch.bfloat16)
    pre = torch.randn_like(x)
    for kwargs in (
        dict(stoch_A=False, stoch_B=False),
        dict(stoch_A=True, stoch_B=False),
        dict(stoch_A=False, stoch_B=True),
        dict(stoch_A=True, stoch_B=True, rht=True),
        dict(stoch_A=False, stoch_B=False, gelu=True),
        dict(stoch_A=True, stoch_B=True, gelu_bwd_pre=pre),
    ):
        outputs.extend(t.cpu() for t in quantize_dual_output(x, seed=123, **kwargs))
torch.save(outputs, sys.argv[1])
'''


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Blackwell GPU required")
@pytest.mark.parametrize("tile", [1, 2])
def test_bit_scale_matches_legacy(tile, tmp_path):
    results = []
    for enabled in (0, 1):
        dest = tmp_path / f"scale_{enabled}.pt"
        env = dict(os.environ, MXFP4_DUAL_BIT_SCALE=str(enabled), MXFP4_DUAL_KERNEL="v3",
                   MXFP4_DUAL_TN_MULT=str(tile))
        proc = subprocess.run([sys.executable, "-c", SNIPPET, str(dest)],
                              cwd=Path(__file__).resolve().parents[1], env=env,
                              capture_output=True, text=True, timeout=600)
        assert proc.returncode == 0, proc.stdout + proc.stderr
        results.append(torch.load(dest, weights_only=True))
    for index, (legacy, bits) in enumerate(zip(*results)):
        assert torch.equal(legacy, bits), f"output {index} differs with tile {tile}"
