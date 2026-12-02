# Copyright (c) 2026 Moiz Yousufi
# SPDX-License-Identifier: Apache-2.0

"""The measured tile policy selects only the intended native specializations."""
import os
import subprocess
import sys

import pytest
import torch


SNIPPET = r'''
import re
import sys
import torch
from mxfp4_llm.backends.blackwell import quantize_dual_output

override = len(sys.argv) > 1 and sys.argv[1] != 'policy'
stream = len(sys.argv) > 1 and sys.argv[1] == 'stream'
default_tile = 1 if torch.cuda.get_device_capability()[0] >= 12 else 2
cases = (
    (2048, 'nearest', 1),
    (2048, 'stochastic', 1),
    (8192, 'gelu', default_tile),
    (8192, 'gelu_bwd', 1),
    (50304, 'stochastic', 1),
)
for n, mode, expected in cases:
    x = torch.randn(8192, n, device='cuda', dtype=torch.bfloat16)
    pre = torch.randn_like(x) if mode == 'gelu_bwd' else None
    stoch = mode in ('stochastic', 'gelu_bwd')
    kwargs = dict(stoch_A=stoch, stoch_B=stoch, seed=123,
                  gelu=mode == 'gelu', gelu_bwd_pre=pre)
    # Compilation and initialization are outside the profiler window.
    quantize_dual_output(x, **kwargs)
    torch.cuda.synchronize()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        quantize_dual_output(x, **kwargs)
        torch.cuda.synchronize()
    names = [e.key for e in prof.key_averages() if 'quantize_dual_output_v3' in e.key]
    assert len(names) == 1, (mode, n, names)
    match = re.search(r'quantize_dual_output_v3<([^>]+)>', names[0])
    assert match, names[0]
    tile_arg = match[1].split(',')[3]
    actual = int(re.search(r'[12]', tile_arg)[0])
    assert actual == (2 if override else expected), (mode, n, actual, names[0])
    assert match[1].split(',')[7].strip() == ('true' if stream else 'false'), names[0]
    del x, pre
'''


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Blackwell GPU required")
@pytest.mark.parametrize("case", ["policy", "override", "stream"])
def test_profiled_policy_selects_measured_modes_and_respects_explicit_override(case):
    env = dict(os.environ, MXFP4_DUAL_TILE_POLICY="profiled", MXFP4_DUAL_BIT_SCALE="0",
               MXFP4_DUAL_KERNEL="v3")   # the policy is a v3 launch control
    env.pop("MXFP4_DUAL_TN_MULT", None)
    env.pop("MXFP4_DUAL_WIDE_LOADS", None)
    if case != "policy":
        env["MXFP4_DUAL_TN_MULT"] = "2"
    if case == "stream":
        env["MXFP4_DUAL_WIDE_LOADS"] = "stream"
    result = subprocess.run([sys.executable, "-c", SNIPPET, case],
                            env=env, capture_output=True, text=True, timeout=600)
    assert result.returncode == 0, result.stdout[-1500:] + "\n" + result.stderr[-2500:]
