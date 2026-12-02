# Copyright (c) 2026 Moiz Yousufi
# SPDX-License-Identifier: Apache-2.0

"""The dual-output tile width must not change what the kernel computes.

quantize_dual_output is tiled 64xTN, where TN is chosen per architecture for
bandwidth reasons (MXFP4_DUAL_TN_MULT, see quantize_dual_output.cu). Tiling is
supposed to be invisible to the result: the same elements fall in the same
32-element blocks either way, and stochastic noise is seeded by global element
index rather than by thread, so no rounding decision depends on the tiling.

That invariant is what makes the tile safe to tune, and it is worth testing
rather than assuming, because breaking it produces silently wrong gradients
instead of an error. The kernel reads the env var into a function-local static,
so each setting needs its own process.
"""

import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch

REPO = Path(__file__).resolve().parent.parent
PYPATH = str(REPO / "python")

SNIPPET = """
import sys
import numpy as np
import torch
sys.path.insert(0, %r)
from mxfp4_llm.backends.blackwell import quantize_dual_output

M, N, sa, sb, rht, out = int(sys.argv[2]), int(sys.argv[3]), \
    sys.argv[4] == '1', sys.argv[5] == '1', sys.argv[6] == '1', sys.argv[1]
fusion = sys.argv[7]
g = torch.Generator(device='cpu').manual_seed(7)
x = torch.randn(M, N, generator=g).to('cuda', torch.bfloat16)
pre = torch.randn(M, N, generator=g).to('cuda', torch.bfloat16) if fusion == 'gelu_bwd' else None
a, s_a, b, s_b = quantize_dual_output(x, stoch_A=sa, stoch_B=sb, seed=1234,
                                       rht=rht, gelu=fusion == 'gelu', gelu_bwd_pre=pre)
np.savez(out, a=a.cpu().numpy(), sa=s_a.cpu().numpy(),
         b=b.cpu().numpy(), sb=s_b.cpu().numpy())
""" % PYPATH


def _run(tn_mult, M, N, stoch_a, stoch_b, rht, tmpdir, fusion="none", wide_loads=None):
    out = os.path.join(tmpdir, f"tn{tn_mult}_{wide_loads or 'default'}.npz")
    # These are v3 tile controls; pin v3 so MXFP4_DUAL_KERNEL=v4 in the
    # caller's environment cannot turn this into a v4-vs-v4 comparison.
    env = dict(os.environ, MXFP4_DUAL_TN_MULT=str(tn_mult), MXFP4_DUAL_KERNEL="v3")
    env.pop("MXFP4_DUAL_WIDE_LOADS", None)
    if wide_loads is not None:
        env["MXFP4_DUAL_WIDE_LOADS"] = wide_loads
    r = subprocess.run(
        [sys.executable, "-c", SNIPPET, out, str(M), str(N),
         "1" if stoch_a else "0", "1" if stoch_b else "0", "1" if rht else "0",
         fusion],
        env=env, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, f"TN_MULT={tn_mult} failed:\n{r.stdout}\n{r.stderr}"
    return np.load(out)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a Blackwell GPU")
@pytest.mark.parametrize("stoch_a,stoch_b", [(False, False), (True, True), (False, True)])
@pytest.mark.parametrize("M,N", [(256, 256), (128, 384)])
def test_tile_width_is_bit_identical(M, N, stoch_a, stoch_b):
    """Every output byte must match across tile widths, in every rounding mode.

    Stochastic included on purpose: it is the mode where a thread-indexed RNG
    would silently diverge, and the one whose correctness the paper depends on.
    """
    with tempfile.TemporaryDirectory() as d:
        one = _run(1, M, N, stoch_a, stoch_b, False, d)
        two = _run(2, M, N, stoch_a, stoch_b, False, d)
        for k in ("a", "sa", "b", "sb"):
            assert np.array_equal(one[k], two[k]), (
                f"{k} differs between TN_MULT=1 and 2 at M={M} N={N} "
                f"stoch_A={stoch_a} stoch_B={stoch_b}: "
                f"{int((one[k] != two[k]).sum())} of {one[k].size} bytes")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a Blackwell GPU")
def test_tile_width_is_bit_identical_with_rht():
    """RHT rotates within a 32-element group using warp shuffles, so it is the
    part most likely to notice a change in how lanes map to elements."""
    with tempfile.TemporaryDirectory() as d:
        one = _run(1, 256, 256, True, True, True, d)
        two = _run(2, 256, 256, True, True, True, d)
        for k in ("a", "sa", "b", "sb"):
            assert np.array_equal(one[k], two[k]), f"{k} differs under RHT"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a Blackwell GPU")
@pytest.mark.parametrize("fusion,stoch", [("gelu", False), ("gelu_bwd", True)])
def test_tile_width_is_bit_identical_with_fused_gelu(fusion, stoch):
    """In particular, GELU-backward tiling must not alter gradient quantization."""
    with tempfile.TemporaryDirectory() as d:
        narrow = _run(1, 128, 384, stoch, stoch, False, d, fusion)
        wide = _run(2, 128, 384, stoch, stoch, False, d, fusion)
        for key in ("a", "sa", "b", "sb"):
            assert np.array_equal(narrow[key], wide[key]), f"{key} differs for {fusion}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a Blackwell GPU")
@pytest.mark.parametrize("M,N,stoch_a,stoch_b,rht,fusion", [
    (32, 96, False, False, False, "none"),  # both scale buffers need padding
    (128, 384, True, True, False, "none"),
    (256, 256, False, True, False, "none"),
    (256, 256, True, True, True, "none"),
    (128, 384, False, False, False, "gelu"),
    (128, 384, True, True, False, "gelu_bwd"),
])
def test_streaming_wide_loads_preserve_packed_bytes(M, N, stoch_a, stoch_b, rht, fusion):
    """Changing load overlap must not change any FP4 element or E8M0 scale."""
    with tempfile.TemporaryDirectory() as d:
        preloaded = _run(2, M, N, stoch_a, stoch_b, rht, d, fusion, "preload")
        streamed = _run(2, M, N, stoch_a, stoch_b, rht, d, fusion, "stream")
        for key in ("a", "sa", "b", "sb"):
            assert np.array_equal(preloaded[key], streamed[key]), (
                f"{key} differs for {M}x{N} {fusion} stoch_A={stoch_a} "
                f"stoch_B={stoch_b} rht={rht}")
