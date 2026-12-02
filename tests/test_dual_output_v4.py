# Copyright (c) 2026 Moiz Yousufi
# SPDX-License-Identifier: Apache-2.0

"""The v4 dual-output kernel against v3, and its stochastic rounding against
the definition.

Nearest mode (plain, fused GELU, GELU backward) must match v3 byte for byte.
v4 only changes how the work is organised, not what is computed.

Stochastic mode changes by design: v3's fixed +-0.25 dither is unbiased only
for |x/scale| < 2. The checks below are structural rather than byte
comparisons:
  * scales equal the nearest-mode scales;
  * every code is one of the two E2M1 neighbours of the exact scaled value;
  * E[dequant] == x per value, including the [2,4) and [4,6] ranges where v3
    measured +-0.20 and round-to-nearest bias. v3's own unbiasedness test
    averaged signed error over a symmetric distribution and could not see
    this, because the bias is odd in x.

On sm_100a the hardware cvt.rs path is tested when available, and the
software path is always tested.
"""

import numpy as np
import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

E2M1 = np.array([0., .5, 1., 1.5, 2., 3., 4., 6.,
                 -0., -.5, -1., -1.5, -2., -3., -4., -6.])


def _kernels():
    from mxfp4_llm.backends.blackwell import _load_cuda_kernels
    return _load_cuda_kernels()


@pytest.fixture(autouse=True)
def _restore_selection():
    yield
    k = _kernels()
    k.dual_set_kernel(0)
    k.dual_set_sr(-1)
    k.dual_set_gelu(-1)


def _q(x, version, **kw):
    from mxfp4_llm.backends.blackwell import quantize_dual_output
    k = _kernels()
    k.dual_set_kernel(version)
    assert k.dual_config() // 10 == version
    out = quantize_dual_output(x, **kw)
    torch.cuda.synchronize()
    return [t.cpu().numpy() for t in out]


def _sr_modes():
    k = _kernels()
    modes = [0]
    try:
        k.dual_set_sr(1)
        modes.append(1)
    except RuntimeError:
        pass
    k.dual_set_sr(-1)
    return modes


def _inputs(M, N, seed=0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn(M, N, generator=g)
    # Row-dependent magnitudes across the full range, plus blocks that hit
    # every special case of the scale computation.
    x *= torch.logspace(-30, 30, M, base=2.0)[:, None]
    x[0, :64] = 0.0                               # all-zero blocks
    x[1, :32] = 1e-39                             # BF16-subnormal block (slow path)
    x[2, :32] = 2.0 ** -125                       # tiny normal, legacy scale path
    x[3, 5] = float("inf")                        # non-finite absmax (slow path)
    x[4, :32] = 6.0 * 2.0 ** 10                   # exact power-of-two edges
    x[5, :32] = torch.linspace(-3, 3, 32)
    x[6, 7] = -0.0
    return x.to("cuda", torch.bfloat16)


@pytest.mark.parametrize("M,N", [(128, 128), (256, 384), (1024, 2048)])
@pytest.mark.parametrize("fusion", ["none", "gelu", "gelu_bwd"])
def test_nearest_matches_v3_bytes(M, N, fusion):
    x = _inputs(M, N)
    if fusion != "none":
        x = x.float().clamp(-40, 40).to(torch.bfloat16)   # finite GELU inputs
    pre = _inputs(M, N, seed=1).float().clamp(-8, 8).to(torch.bfloat16) \
        if fusion == "gelu_bwd" else None
    kw = dict(stoch_A=False, stoch_B=False, gelu=fusion == "gelu", gelu_bwd_pre=pre)
    _kernels().dual_set_gelu(0)     # byte identity holds for the exact GELU
    ref = _q(x, 3, **kw)
    new = _q(x, 4, **kw)
    for name, a, b in zip(("output_A", "scales_A", "output_B", "scales_B"), ref, new):
        bad = np.flatnonzero(a != b)
        assert bad.size == 0, f"{name}: {bad.size} bytes differ, first at {bad[:8]}"


def _decode(packed, rows, cols):
    b = packed.reshape(rows, cols // 2)
    out = np.empty((rows, cols))
    out[:, 0::2] = E2M1[b >> 4]
    out[:, 1::2] = E2M1[b & 0xF]
    return out


def _scale_matrix(scales_sw, rows, cols):
    """Undo the TMEM swizzle: [rows, cols/32] E8M0 exponents -> float."""
    sc = cols // 32
    ncb = (sc + 3) // 4
    r = np.arange(rows)[:, None]
    c = np.arange(sc)[None, :]
    idx = ((r // 128) * ncb + c // 4) * 512 + (r % 32) * 16 + ((r % 128) // 32) * 4 + c % 4
    e = scales_sw[idx].astype(np.float64) - 127.0
    return np.repeat(np.exp2(e), 32, axis=1)


@pytest.mark.parametrize("sr", _sr_modes() if torch.cuda.is_available() else [0])
@pytest.mark.parametrize("fusion", ["none", "gelu_bwd"])
def test_stochastic_is_neighbour_rounding(sr, fusion):
    """Same scales as nearest, and every code is a true E2M1 neighbour."""
    M, N = 256, 256
    torch.manual_seed(3)
    x = (torch.randn(M, N, device="cuda") * 0.02).to(torch.bfloat16)
    pre = torch.randn(M, N, device="cuda").to(torch.bfloat16) if fusion == "gelu_bwd" else None
    _kernels().dual_set_sr(sr)
    near = _q(x, 4, stoch_A=False, stoch_B=False, gelu_bwd_pre=pre)
    sto = _q(x, 4, stoch_A=True, stoch_B=True, seed=11, gelu_bwd_pre=pre)
    assert np.array_equal(near[1], sto[1]) and np.array_equal(near[3], sto[3])
    if fusion == "gelu_bwd":
        return   # the neighbour check needs the kernel's f32 GELU-backward values

    grid = np.unique(np.abs(E2M1))
    xf = x.float().cpu().numpy().astype(np.float64)
    for packed, scales, val, rows, cols in (
            (sto[0], sto[1], xf, M, N), (sto[2], sto[3], xf.T.copy(), N, M)):
        y = val / _scale_matrix(scales, rows, cols)
        q = _decode(packed, rows, cols)
        a = np.abs(y)
        lo = grid[np.clip(np.searchsorted(grid, a, side="right") - 1, 0, 7)]
        hi = grid[np.clip(np.searchsorted(grid, a, side="left"), 0, 7)]
        ok = np.isclose(np.abs(q), lo) | np.isclose(np.abs(q), hi)
        assert ok.all(), f"{(~ok).sum()} codes are not neighbours of the scaled value"
        nz = q != 0
        assert (np.sign(q[nz]) == np.sign(y[nz])).all()


@pytest.mark.parametrize("sr", _sr_modes() if torch.cuda.is_available() else [0])
def test_stochastic_unbiased_per_value(sr):
    """E[dequant(x)] == x at every magnitude, in both orientations.

    Each 32-block (row- and column-wise) holds exactly one 6.0, pinning
    scale = 1, and every other element sits at a known value. v3 fails this
    at 2.3 (mean 2.094) and 4.6 (mean 4.0).
    """
    _kernels().dual_set_sr(sr)
    M = N = 128          # v4 needs whole 128x128 tiles; smaller shapes run v3
    vals = [0.3, 1.3, 1.9, 2.3, 2.7, 3.6, 4.6, 5.4, -2.3, -4.6]
    i = torch.arange(M, device="cuda")[:, None]
    j = torch.arange(N, device="cuda")[None, :]
    diag = ((i % 32) == (j % 32)).cpu().numpy()
    trials = 512
    for v in vals:
        x = torch.full((M, N), v, device="cuda", dtype=torch.bfloat16)
        x[(i % 32) == (j % 32)] = 6.0
        vb = float(torch.tensor(v, dtype=torch.bfloat16))
        accA = np.zeros((M, N)); accB = np.zeros((N, M))
        for s in range(trials):
            a, _, b, _ = _q(x, 4, stoch_A=True, stoch_B=True, seed=1000 + s)
            accA += _decode(a, M, N)
            accB += _decode(b, N, M)
        for name, acc in (("A", accA), ("B", accB.T)):
            est = (acc / trials)[~diag]
            # Binomial standard error of the mean over trials x elements.
            lo = np.floor(abs(vb) * 2) / 2 if abs(vb) < 2 else (np.floor(abs(vb)) if abs(vb) < 4 else 4.0)
            hi = lo + (0.5 if abs(vb) < 2 else (1.0 if abs(vb) < 4 else 2.0))
            p = (abs(vb) - lo) / (hi - lo)
            se = (hi - lo) * np.sqrt(p * (1 - p) / (trials * est.size)) + 1e-12
            bias = est.mean() - vb
            assert abs(bias) < 6 * se + 2e-3 * (hi - lo), \
                f"{name}: value {vb}: mean {est.mean():.5f}, bias {bias:+.5f} (se {se:.5f})"


@pytest.mark.parametrize("sr", _sr_modes() if torch.cuda.is_available() else [0])
def test_stochastic_decisions_are_independent(sr):
    """Neighbouring elements, and the same element in A and B, must round
    independently: the rounding-error correlation is ~0."""
    _kernels().dual_set_sr(sr)
    M = N = 128
    x = torch.full((M, N), 2.5, device="cuda", dtype=torch.bfloat16)   # p = 0.5 in [2,3]
    i = torch.arange(M, device="cuda")[:, None]
    j = torch.arange(N, device="cuda")[None, :]
    x[(i % 32) == (j % 32)] = 6.0
    diag = ((i % 32) == (j % 32)).cpu().numpy()
    ups_a, ups_b = [], []
    for s in range(64):
        a, _, b, _ = _q(x, 4, stoch_A=True, stoch_B=True, seed=77 + s)
        ups_a.append(_decode(a, M, N) > 2.5)
        ups_b.append(_decode(b, N, M).T > 2.5)
    ua = np.stack(ups_a).astype(np.float64)
    ub = np.stack(ups_b).astype(np.float64)
    ua[:, diag] = np.nan
    ub[:, diag] = np.nan

    def corr(p, q):
        m = ~(np.isnan(p) | np.isnan(q))
        return np.corrcoef(p[m], q[m])[0, 1]

    assert abs(np.nanmean(ua) - 0.5) < 0.02 and abs(np.nanmean(ub) - 0.5) < 0.02
    for lag in (1, 2, 3, 4, 5, 8):   # within and across the 4-element groups
        c = corr(ua[:, :, :-lag], ua[:, :, lag:])
        assert abs(c) < 0.03, f"A lag {lag}: correlation {c:.4f}"
        c = corr(ub[:, :-lag, :], ub[:, lag:, :])
        assert abs(c) < 0.03, f"B lag {lag}: correlation {c:.4f}"
    c = corr(ua, ub)
    assert abs(c) < 0.03, f"A/B correlation {c:.4f}"


def test_seed_determinism():
    torch.manual_seed(5)
    x = torch.randn(256, 512, device="cuda").to(torch.bfloat16)
    a = _q(x, 4, stoch_A=True, stoch_B=True, seed=42)
    b = _q(x, 4, stoch_A=True, stoch_B=True, seed=42)
    c = _q(x, 4, stoch_A=True, stoch_B=True, seed=43)
    assert all(np.array_equal(p, q) for p, q in zip(a, b))
    assert not np.array_equal(a[0], c[0]) and not np.array_equal(a[2], c[2])


def test_falls_back_to_v3_for_partial_tiles_and_rht():
    """Shapes that are not whole v4 tiles, and RHT, keep v3's exact output."""
    torch.manual_seed(9)
    for (M, N), rht in (((96, 160), False), ((256, 256), True)):
        x = torch.randn(M, N, device="cuda").to(torch.bfloat16)
        ref = _q(x, 3, stoch_A=False, stoch_B=False, rht=rht)
        new = _q(x, 4, stoch_A=False, stoch_B=False, rht=rht)
        assert all(np.array_equal(p, q) for p, q in zip(ref, new))


def test_v4_is_the_kernel_under_test():
    """Guard for the tests above: at a whole-tile shape v4's stochastic stream
    differs from v3's, so a silent fallback to v3 would be visible."""
    torch.manual_seed(1)
    x = torch.randn(128, 128, device="cuda").to(torch.bfloat16)
    a = _q(x, 3, stoch_A=True, stoch_B=True, seed=5)
    b = _q(x, 4, stoch_A=True, stoch_B=True, seed=5)
    assert not np.array_equal(a[0], b[0])


@pytest.mark.parametrize("fusion", ["gelu", "gelu_bwd"])
def test_fast_gelu_is_the_same_function(fusion):
    """MXFP4_GELU=fast (tanh.approx) changes GELU by ~5e-4 relative, so nearest
    codes may only move across a rounding boundary: to an adjacent code, and
    rarely. Scales must be unchanged except where a block's absmax sits on a
    power-of-two edge."""
    M, N = 256, 512
    torch.manual_seed(4)
    x = (torch.randn(M, N, device="cuda") * 2).to(torch.bfloat16)
    pre = (torch.randn(M, N, device="cuda") * 2).to(torch.bfloat16) if fusion == "gelu_bwd" else None
    kw = dict(stoch_A=False, stoch_B=False, gelu=fusion == "gelu", gelu_bwd_pre=pre)
    k = _kernels()
    k.dual_set_gelu(0)
    exact = _q(x, 4, **kw)
    k.dual_set_gelu(1)
    fast = _q(x, 4, **kw)
    for packed_e, scales_e, packed_f, scales_f, rows, cols in (
            (exact[0], exact[1], fast[0], fast[1], M, N),
            (exact[2], exact[3], fast[2], fast[3], N, M)):
        # Compare dequantized values: a block whose absmax crosses a power of
        # two changes its scale, which moves every code in it, legitimately.
        de = _decode(packed_e, rows, cols) * _scale_matrix(scales_e, rows, cols)
        df = _decode(packed_f, rows, cols) * _scale_matrix(scales_f, rows, cols)
        changed = (de != df).mean()
        rel = np.abs(de - df).sum() / np.abs(de).sum()
        assert changed < 0.01, f"{changed:.4f} of values changed"
        assert rel < 2e-3, f"relative L1 change {rel:.2e}"


def test_generator_stream_follows_cuda_seed():
    """No explicit seed: v4 draws from the default CUDA generator, so
    torch.cuda.manual_seed reproduces it and successive calls differ."""
    from mxfp4_llm.backends.blackwell import quantize_dual_output
    _kernels().dual_set_kernel(4)
    torch.manual_seed(2)
    x = torch.randn(128, 256, device="cuda").to(torch.bfloat16)
    torch.cuda.manual_seed(123)
    a = quantize_dual_output(x, stoch_A=True, stoch_B=True)[0].clone()
    b = quantize_dual_output(x, stoch_A=True, stoch_B=True)[0].clone()
    torch.cuda.manual_seed(123)
    c = quantize_dual_output(x, stoch_A=True, stoch_B=True)[0].clone()
    assert torch.equal(a, c) and not torch.equal(a, b)


def test_cuda_graph_replays_draw_new_noise():
    """Captured v4 stochastic quantization gets fresh Philox offsets on every
    replay (a captured host seed would repeat the same noise each step), while
    v3 refuses to be captured."""
    from mxfp4_llm.backends.blackwell import quantize_dual_output
    k = _kernels()
    k.dual_set_kernel(4)
    torch.manual_seed(3)
    x = torch.randn(128, 256, device="cuda").to(torch.bfloat16)
    bufs = tuple(t.clone() for t in quantize_dual_output(x, stoch_A=True, stoch_B=True))
    near = quantize_dual_output(x, stoch_A=False, stoch_B=False)
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        quantize_dual_output(x, stoch_A=True, stoch_B=True, out=bufs)
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        quantize_dual_output(x, stoch_A=True, stoch_B=True, out=bufs)
    outs = []
    for _ in range(3):
        graph.replay()
        torch.cuda.synchronize()
        outs.append([t.clone() for t in bufs])
    assert not torch.equal(outs[0][0], outs[1][0]) and not torch.equal(outs[1][2], outs[2][2])
    for o in outs:   # every replay is still a valid quantization: same scales as nearest
        assert torch.equal(o[1], near[1]) and torch.equal(o[3], near[3])

    k.dual_set_kernel(3)
    graph3 = torch.cuda.CUDAGraph()
    with pytest.raises(RuntimeError, match="not CUDA-graph safe"):
        with torch.cuda.graph(graph3):
            quantize_dual_output(x, stoch_A=True, stoch_B=True, out=bufs)
