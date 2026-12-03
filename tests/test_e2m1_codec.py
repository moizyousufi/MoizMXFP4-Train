"""The software E2M1 codec against the hardware and the OCP format.

The native quantizers convert with cvt.rn.satfinite / cvt.rs, and the FP4 GEMM
decodes in the tensor cores. dequantize() and the software quantize kernels use
csrc/common/mxfp4_format.h instead. These tests hold the two together:

- every code decodes to its OCP E2M1 value (0, 0.5, 1, 1.5, 2, 3, 4, 6);
- software nearest equals the hardware conversion byte for byte, ties included;
- every software stochastic path rounds between true E2M1 neighbours and is
  unbiased over the whole range, including [4, 6].

Until 2026-12-03 code 0b001 decoded as 0.25, the encoder followed a format with
half these magnitudes (4 and 5 saturated to 6, [0.5, 1) became 1 or 1.5), and
the stochastic kernels rounded to integers.
"""

import pytest
import torch

from mxfp4_llm.backends import detect_backend

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or detect_backend() != "blackwell",
    reason="Blackwell GPU not available")

E2M1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
BF16 = torch.bfloat16


def _bw():
    from mxfp4_llm.backends import blackwell
    return blackwell


def _k():
    return _bw()._load_cuda_kernels()


def _dequant(packed, scales, n):
    return _k().dequantize_mxfp4(packed, scales, n, 32).float()


def _reference_nearest(x):
    """OCP MXFP4 with the engine's block scale, in PyTorch: round half to even."""
    xb = x.float().reshape(-1, 32)
    amax = xb.abs().amax(-1, keepdim=True)
    _, e = torch.frexp(amax)
    p = (e - 3).float()
    p = torch.where(amax > 6 * torch.exp2(p), p + 1, p)
    s = torch.where(amax > 0, torch.exp2(p), torch.ones_like(amax))
    a = (xb / s).abs().clamp_max(6.0)
    step = torch.where(a < 2, 0.5, torch.where(a < 4, 1.0, 2.0))
    k = torch.floor(a / step)
    frac = a / step - k
    up = (frac > 0.5) | ((frac == 0.5) & (torch.remainder(k, 2) == 1))
    return (torch.copysign((k + up.float()) * step, xb) * s).reshape(-1)


def _tie_blocks():
    """Blocks with absmax 6 (scale 1) holding every midpoint between E2M1
    neighbours, the BF16 values either side of each, and every grid value,
    in both signs."""
    mids = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], dtype=BF16)
    bits = mids.view(torch.int16)
    near = torch.cat([mids, (bits + 1).view(BF16), (bits - 1).view(BF16),
                      torch.tensor(E2M1, dtype=BF16)])
    vals = torch.cat([near, -near])                                 # 58 values
    vals = torch.cat([vals, torch.zeros(62 - vals.numel(), dtype=BF16)])
    blocks = torch.stack([torch.cat([torch.tensor([6.0], dtype=BF16), vals[:31]]),
                          torch.cat([torch.tensor([-6.0], dtype=BF16), vals[31:62]])])
    return blocks.reshape(-1).cuda()


def _wide_random():
    torch.manual_seed(0)
    x = torch.randn(64, 1024, device="cuda") * torch.logspace(-6, 6, 1024, device="cuda")
    return x.to(BF16).reshape(-1)


# --------------------------------------------------------------------------- #
# Decoding
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("exp_byte,scale", [(127, 1.0), (124, 0.125), (131, 16.0)])
def test_every_code_decodes_to_its_ocp_value(exp_byte, scale):
    codes = torch.arange(16, dtype=torch.uint8)
    packed = torch.cat([(codes[0::2] << 4) | codes[1::2],          # even code: high nibble
                        torch.zeros(8, dtype=torch.uint8)]).cuda()
    scales = torch.full((1,), exp_byte, dtype=torch.uint8, device="cuda")
    out = _dequant(packed, scales, 32)[:16].cpu()
    want = torch.tensor(E2M1 + [-v for v in E2M1]) * scale
    assert torch.equal(out, want), (out.tolist(), want.tolist())


def test_dequantize_reproduces_the_native_quantizer():
    """dequantize() of the hardware's codes is the OCP value of every element."""
    bw = _bw()
    if not bw._HAS_NATIVE:
        pytest.skip("pre-built native extension not built")
    for x in (_wide_random(), _tie_blocks()):
        packed, scales = bw.quantize(x, round_mode="nearest", use_native=True)
        assert torch.equal(_dequant(packed, scales, x.numel()), _reference_nearest(x))


# --------------------------------------------------------------------------- #
# Nearest
# --------------------------------------------------------------------------- #

def _hardware_nearest(x):
    bw = _bw()
    if not bw._HAS_NATIVE:
        pytest.skip("pre-built native extension not built")
    return bw.quantize(x, round_mode="nearest", use_native=True)


@pytest.mark.parametrize("data", ["wide_random", "ties"])
def test_software_nearest_equals_the_hardware_conversion(data):
    x = _wide_random() if data == "wide_random" else _tie_blocks()
    hp, hs = _hardware_nearest(x)
    sp, ss = _bw().quantize(x, round_mode="nearest", use_native=False)
    assert torch.equal(ss, hs)
    assert torch.equal(sp, hp), "software nearest codes differ from cvt.rn.satfinite"


@pytest.mark.parametrize("data", ["wide_random", "ties"])
def test_fused_kernel_nearest_equals_the_hardware_conversion(data):
    x = _wide_random() if data == "wide_random" else _tie_blocks()
    hp, hs = _hardware_nearest(x)
    packed = torch.zeros(x.numel() // 2, dtype=torch.uint8, device="cuda")
    scales = torch.zeros(x.numel() // 32, dtype=torch.uint8, device="cuda")
    _k().quantize_mxfp4_fused(x, packed, scales, 32, 0, 0)
    assert torch.equal(scales, hs)
    assert torch.equal(packed, hp)


# --------------------------------------------------------------------------- #
# Stochastic: unbiased between true neighbours
# --------------------------------------------------------------------------- #

# In units of the block scale. Each block holds 6.0 (pinning the scale at 1)
# and 31 copies of one value; [4, 6] is where rounding to integers failed.
SR_VALUES = [0.2, 0.6, 1.3, 1.9, 2.4, 3.7, 4.4, 5.2, 5.9]
REPS = 2048


def _sr_input(values=SR_VALUES):
    rows = [[6.0] + [v] * 31 for v in values for _ in range(REPS)]
    return torch.tensor(rows, dtype=BF16, device="cuda").reshape(-1)


def _neighbours(v):
    lo = max(g for g in E2M1 if g <= v)
    hi = min(g for g in E2M1 if g >= v)
    return lo, hi


def _run_sr(path, x, seed):
    k, n = _k(), x.numel()
    packed = torch.zeros(n // 2, dtype=torch.uint8, device="cuda")
    scales = torch.zeros(n // 32, dtype=torch.uint8, device="cuda")
    if path == "single_pass":
        packed, scales = _bw().quantize(x, round_mode="stochastic", use_native=False, seed=seed)
    elif path == "two_step":
        k.compute_e8m0_scales(x, scales, 32)
        k.quantize_mxfp4_stochastic(x, packed, scales, 32, seed)
    elif path == "fused":
        k.quantize_mxfp4_fused(x, packed, scales, 32, seed, 1)
    elif path == "dither_fused":
        packed, scales = _bw().quantize(x, round_mode="dither_scale", seed=seed)
    elif path == "dither_two_step":
        k.compute_e8m0_scales(x, scales, 32)
        k.quantize_mxfp4_dither_scale(x, packed, scales, 32, seed)
    out = _dequant(packed, scales, n)
    return out * (4.0 / 3.0) if path.startswith("dither") else out


@pytest.mark.parametrize("path", ["single_pass", "two_step", "fused",
                                  "dither_fused", "dither_two_step"])
def test_software_stochastic_rounding_is_unbiased(path):
    x = _sr_input()
    out = _run_sr(path, x, seed=1234).reshape(len(SR_VALUES), REPS, 32)[:, :, 1:]
    vals = x.reshape(len(SR_VALUES), REPS, 32)[:, 0, 1].float().cpu()
    for i, v in enumerate(vals.tolist()):
        got = out[i].reshape(-1)
        if not path.startswith("dither"):
            lo, hi = _neighbours(v)
            support = set(got.unique().tolist())
            assert support <= {lo, hi}, f"{v}: values {sorted(support)} outside [{lo}, {hi}]"
        mean = got.mean().item()
        # binomial: sd <= gap/2 <= 1 per element (4/3 of that after the dither
        # scale-back); 5 standard errors over the 63k elements
        sd = 4.0 / 3.0 if path.startswith("dither") else 1.0
        assert abs(mean - v) < 5.0 * sd / got.numel() ** 0.5 + 1e-3, \
            f"{path}: E[q({v})] = {mean}"


def test_stochastic_rounding_depends_on_the_seed():
    x = _sr_input([2.4])
    a = _run_sr("single_pass", x, seed=1)
    b = _run_sr("single_pass", x, seed=2)
    assert not torch.equal(a, b)
    assert torch.equal(a, _run_sr("single_pass", x, seed=1))
