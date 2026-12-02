# SPDX-License-Identifier: Apache-2.0
"""sync_weights() must refuse a weight that is not the whole matrix.

Under FSDP FULL_SHARD the parameter is only whole inside a forward pass. Outside
one it is a 1-D slice of the local shard (use_orig_params=True) or a size-0
tensor (use_orig_params=False) -- and sync_weights() is specified to run after
optimizer.step(), which is outside forward.

Both quantize paths already rejected that, so this is not guarding a correctness
hole. It guards the *message*: the native path said "input must be 2D [M, N]"
and the software path raised a reshape error on the scale matrix, neither of
which mentions FSDP for a failure whose only cause is FSDP.

FSDP itself cannot be used to reach this state on one GPU -- it downgrades
FULL_SHARD to NO_SHARD at world_size=1 -- so the shard shapes are reproduced
directly.
"""

import pytest
import torch

from mxfp4_llm.nn.linear import MXFP4Linear

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(),
                                reason="needs a CUDA device")

H, O = 512, 1376


def _layer(**kw):
    layer = MXFP4Linear(H, O, device="cuda", dtype=torch.bfloat16, **kw)
    layer.sync_weights()
    return layer


@pytest.mark.parametrize("use_native", [True, False])
@pytest.mark.parametrize("n_elem,label", [
    ((H * O) // 2, "1-D half shard (use_orig_params=True)"),
    (0, "size-0 tensor (use_orig_params=False)"),
])
def test_sharded_weight_is_refused_by_name(use_native, n_elem, label):
    layer = _layer(use_native=use_native)
    layer.weight = torch.nn.Parameter(
        layer.weight.detach().reshape(-1)[:n_elem].clone())

    with pytest.raises(RuntimeError) as exc:
        layer.sync_weights()

    msg = str(exc.value)
    assert "FSDP" in msg, f"error does not name the cause ({label}): {msg}"
    assert "summon_full_params" in msg, f"error does not name the fix: {msg}"


def test_full_weight_still_syncs():
    """The guard must not reject the ordinary case."""
    layer = _layer()
    before = layer._weight_fp4_packed.clone()
    with torch.no_grad():
        layer.weight.add_(0.01)
    layer.sync_weights()
    assert layer._weight_fp4_packed.shape == before.shape
    assert not torch.equal(layer._weight_fp4_packed, before), \
        "cache did not refresh after a weight change"


def test_guard_does_not_fire_on_a_transposed_view():
    """A [in, out] weight is a real misconfiguration, and must still be caught."""
    layer = _layer()
    layer.weight = torch.nn.Parameter(layer.weight.detach().t().contiguous())
    with pytest.raises(RuntimeError, match="full weight"):
        layer.sync_weights()
