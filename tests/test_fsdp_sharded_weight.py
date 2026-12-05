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


# --------------------------------------------------------------------------- #
# FSDP2 (fully_shard): the weight outside a forward pass is a DTensor
# --------------------------------------------------------------------------- #

@pytest.fixture
def mesh():
    """A one-process group and mesh: enough to build a DTensor."""
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
    created = not dist.is_initialized()
    if created:
        dist.init_process_group("gloo", store=dist.HashStore(), rank=0, world_size=1)
    yield init_device_mesh("cuda", (1,))
    if created:
        dist.destroy_process_group()


def _sharded(weight, mesh):
    from torch.distributed.tensor import DTensor, Shard
    return torch.nn.Parameter(DTensor.from_local(weight.detach(), mesh, [Shard(0)],
                                                 run_check=False))


def test_fsdp2_dtensor_weight_is_refused_by_name(mesh):
    """A DTensor reports the whole [out, in] shape, so the shape guard passes it.
    On two ranks, where each holds half the rows, the native quantize then read
    past the local storage (an illegal memory access, 2026-12-05). One rank
    holds every row and would not crash; the guard must refuse it anyway."""
    layer = _layer()
    layer.weight = _sharded(layer.weight, mesh)
    assert tuple(layer.weight.shape) == (O, H)
    with pytest.raises(RuntimeError) as exc:
        layer.sync_weights()
    msg = str(exc.value)
    assert "FSDP2" in msg and "unshard()" in msg, msg


def test_fsdp2_dtensor_weight_is_refused_in_a_fused_group(mesh):
    """A fused Q/K/V group quantizes its members' concatenated weight: the same
    guard, reached through the leader's sync_weights()."""
    from mxfp4_llm.nn.linear import MXFP4ParallelLinears
    layers = [MXFP4Linear(H, n, bias=False, device="cuda", dtype=torch.bfloat16)
              for n in (512, 128, 128)]
    MXFP4ParallelLinears(layers)
    layers[1].weight = _sharded(layers[1].weight, mesh)
    with pytest.raises(RuntimeError, match="FSDP2"):
        layers[0].sync_weights()
