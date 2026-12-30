"""Numerical parity tests for SM86 Triton fused fidelity loss."""
import pytest
import torch

from anires.train import fidelity_loss

pytest.importorskip("triton")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("shape", [(4, 3, 160, 160), (8, 3, 192, 192), (2, 3, 98, 130)])
@pytest.mark.parametrize("channels_last", [False, True])
def test_fused_fidelity_loss_parity(shape, channels_last):
    from anires.triton_ops import fused_fidelity_loss

    torch.manual_seed(42)
    base_p = torch.rand(shape, device="cuda", dtype=torch.float32)
    base_t = torch.rand(shape, device="cuda", dtype=torch.float32)
    if channels_last:
        base_p = base_p.contiguous(memory_format=torch.channels_last)
        base_t = base_t.contiguous(memory_format=torch.channels_last)

    p_ref = base_p.clone().requires_grad_(True)
    loss_ref = fidelity_loss(p_ref, base_t)
    loss_ref.backward()

    p_tri = base_p.clone().requires_grad_(True)
    loss_tri = fused_fidelity_loss(p_tri, base_t)
    loss_tri.backward()

    torch.testing.assert_close(loss_tri, loss_ref, atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(p_tri.grad, p_ref.grad, atol=1e-5, rtol=1e-4)
