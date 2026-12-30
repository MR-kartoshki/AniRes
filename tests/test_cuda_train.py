"""Numerical parity tests for native SM86 WMMA training kernels."""
import pytest
import torch
from torch.nn import functional as F

from anires.cuda_train import is_available, sm86_conv3x3_c32
from anires.model import AniRes
# triton imported lazily inside CUDA test


@pytest.mark.skipif(not is_available(), reason="SM86 CUDA training library unavailable")
@pytest.mark.parametrize("dtype,tol_out,tol_g", [
    (torch.float16, 5e-3, 1.5e-2),
    (torch.bfloat16, 3e-2, 8e-2),
])
@pytest.mark.parametrize("shape", [(1, 32, 32, 32), (4, 32, 64, 80), (32, 32, 96, 96)])
@pytest.mark.parametrize("relu", [False, True])
def test_sm86_conv3x3_c32_parity(dtype, tol_out, tol_g, shape, relu):
    torch.manual_seed(17)
    x_f32 = torch.randn(shape, device="cuda", dtype=torch.float32) * 0.5
    w_f32 = torch.randn((32, 32, 3, 3), device="cuda", dtype=torch.float32) * 0.1
    b_f32 = torch.randn((32,), device="cuda", dtype=torch.float32) * 0.05
    go_f32 = torch.randn(shape, device="cuda", dtype=torch.float32) * 0.1

    x_ref = x_f32.to(dtype=dtype).float().to(memory_format=torch.channels_last).detach().requires_grad_(True)
    w_ref = w_f32.to(dtype=dtype).float().detach().requires_grad_(True)
    b_ref = b_f32.to(dtype=dtype).float().detach().requires_grad_(True)
    y_ref_pre = F.conv2d(x_ref, w_ref, b_ref, padding=1)
    y_ref = F.relu(y_ref_pre) if relu else y_ref_pre

    x_cu = x_f32.to(dtype=dtype).to(memory_format=torch.channels_last).detach().requires_grad_(True)
    w_cu = w_f32.to(dtype=dtype).float().detach().requires_grad_(True)
    b_cu = b_f32.to(dtype=dtype).float().detach().requires_grad_(True)
    y_cu = sm86_conv3x3_c32(x_cu, w_cu, b_cu, relu=relu)
    y_cu.backward(go_f32.to(dtype=dtype).to(memory_format=torch.channels_last))

    # For relu=True, apply the same post-rounding ReLU mask to isolate kernel math
    # from BF16/FP16 sign flips right at 0.0.
    y_bwd = (y_ref_pre * (y_cu.detach().float() > 0)) if relu else y_ref_pre
    y_bwd.backward(go_f32.to(dtype=dtype).float().to(memory_format=torch.channels_last))

    assert y_cu.dtype == dtype
    # Compare relative to tensor magnitude for large batch wgrad reductions.
    scale_w = w_ref.grad.abs().max().clamp_min(1.0)
    scale_b = b_ref.grad.abs().max().clamp_min(1.0)
    torch.testing.assert_close(y_cu.float(), y_ref, atol=tol_out, rtol=tol_out)
    torch.testing.assert_close(x_cu.grad.float(), x_ref.grad, atol=tol_g, rtol=tol_g)
    torch.testing.assert_close(w_cu.grad / scale_w, w_ref.grad / scale_w, atol=tol_g, rtol=tol_g)
    torch.testing.assert_close(b_cu.grad / scale_b, b_ref.grad / scale_b, atol=tol_g, rtol=tol_g)


@pytest.mark.skipif(not is_available(), reason="SM86 CUDA training library unavailable")
@pytest.mark.parametrize("dtype,tol", [(torch.float16, 1.5e-2), (torch.bfloat16, 5e-2)])
def test_sm86_block_end_tanh_parity(dtype, tol):
    from anires.cuda_train import sm86_block_end_tanh
    torch.manual_seed(23)
    x = (torch.randn(8, 32, 64, 80, device="cuda") * 0.4).to(dtype).to(memory_format=torch.channels_last)
    h = (torch.randn(8, 32, 64, 80, device="cuda") * 0.4).to(dtype).to(memory_format=torch.channels_last)
    w2 = (torch.randn(32, 32, 3, 3, device="cuda") * 0.1).to(dtype)
    b2 = (torch.randn(32, device="cuda") * 0.05).to(dtype)
    wg = (torch.randn(32, 32, 1, 1, device="cuda") * 0.15).to(dtype)
    bg = (torch.randn(32, device="cuda") * 0.05).to(dtype)
    go = (torch.randn(8, 32, 64, 80, device="cuda") * 0.1).to(dtype).to(memory_format=torch.channels_last)

    xr, hr = x.float().detach().requires_grad_(True), h.float().detach().requires_grad_(True)
    w2r, b2r = w2.float().detach().requires_grad_(True), b2.float().detach().requires_grad_(True)
    wgr, bgr = wg.float().detach().requires_grad_(True), bg.float().detach().requires_grad_(True)
    rr = F.conv2d(hr, w2r, b2r, padding=1)
    yr = (xr + rr) * (1 + 0.5 * F.conv2d(rr, wgr, bgr).tanh())
    yr.backward(go.float())

    xc, hc = x.detach().requires_grad_(True), h.detach().requires_grad_(True)
    w2c, b2c = w2.float().detach().requires_grad_(True), b2.float().detach().requires_grad_(True)
    wgc, bgc = wg.float().detach().requires_grad_(True), bg.float().detach().requires_grad_(True)
    yc = sm86_block_end_tanh(xc, hc, w2c, b2c, wgc, bgc)
    yc.backward(go)

    torch.testing.assert_close(yc.float(), yr, atol=tol, rtol=tol)
    torch.testing.assert_close(xc.grad.float(), xr.grad, atol=tol, rtol=tol)
    torch.testing.assert_close(hc.grad.float(), hr.grad, atol=tol, rtol=tol)
    for gc, gr in [(w2c.grad, w2r.grad), (b2c.grad, b2r.grad), (wgc.grad, wgr.grad), (bgc.grad, bgr.grad)]:
        s = gr.abs().max().clamp_min(1.0)
        torch.testing.assert_close(gc / s, gr / s, atol=tol, rtol=tol)


@pytest.mark.skipif(not is_available(), reason="SM86 CUDA training library unavailable")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_anires_cuda_kernels_full_parity(dtype):
    torch.manual_seed(99)
    ref = AniRes(scales=(2,)).cuda()
    with torch.no_grad():
        for p in ref.parameters():
            p.add_(torch.randn_like(p) * 0.03)
    fast = AniRes(scales=(2,), diff_rep=True, cuda_kernels=True).cuda()
    fast.load_state_dict(ref.state_dict())

    x = torch.rand(4, 3, 96, 96, device="cuda", dtype=torch.float32).to(memory_format=torch.channels_last)
    t = torch.rand(4, 3, 192, 192, device="cuda", dtype=torch.float32).to(memory_format=torch.channels_last)

    with torch.autocast("cuda", dtype=dtype):
        pr = ref(x, 2)
    pytest.importorskip('triton')
    from anires.triton_ops import fused_fidelity_loss
    lr = fused_fidelity_loss(pr.float(), t)
    lr.backward()

    with torch.autocast("cuda", dtype=dtype):
        pf = fast(x, 2)
    lf = fused_fidelity_loss(pf.float(), t)
    lf.backward()

    tol = 2e-2 if dtype == torch.float16 else 8e-2
    assert (pf.float() - pr.float()).abs().max().item() < tol
    assert abs(lf.item() - lr.item()) < 5e-3
    for (nr, prm), (nf, pfm) in zip(ref.named_parameters(), fast.named_parameters()):
        assert nr == nf
        assert torch.isfinite(pfm.grad).all(), f"Nonfinite grad in {nf}"
        diff = (pfm.grad.float() - prm.grad.float()).abs().max().item()
        scale = prm.grad.float().abs().max().clamp_min(1.0).item()
        assert diff / scale < tol, f"{nr}: rel diff {diff/scale:.4f}"
