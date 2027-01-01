"""Unit tests for differentiable FrequencyLoss, TrainDISTS, TrainLPIPS, and LightPatchDiscriminator."""

from __future__ import annotations

import torch

from anires.perceptual_losses import (
    FrequencyLoss,
    LightPatchDiscriminator,
    TrainDISTS,
    TrainLPIPS,
    d_hinge_loss,
    g_hinge_loss,
)


def test_frequency_loss_zero_and_grad() -> None:
    fl = FrequencyLoss()
    t = torch.rand(2, 3, 64, 64)
    assert float(fl(t, t).item()) < 1e-6
    p = (t + 0.05 * torch.randn_like(t)).clamp(0, 1).detach().requires_grad_(True)
    loss = fl(p, t)
    loss.backward()
    assert p.grad is not None and torch.isfinite(p.grad).all() and loss.item() > 0.0


def test_train_dists_lpips_grad() -> None:
    t = torch.rand(1, 3, 64, 64)
    p = (t + 0.05 * torch.randn_like(t)).clamp(0, 1).detach().requires_grad_(True)
    ld = TrainDISTS()(p, t)
    ll = TrainLPIPS()(p, t)
    (ld + ll).backward()
    assert p.grad is not None and torch.isfinite(p.grad).all()
    assert ld.item() > 0.0 and ll.item() > 0.0


def test_patch_discriminator_hinge() -> None:
    disc = LightPatchDiscriminator(base=16)
    real = torch.rand(2, 3, 64, 64)
    fake = torch.rand(2, 3, 64, 64, requires_grad=True)
    dl = d_hinge_loss(disc(real), disc(fake.detach()))
    gl = g_hinge_loss(disc(fake))
    assert torch.isfinite(dl) and torch.isfinite(gl)
    gl.backward()
    assert fake.grad is not None and torch.isfinite(fake.grad).all()


def test_local_grain_and_dark_region_losses() -> None:
    from anires.perceptual_losses import DarkRegionLoss, LocalGrainLoss

    gl = LocalGrainLoss()
    dl = DarkRegionLoss()
    t = torch.rand(2, 3, 64, 64)
    assert float(gl(t, t).item()) < 1e-4
    assert float(dl(t, t).item()) < 1e-6
    p = (t + 0.05 * torch.randn_like(t)).clamp(0, 1).detach().requires_grad_(True)
    loss = gl(p, t) + dl(p, t)
    loss.backward()
    assert p.grad is not None and torch.isfinite(p.grad).all() and loss.item() > 0.0


def test_multiband_frequency_loss() -> None:
    from anires.perceptual_losses import MultiBandFrequencyLoss

    mb = MultiBandFrequencyLoss()
    t = torch.rand(2, 3, 64, 64)
    assert float(mb(t, t).item()) < 1e-6
    p = (t + 0.05 * torch.randn_like(t)).clamp(0, 1).detach().requires_grad_(True)
    loss = mb(p, t)
    loss.backward()
    assert p.grad is not None and torch.isfinite(p.grad).all() and loss.item() > 0.0


def test_wavelet_detail_loss() -> None:
    from anires.perceptual_losses import WaveletDetailLoss

    wl = WaveletDetailLoss()
    t = torch.rand(2, 3, 64, 64)
    assert float(wl(t, t).item()) < 1e-6
    p = (t + 0.05 * torch.randn_like(t)).clamp(0, 1).detach().requires_grad_(True)
    loss = wl(p, t)
    loss.backward()
    assert p.grad is not None and torch.isfinite(p.grad).all() and loss.item() > 0.0
