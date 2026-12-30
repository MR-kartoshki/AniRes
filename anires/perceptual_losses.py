"""Differentiable perceptual, frequency-aware, and PatchGAN losses for AniRes v2 fine-tuning."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import spectral_norm

from .perceptual_metrics import DISTS, LPIPS


class FrequencyLoss(nn.Module):
    """Non-adversarial frequency-aware loss: 2D log-amplitude FFT L1 + 2-scale Laplacian high-pass L1.

    Explicitly preserves crisp anime linework, painted textures, and authentic film grain
    with zero VGG memory overhead and zero GAN hallucination risk.
    """

    def __init__(self, fft_weight: float = 0.03, lap_weight: float = 0.05) -> None:
        super().__init__()
        self.fft_weight = fft_weight
        self.lap_weight = lap_weight
        lap_k = torch.tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]], dtype=torch.float32)
        self.register_buffer("lap_k", lap_k.view(1, 1, 3, 3).repeat(3, 1, 1, 1))

    def _lap_l1(self, p: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        k = self.lap_k.to(dtype=p.dtype, device=p.device)
        lp = F.conv2d(F.pad(p, (1, 1, 1, 1), mode="reflect"), k, groups=3)
        lt = F.conv2d(F.pad(t, (1, 1, 1, 1), mode="reflect"), k, groups=3)
        return (lp - lt).abs().mean()

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        p = pred.float()
        t = target.float()
        loss = p.new_tensor(0.0)
        if self.fft_weight > 0.0:
            fp = torch.fft.rfft2(p, norm="ortho")
            ft = torch.fft.rfft2(t, norm="ortho")
            amp_p = torch.log1p(torch.sqrt(fp.real.square() + fp.imag.square() + 1e-8))
            amp_t = torch.log1p(torch.sqrt(ft.real.square() + ft.imag.square() + 1e-8))
            loss = loss + self.fft_weight * (amp_p - amp_t).abs().mean()
        if self.lap_weight > 0.0:
            l1 = self._lap_l1(p, t)
            p2 = F.avg_pool2d(p, 2, stride=2)
            t2 = F.avg_pool2d(t, 2, stride=2)
            l2 = self._lap_l1(p2, t2)
            loss = loss + self.lap_weight * (0.65 * l1 + 0.35 * l2)
        return loss


def _crop_and_subsample(
    pred: torch.Tensor, target: torch.Tensor, max_batch: int, max_side: int
) -> tuple[torch.Tensor, torch.Tensor]:
    if max_batch > 0 and pred.shape[0] > max_batch:
        pred = pred[:max_batch]
        target = target[:max_batch]
    _, _, h, w = pred.shape
    if max_side > 0 and (h > max_side or w > max_side):
        ch = min(h, max_side)
        cw = min(w, max_side)
        y0 = int(torch.randint(0, h - ch + 1, (1,), device=pred.device).item())
        x0 = int(torch.randint(0, w - cw + 1, (1,), device=pred.device).item())
        pred = pred[..., y0 : y0 + ch, x0 : x0 + cw]
        target = target[..., y0 : y0 + ch, x0 : x0 + cw]
    return pred, target


class TrainLPIPS(nn.Module):
    """Differentiable LPIPS-VGG wrapper reusing cached official weights."""

    def __init__(self, max_side: int = 256, max_batch: int = 8) -> None:
        super().__init__()
        self.max_side = max_side
        self.max_batch = max_batch
        self.net = LPIPS("vgg")
        for p in self.net.parameters():
            p.requires_grad_(False)
        self.net.eval()

    def forward(self, pred_01: torch.Tensor, target_01: torch.Tensor) -> torch.Tensor:
        p, t = _crop_and_subsample(pred_01, target_01, self.max_batch, self.max_side)
        p = p.clamp(0.0, 1.0)
        t = t.clamp(0.0, 1.0)
        use_bf16 = p.device.type == "cuda"
        with torch.no_grad(), torch.autocast(p.device.type, dtype=torch.bfloat16, enabled=use_bf16):
            ft = self.net._extract(t)
        with torch.autocast(p.device.type, dtype=torch.bfloat16, enabled=use_bf16):
            fp = self.net._extract(p)
        val = p.new_zeros(p.shape[0], dtype=torch.float32)
        for a, b, lin in zip(fp, ft, self.net.lins):
            diff = (a.float() - b.float()).square()
            val = val + F.conv2d(diff, lin.weight.float()).mean(dim=(1, 2, 3))
        return val.mean()


class TrainDISTS(nn.Module):
    """Differentiable DISTS wrapper reusing cached official VGG16 + alpha/beta weights."""

    def __init__(self, max_side: int = 256, max_batch: int = 8) -> None:
        super().__init__()
        self.max_side = max_side
        self.max_batch = max_batch
        self.net = DISTS()
        for p in self.net.parameters():
            p.requires_grad_(False)
        self.net.eval()

    def forward(self, pred_01: torch.Tensor, target_01: torch.Tensor) -> torch.Tensor:
        p, t = _crop_and_subsample(pred_01, target_01, self.max_batch, self.max_side)
        p = p.clamp(0.0, 1.0)
        t = t.clamp(0.0, 1.0)
        use_bf16 = p.device.type == "cuda"
        with torch.no_grad(), torch.autocast(p.device.type, dtype=torch.bfloat16, enabled=use_bf16):
            ft = self.net._extract(t)
        with torch.autocast(p.device.type, dtype=torch.bfloat16, enabled=use_bf16):
            fp = self.net._extract(p)
        c1, c2 = 1e-6, 1e-6
        denom = self.net.alpha.sum() + self.net.beta.sum()
        alpha_s = torch.split(self.net.alpha / denom, self.net.chns, dim=1)
        beta_s = torch.split(self.net.beta / denom, self.net.chns, dim=1)
        dist1 = p.new_zeros(p.shape[0], dtype=torch.float32)
        dist2 = p.new_zeros(p.shape[0], dtype=torch.float32)
        for a, b, al, be in zip(fp, ft, alpha_s, beta_s):
            af = a.float()
            bf = b.float()
            mx = af.mean(dim=(2, 3), keepdim=True)
            my = bf.mean(dim=(2, 3), keepdim=True)
            vx = (af * af).mean(dim=(2, 3), keepdim=True) - mx * mx
            vy = (bf * bf).mean(dim=(2, 3), keepdim=True) - my * my
            cxy = (af * bf).mean(dim=(2, 3), keepdim=True) - mx * my
            s1 = (2.0 * mx * my + c1) / (mx * mx + my * my + c1)
            s2 = (2.0 * cxy + c2) / (vx + vy + c2)
            dist1 = dist1 + (al * s1).sum(dim=(1, 2, 3))
            dist2 = dist2 + (be * s2).sum(dim=(1, 2, 3))
        return (1.0 - (dist1 + dist2)).mean()


class LightPatchDiscriminator(nn.Module):
    """Compact 4-layer spectral-norm PatchGAN discriminator for stable late-stage anime fine-tuning."""

    def __init__(self, in_ch: int = 3, base: int = 48) -> None:
        super().__init__()
        self.net = nn.Sequential(
            spectral_norm(nn.Conv2d(in_ch, base, 3, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Conv2d(base, base * 2, 3, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Conv2d(base * 2, base * 4, 3, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Conv2d(base * 4, base * 4, 3, stride=1, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Conv2d(base * 4, 1, 3, stride=1, padding=1)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def d_hinge_loss(real_logits: torch.Tensor, fake_logits: torch.Tensor) -> torch.Tensor:
    return 0.5 * (F.relu(1.0 - real_logits).mean() + F.relu(1.0 + fake_logits).mean())


def g_hinge_loss(fake_logits: torch.Tensor) -> torch.Tensor:
    return -fake_logits.mean()
