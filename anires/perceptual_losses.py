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


class LocalGrainLoss(nn.Module):
    """Coherence-weighted local grain loss with asymmetric clean-flat penalty and shift-invariant deblocking."""

    def __init__(self, kernel: int = 8, clean_penalty: float = 4.0, deblock_weight: float = 0.5) -> None:
        super().__init__()
        self.kernel = kernel
        self.clean_penalty = clean_penalty
        self.deblock_weight = deblock_weight

    def forward(self, pred_01: torch.Tensor, target_01: torch.Tensor) -> torch.Tensor:
        p = pred_01.float()
        t = target_01.float()
        py = 0.2126 * p[:, 0:1] + 0.7152 * p[:, 1:2] + 0.0722 * p[:, 2:3]
        ty = 0.2126 * t[:, 0:1] + 0.7152 * t[:, 1:2] + 0.0722 * t[:, 2:3]
        k = self.kernel
        mp = F.avg_pool2d(py, k, stride=k)
        mt = F.avg_pool2d(ty, k, stride=k)
        vp = (F.avg_pool2d(py * py, k, stride=k) - mp * mp).clamp_min(1e-8)
        vt = (F.avg_pool2d(ty * ty, k, stride=k) - mt * mt).clamp_min(1e-8)
        sp = torch.sqrt(vp)
        st = torch.sqrt(vt)
        # Structure-tensor coherence distinguishes isotropic film grain (C~0) from fine linework/ringing (C~1).
        ty_pad = F.pad(ty, (1, 1, 1, 1), mode="replicate")
        st_gx = ty_pad[..., 1:-1, 2:] - ty_pad[..., 1:-1, :-2]
        st_gy = ty_pad[..., 2:, 1:-1] - ty_pad[..., :-2, 1:-1]
        jxx = F.avg_pool2d(st_gx * st_gx, k, stride=k)
        jyy = F.avg_pool2d(st_gy * st_gy, k, stride=k)
        jxy = F.avg_pool2d(st_gx * st_gy, k, stride=k)
        coherence = torch.sqrt(((jxx - jyy).square() + 4.0 * jxy.square()).clamp_min(1e-12)) / (
            jxx + jyy + 1e-6
        )
        grain_mask = ((st > 0.006) & (st < 0.06)).float() * (1.0 - coherence.clamp(0.0, 1.0))
        grain_term = ((sp - st).abs() * grain_mask).mean()
        clean_mask = (st < 0.004).float()
        clean_term = self.clean_penalty * (F.relu(sp - st) * clean_mask).mean()
        deblock_term = p.new_tensor(0.0)
        if self.deblock_weight > 0.0 and py.shape[-1] > 1 and py.shape[-2] > 1:
            cm_px = F.interpolate(clean_mask, size=py.shape[-2:], mode="nearest")
            gx_p = (py[..., :, 1:] - py[..., :, :-1]).abs()
            gx_t = (ty[..., :, 1:] - ty[..., :, :-1]).abs()
            gy_p = (py[..., 1:, :] - py[..., :-1, :]).abs()
            gy_t = (ty[..., 1:, :] - ty[..., :-1, :]).abs()
            cm_x = cm_px[..., :, 1:] * cm_px[..., :, :-1]
            cm_y = cm_px[..., 1:, :] * cm_px[..., :-1, :]
            ex = (F.relu(gx_p - gx_t) * cm_x).mean()
            ey = (F.relu(gy_p - gy_t) * cm_y).mean()
            s2_term = p.new_tensor(0.0)
            if py.shape[-1] > 2 and py.shape[-2] > 2:
                gx2_p = (py[..., :, 2:] - py[..., :, :-2]).abs()
                gx2_t = (ty[..., :, 2:] - ty[..., :, :-2]).abs()
                gy2_p = (py[..., 2:, :] - py[..., :-2, :]).abs()
                gy2_t = (ty[..., 2:, :] - ty[..., :-2, :]).abs()
                cm_x2 = cm_px[..., :, 2:] * cm_px[..., :, :-2]
                cm_y2 = cm_px[..., 2:, :] * cm_px[..., :-2, :]
                s2_term = 0.5 * ((F.relu(gx2_p - gx2_t) * cm_x2).mean() + (F.relu(gy2_p - gy2_t) * cm_y2).mean())
            deblock_term = self.deblock_weight * (0.35 * (ex + ey) + 0.30 * s2_term)
        return grain_term + clean_term + deblock_term


class DarkRegionLoss(nn.Module):
    """Shadow-weighted L1 + gradient loss targeting crushed dark regions without shifting global brightness/chroma."""

    def __init__(self, boost: float = 1.5, grad_weight: float = 0.5) -> None:
        super().__init__()
        self.boost = boost
        self.grad_weight = grad_weight

    def forward(self, pred_01: torch.Tensor, target_01: torch.Tensor) -> torch.Tensor:
        p = pred_01.float()
        t = target_01.float()
        ty = 0.2126 * t[:, 0:1] + 0.7152 * t[:, 1:2] + 0.0722 * t[:, 2:3]
        w = 1.0 + self.boost * (1.0 - ty.clamp(0.0, 1.0)).square()
        l1 = ((p - t).abs() * w).mean()
        if self.grad_weight <= 0.0:
            return l1
        py = 0.2126 * p[:, 0:1] + 0.7152 * p[:, 1:2] + 0.0722 * p[:, 2:3]
        wx = w[..., :, 1:]
        wy = w[..., 1:, :]
        gx = ((py[..., :, 1:] - py[..., :, :-1]) - (ty[..., :, 1:] - ty[..., :, :-1])).abs() * wx
        gy = ((py[..., 1:, :] - py[..., :-1, :]) - (ty[..., 1:, :] - ty[..., :-1, :])).abs() * wy
        return l1 + self.grad_weight * 0.5 * (gx.mean() + gy.mean())


class MultiBandFrequencyLoss(nn.Module):
    """GT-anchored radial FFT loss splitting mid-band structure from texture-masked high-band detail."""

    def __init__(self, kernel: int = 8) -> None:
        super().__init__()
        self.kernel = kernel
        self._mask_cache: dict[tuple[int, int, str], tuple[torch.Tensor, torch.Tensor]] = {}

    def _bands(self, h: int, w: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        key = (h, w, str(device))
        cached = self._mask_cache.get(key)
        if cached is not None:
            return cached
        fy = torch.fft.fftfreq(h, device=device, dtype=torch.float32)[:, None] / 0.5
        fx = torch.fft.rfftfreq(w, device=device, dtype=torch.float32)[None, :] / 0.5
        r = torch.sqrt(fy * fy + fx * fx)
        mid = ((r >= 0.12) & (r < 0.40)).float()[None, None]
        high = ((r >= 0.40) & (r <= 0.85)).float()[None, None]
        self._mask_cache[key] = (mid, high)
        return mid, high

    @staticmethod
    def _log_amp(x: torch.Tensor) -> torch.Tensor:
        f = torch.fft.rfft2(x, norm="ortho")
        return torch.log1p(torch.sqrt(f.real.square() + f.imag.square() + 1e-8))

    def forward(self, pred_01: torch.Tensor, target_01: torch.Tensor) -> torch.Tensor:
        p = pred_01.float()
        t = target_01.float()
        _, _, h, w = p.shape
        mid_mask, high_mask = self._bands(h, w, p.device)
        diff_full = (self._log_amp(p) - self._log_amp(t)).abs()
        mid_l1 = (diff_full * mid_mask).sum() / mid_mask.sum().clamp_min(1.0) / (p.shape[0] * p.shape[1])

        ty = 0.2126 * t[:, 0:1] + 0.7152 * t[:, 1:2] + 0.0722 * t[:, 2:3]
        k = self.kernel
        mt = F.avg_pool2d(ty, k, stride=k)
        vt = (F.avg_pool2d(ty * ty, k, stride=k) - mt * mt).clamp_min(1e-8)
        st = torch.sqrt(vt)
        tex_mask = ((st > 0.006) & (st < 0.06)).float()
        tex_px = F.interpolate(tex_mask, size=(h, w), mode="nearest")
        diff_tex = (self._log_amp(p * tex_px) - self._log_amp(t * tex_px)).abs()
        high_l1 = (diff_tex * high_mask).sum() / high_mask.sum().clamp_min(1.0) / (p.shape[0] * p.shape[1])
        return 0.5 * mid_l1 + 0.5 * high_l1


class WaveletDetailLoss(nn.Module):
    """1-level 2D Haar DWT loss: full LH/HL linework, texture-masked HH, asymmetric clean-flat HH penalty."""

    def __init__(self, kernel: int = 8, clean_penalty: float = 4.0) -> None:
        super().__init__()
        self.kernel = kernel
        self.clean_penalty = clean_penalty
        ll = torch.tensor([[0.5, 0.5], [0.5, 0.5]])
        lh = torch.tensor([[-0.5, -0.5], [0.5, 0.5]])
        hl = torch.tensor([[-0.5, 0.5], [-0.5, 0.5]])
        hh = torch.tensor([[0.5, -0.5], [-0.5, 0.5]])
        filters = torch.stack([ll, lh, hl, hh], dim=0).unsqueeze(1)  # (4,1,2,2)
        self.register_buffer("haar", filters)

    def _dwt_y(self, y: torch.Tensor) -> torch.Tensor:
        h, w = y.shape[-2], y.shape[-1]
        y = y[..., : (h // 2) * 2, : (w // 2) * 2]
        return F.conv2d(y, self.haar.to(device=y.device, dtype=y.dtype), stride=2)

    def forward(self, pred_01: torch.Tensor, target_01: torch.Tensor) -> torch.Tensor:
        p = pred_01.float()
        t = target_01.float()
        py = 0.2126 * p[:, 0:1] + 0.7152 * p[:, 1:2] + 0.0722 * p[:, 2:3]
        ty = 0.2126 * t[:, 0:1] + 0.7152 * t[:, 1:2] + 0.0722 * t[:, 2:3]
        wp = self._dwt_y(py)
        wt = self._dwt_y(ty)
        # Directional detail bands (LH, HL) across full crop
        dir_l1 = 0.5 * ((wp[:, 1:2] - wt[:, 1:2]).abs().mean() + (wp[:, 2:3] - wt[:, 2:3]).abs().mean())
        # Diagonal high-frequency band (HH) gated by target 8x8 local std at half-res (4x4)
        k2 = max(2, self.kernel // 2)
        ty_d = ty[..., : (ty.shape[-2] // 2) * 2, : (ty.shape[-1] // 2) * 2]
        ll_t = wt[:, 0:1] * 0.5
        mt = F.avg_pool2d(ll_t, k2, stride=k2)
        vt = (F.avg_pool2d(ll_t * ll_t, k2, stride=k2) - mt * mt).clamp_min(1e-8)
        st = torch.sqrt(vt)
        tex_m = F.interpolate(((st > 0.006) & (st < 0.06)).float(), size=wp.shape[-2:], mode="nearest")
        cln_m = F.interpolate((st < 0.004).float(), size=wp.shape[-2:], mode="nearest")
        hh_p, hh_t = wp[:, 3:4], wt[:, 3:4]
        hh_tex = ((hh_p - hh_t).abs() * tex_m).mean()
        hh_cln = self.clean_penalty * (F.relu(hh_p.abs() - hh_t.abs()) * cln_m).mean()
        return dir_l1 + hh_tex + hh_cln
