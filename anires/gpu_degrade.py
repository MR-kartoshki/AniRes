"""GPU-resident batched spatial degradation matching animesr/pairs.py semantics.

Replaces PIL's CPU-bound GaussianBlur + primary resize + secondary resize + banding
+ dihedral flip loop with vectorized CUDA/PyTorch ops executed in bulk on GPU.
Codec roundtrips (libx264/libx265/libsvtav1) remain on CPU workers unless bypassed.
"""

import math

import torch
from torch.nn import functional as F


def _gaussian_kernel_1d(sigma: float, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    # Match Pillow ImageFilter.GaussianBlur radius (~ceil(3*sigma)).
    if sigma <= 0.0:
        return torch.tensor([1.0], device=device, dtype=dtype)
    radius = max(1, int(math.ceil(3.0 * sigma)))
    coords = torch.arange(-radius, radius + 1, device=device, dtype=dtype)
    k = torch.exp(-0.5 * (coords / sigma) ** 2)
    return k / k.sum()


def _apply_grouped_gaussian_blur(x: torch.Tensor, sigmas: torch.Tensor) -> torch.Tensor:
    """Apply per-sample separable Gaussian blur via depthwise grouped conv2d.

    Quantizes active sigmas to 0.05-px bins (in LR-scale*sigma units) so all samples
    in a bin execute in a single vectorized depthwise conv2d without looping per sample.
    """
    out = x.clone()
    active = sigmas > 1e-3
    if not bool(active.any()):
        return out
    bins = torch.round(sigmas[active] * 20.0) / 20.0
    unique_bins = torch.unique(bins)
    active_idx = torch.nonzero(active, as_tuple=False).squeeze(1)
    for bval in unique_bins.tolist():
        if bval <= 0.0:
            continue
        sel = active_idx[bins == bval]
        sub = out[sel]
        k1d = _gaussian_kernel_1d(bval, x.device, x.dtype)
        r = k1d.numel() // 2
        kh = k1d.view(1, 1, 1, -1).expand(3, 1, 1, -1)
        kv = k1d.view(1, 1, -1, 1).expand(3, 1, -1, 1)
        sub = F.pad(sub, (r, r, 0, 0), mode="replicate")
        sub = F.conv2d(sub, kh, groups=3)
        sub = F.pad(sub, (0, 0, r, r), mode="replicate")
        sub = F.conv2d(sub, kv, groups=3)
        out[sel] = sub
    return out


def _lanczos_weight(x: torch.Tensor, a: float = 3.0) -> torch.Tensor:
    ax = x.abs()
    w = torch.sinc(x) * torch.sinc(x / a)
    return torch.where(ax < a, w, torch.zeros_like(w))


def _resize_lanczos(x: torch.Tensor, out_h: int, out_w: int) -> torch.Tensor:
    """Separable Lanczos-3 resize matching PIL.Image.Resampling.LANCZOS."""
    B, C, H, W = x.shape
    device, dtype = x.device, x.dtype

    def make_matrix(in_sz: int, out_sz: int) -> torch.Tensor:
        scale = in_sz / out_sz
        support = 3.0 * max(1.0, scale)
        inv_scale = 1.0 / max(1.0, scale)
        centers = (torch.arange(out_sz, device=device, dtype=dtype) + 0.5) * scale - 0.5
        coords = torch.arange(in_sz, device=device, dtype=dtype)[None, :]
        dist = (coords - centers[:, None]) * inv_scale
        w = _lanczos_weight(dist, a=3.0)
        w = torch.where((coords - centers[:, None]).abs() <= support, w, torch.zeros_like(w))
        return w / w.sum(dim=1, keepdim=True).clamp_min(1e-8)

    wy = make_matrix(H, out_h)  # [out_h, H]
    wx = make_matrix(W, out_w)  # [out_w, W]
    # Apply along W then H via matmul
    tmp = torch.matmul(x, wx.t())          # [B, C, H, out_w]
    out = torch.matmul(wy, tmp)            # [B, C, out_h, out_w]
    return out


def _apply_primary_resize(x: torch.Tensor, lr_h: int, lr_w: int, kernel_ids: torch.Tensor) -> torch.Tensor:
    """kernel_id: 0=BOX(area), 1=BICUBIC(antialias), 2=LANCZOS."""
    B, C, _, _ = x.shape
    out = torch.empty((B, C, lr_h, lr_w), device=x.device, dtype=x.dtype)
    m0 = kernel_ids == 0
    if bool(m0.any()):
        out[m0] = F.interpolate(x[m0], size=(lr_h, lr_w), mode="area")
    m1 = kernel_ids == 1
    if bool(m1.any()):
        out[m1] = F.interpolate(x[m1], size=(lr_h, lr_w), mode="bicubic",
                                align_corners=False, antialias=True)
    m2 = kernel_ids == 2
    if bool(m2.any()):
        out[m2] = _resize_lanczos(x[m2], lr_h, lr_w)
    return out


def gpu_degrade_pre_codec(
    hr_u8_nchw: torch.Tensor,
    scale: int,
    arms: torch.Tensor,
    sigmas: torch.Tensor,
    kernel_ids: torch.Tensor,
    sec_factors: torch.Tensor,
    band_bits: torch.Tensor,
) -> torch.Tensor:
    """Apply blur + primary resize + secondary resize + banding on GPU.

    Args:
        hr_u8_nchw: uint8 tensor [B, 3, H_hr, W_hr] on CUDA (with 16*scale halo).
        scale: 2, 3, or 4.
        arms: int64 [B] in {0, 1, 2, 3}.
        sigmas: float32 [B] blur sigma in HR pixels (0 for arms 0/3).
        kernel_ids: int64 [B] in {0=BOX, 1=BICUBIC, 2=LANCZOS}.
        sec_factors: float32 [B] secondary downscale factor in [0.65, 1.0] (used for arm==2).
        band_bits: int64 [B] bit depth in {5, 6, 7, 8} (used for arm==2).

    Returns:
        uint8 tensor [B, 3, H_lr, W_lr] on CUDA (with 16-px halo intact for codec roundtrip).
    """
    B, _, H_hr, W_hr = hr_u8_nchw.shape
    lr_h, lr_w = H_hr // scale, W_hr // scale
    x = hr_u8_nchw.float()
    x = _apply_grouped_gaussian_blur(x, sigmas)
    lr = _apply_primary_resize(x, lr_h, lr_w, kernel_ids)

    # Secondary resize for severe arm==2 (quantize mid size to group vectorized resizes).
    sev_idx = torch.nonzero(arms == 2, as_tuple=False).squeeze(1)
    if sev_idx.numel() > 0:
        mw = torch.clamp(torch.round(lr_w * sec_factors[sev_idx]).long(), min=2)
        mh = torch.clamp(torch.round(lr_h * sec_factors[sev_idx]).long(), min=2)
        pairs = torch.stack((mh, mw), dim=1)
        unique_pairs = torch.unique(pairs, dim=0)
        for p in unique_pairs.tolist():
            th, tw = int(p[0]), int(p[1])
            if th == lr_h and tw == lr_w:
                continue
            mask = (mh == th) & (mw == tw)
            sel = sev_idx[mask]
            mid = F.interpolate(lr[sel], size=(th, tw), mode="bilinear", align_corners=False)
            lr[sel] = F.interpolate(mid, size=(lr_h, lr_w), mode="bicubic",
                                    align_corners=False, antialias=True)

    lr_u8 = lr.round_().clamp_(0.0, 255.0).to(torch.uint8)

    # Bit-depth banding (integer right/left shift matches pairs.py identically).
    band_mask = (arms == 2) & (band_bits < 8)
    if bool(band_mask.any()):
        shift = (8 - band_bits[band_mask]).view(-1, 1, 1, 1).to(torch.uint8)
        sub = lr_u8[band_mask]
        lr_u8[band_mask] = (sub >> shift) << shift
    return lr_u8


def gpu_crop_and_dihedral(
    lr_u8: torch.Tensor,
    hr_u8: torch.Tensor,
    scale: int,
    margin: int = 16,
    turns: torch.Tensor | None = None,
    flips: torch.Tensor | None = None,
):
    """Strip halo margin and apply per-sample random dihedral augmentation on GPU.

    Supports both NCHW inputs and returns matching NCHW uint8 tensors.
    """
    hrm = margin * scale
    lr = lr_u8[:, :, margin:-margin, margin:-margin]
    hr = hr_u8[:, :, hrm:-hrm, hrm:-hrm]
    B = lr.shape[0]
    if turns is None:
        turns = torch.randint(0, 4, (B,), device=lr.device)
    if flips is None:
        flips = torch.rand(B, device=lr.device) < 0.5

    lr_out = lr.clone()
    hr_out = hr.clone()
    for k in (1, 2, 3):
        m = turns == k
        if bool(m.any()):
            lr_out[m] = torch.rot90(lr_out[m], k, dims=(-2, -1))
            hr_out[m] = torch.rot90(hr_out[m], k, dims=(-2, -1))
    if bool(flips.any()):
        lr_out[flips] = torch.flip(lr_out[flips], dims=(-1,))
        hr_out[flips] = torch.flip(hr_out[flips], dims=(-1,))
    return lr_out, hr_out


def sample_degrade_params(batch: int, scale: int, device: torch.device,
                          generator: torch.Generator | None = None):
    """Draw arm, blur sigma, kernel id, secondary factor, and banding bits on GPU."""
    r = torch.rand(batch, device=device, generator=generator)
    # p = [0.15, 0.45, 0.30, 0.10]
    arms = torch.where(r < 0.15, 0, torch.where(r < 0.60, 1, torch.where(r < 0.90, 2, 3)))
    u = torch.rand(batch, device=device, generator=generator)
    sigmas = torch.where(
        arms == 1, u * 0.8 * scale,
        torch.where(arms == 2, u * 1.2 * scale, torch.zeros_like(u)),
    )
    kernel_ids = torch.randint(0, 3, (batch,), device=device, generator=generator)
    sec_factors = 0.65 + 0.35 * torch.rand(batch, device=device, generator=generator)
    do_band = torch.rand(batch, device=device, generator=generator) < 0.35
    bits_rand = torch.randint(5, 8, (batch,), device=device, generator=generator)
    band_bits = torch.where((arms == 2) & do_band, bits_rand, torch.full_like(bits_rand, 8))
    return arms, sigmas, kernel_ids, sec_factors, band_bits
