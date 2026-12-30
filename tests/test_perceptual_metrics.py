"""Unit tests for pure-PyTorch official-weight LPIPS and DISTS metrics."""

from __future__ import annotations

import torch
from torch.nn import functional as F

from anires.perceptual_metrics import PerceptualEvaluator


def test_perceptual_metrics_identity_and_monotonicity() -> None:
    torch.manual_seed(0)
    ev = PerceptualEvaluator(torch.device("cpu"))
    # Structured image with edges + textures
    yy, xx = torch.meshgrid(torch.linspace(0, 1, 128), torch.linspace(0, 1, 128), indexing="ij")
    img = torch.stack([
        ((xx * 8).sin() * 0.5 + 0.5),
        ((yy * 12).cos() * 0.5 + 0.5),
        ((xx + yy) * 6).sin() * 0.5 + 0.5,
    ], dim=0)[None]
    img = (img + 0.05 * torch.randn_like(img)).clamp(0.0, 1.0)

    s_same = ev.score(img, img)
    for k, v in s_same.items():
        assert abs(v) < 1e-4, f"{k} identity should be ~0, got {v}"

    b1 = F.avg_pool2d(F.pad(img, (1, 1, 1, 1), mode="reflect"), 3, stride=1)
    b2 = F.avg_pool2d(F.pad(img, (3, 3, 3, 3), mode="reflect"), 7, stride=1)
    s_b1 = ev.score(b1, img)
    s_b2 = ev.score(b2, img)
    for k in ("lpips_vgg", "lpips_alex", "dists"):
        assert s_same[k] < s_b1[k] < s_b2[k], f"{k} blur not monotonic: {s_same[k]} vs {s_b1[k]} vs {s_b2[k]}"

    n1 = (img + 0.03 * torch.randn_like(img)).clamp(0.0, 1.0)
    n2 = (img + 0.12 * torch.randn_like(img)).clamp(0.0, 1.0)
    s_n1 = ev.score(n1, img)
    s_n2 = ev.score(n2, img)
    for k in ("lpips_vgg", "lpips_alex", "dists"):
        assert s_same[k] < s_n1[k] < s_n2[k], f"{k} noise not monotonic: {s_same[k]} vs {s_n1[k]} vs {s_n2[k]}"
