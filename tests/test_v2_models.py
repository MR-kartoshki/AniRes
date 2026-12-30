"""Unit tests for AniRes v2 candidate architectures, folding parity, gradients, and cost model."""

from __future__ import annotations

import pytest
import torch
from torch.nn import functional as F

from anires.v2_models import (
    CANDIDATE_SPECS,
    RepConvV2,
    build_v2_model,
    count_flops_and_params,
    receptive_field_lr,
)


def _rand_input(model, h: int, w: int):
    torch.manual_seed(123)
    if getattr(model, "native_yuv", False):
        return (torch.rand(1, 1, h, w), torch.rand(1, 2, h // 2, w // 2))
    return torch.rand(1, 3, h, w)


@pytest.mark.parametrize("arch", sorted(CANDIDATE_SPECS))
def test_shapes_and_zero_init(arch: str) -> None:
    model = build_v2_model(arch, scales=(2, 3, 4)).eval()
    for scale in (2, 3, 4):
        x = _rand_input(model, 64, 64)
        with torch.inference_mode():
            out = model(x, scale=scale)
        if getattr(model, "native_yuv", False):
            y_out, uv_out = out
            assert y_out.shape == (1, 1, 64 * scale, 64 * scale)
            assert uv_out.shape == (1, 2, 32 * scale, 32 * scale)
            # Zero residual init -> equals aligned bicubic skip
            assert (y_out - F.interpolate(x[0], scale_factor=scale, mode="bicubic", align_corners=False)).abs().max().item() < 1e-6
        else:
            assert out.shape == (1, 3, 64 * scale, 64 * scale)
            if arch != "V1-R":
                if getattr(model, "learned_skip", False):
                    ref = F.interpolate(x, scale_factor=scale, mode="nearest")
                else:
                    ref = F.interpolate(x, scale_factor=scale, mode="bicubic", align_corners=False)
                assert (out - ref).abs().max().item() < 1e-6


@pytest.mark.parametrize("arch", [a for a in sorted(CANDIDATE_SPECS) if not CANDIDATE_SPECS[a].get("native_yuv")])
def test_odd_input_dimensions(arch: str) -> None:
    model = build_v2_model(arch, scales=(2, 3)).eval()
    x = torch.rand(1, 3, 65, 67)
    with torch.inference_mode():
        y2 = model(x, scale=2)
        y3 = model(x, scale=3)
    assert y2.shape == (1, 3, 130, 134)
    assert y3.shape == (1, 3, 195, 201)


@pytest.mark.parametrize("in_ch,out_ch,edge_rep", [(32, 32, False), (32, 32, True), (48, 32, True), (32, 48, True)])
def test_repconv_fold_and_grad_parity(in_ch: int, out_ch: int, edge_rep: bool) -> None:
    torch.manual_seed(7)
    x = torch.rand(2, in_ch, 16, 16, requires_grad=True)
    m_diff = RepConvV2(in_ch, out_ch, edge_rep=edge_rep, diff_rep=True)
    # Perturb all branches away from zero so every path contributes
    with torch.no_grad():
        m_diff.dense.weight.normal_(0, 0.05)
        m_diff.point.weight.normal_(0, 0.05)
        if m_diff.edge_scale is not None:
            m_diff.edge_scale.normal_(0, 0.05)
    m_unfold = RepConvV2(in_ch, out_ch, edge_rep=edge_rep, diff_rep=False)
    m_unfold.load_state_dict(m_diff.state_dict())

    y1 = m_diff(x)
    x2 = x.detach().clone().requires_grad_(True)
    y2 = m_unfold(x2)
    assert (y1 - y2).abs().max().item() < 1e-5

    w_target = torch.randn_like(y1)
    (y1 * w_target).sum().backward()
    (y2 * w_target).sum().backward()

    for (n1, p1), (n2, p2) in zip(m_diff.named_parameters(), m_unfold.named_parameters()):
        assert n1 == n2
        assert p1.grad is not None and p2.grad is not None
        assert (p1.grad - p2.grad).abs().max().item() < 1e-4, f"grad mismatch on {n1}"
    assert (x.grad - x2.grad).abs().max().item() < 1e-4

    # Check folded Conv2d equivalence
    folded = m_diff.fold().eval()
    with torch.inference_mode():
        yf = folded(x.detach())
    assert (yf - y1.detach()).abs().max().item() < 1e-5


@pytest.mark.parametrize("arch", ["V1-R", "PU48-5", "B48/32-5", "H16/48-5", "P48/32-5", "PU4-64", "DR-PU4-64/16", "WSR-Exp48/64", "WSR-Exp64/96-Near", "PU64-6", "DR-Exp64/96-16", "WSR-Exp96/128", "YB48/32-5"])
def test_full_model_fold_parity_with_edgerep(arch: str) -> None:
    torch.manual_seed(11)
    model = build_v2_model(arch, scales=(2,), edge_rep=(arch != "V1-R")).eval()
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "weight" in name or "edge_scale" in name:
                p.add_(torch.randn_like(p) * 0.02)
    folded = model.folded().eval()
    x = _rand_input(model, 32, 32)
    with torch.inference_mode():
        y1 = model(x, scale=2)
        y2 = folded(x, scale=2)
    if isinstance(y1, tuple):
        assert (y1[0] - y2[0]).abs().max().item() < 1e-4
        assert (y1[1] - y2[1]).abs().max().item() < 1e-4
    else:
        assert (y1 - y2).abs().max().item() < 1e-4


def test_cost_model_matches_spec_v1_and_candidates() -> None:
    v1 = build_v2_model("V1-R", scales=(2,))
    stats = count_flops_and_params(v1, 1080, 1920, scale=2)
    # Spec section 2.2: 148,484 folded params, 612.91 GFLOP/frame, 3.981 GB body traffic, RF 35
    assert stats["folded_params"] == 148484
    assert abs(stats["gflops"] - 612.91) < 0.05
    assert abs(stats["body_traffic_gb"] - 3.981) < 0.01
    assert stats["rf_lr"] == 35

    yb = build_v2_model("YB48/32-5", scales=(2,))
    yb_stats = count_flops_and_params(yb, 1080, 1920, scale=2)
    assert yb_stats["folded_params"] == 209672
    assert abs(yb_stats["gflops"] - 216.48) < 0.1
    assert receptive_field_lr(yb)[0] == 70
