"""Controlled distortion validation for v2.1 grain, clean-flat, and multi-period blockiness metrics."""

from __future__ import annotations

import numpy as np
import torch
from torch.nn import functional as F

from anires.perceptual_losses import LocalGrainLoss
from scripts.eval_v21_fresh import _grain_and_artifact_metrics


def _make_reference(size: int = 256, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = np.full((size, size, 3), 0.45, dtype=np.float32)
    # Top-right: genuine isotropic grain patch (std inside 0.006..0.06 band)
    grain = rng.normal(0.0, 0.025, size=(112, 112, 1)).astype(np.float32)
    img[16:128, 128:240, :] = np.clip(0.45 + grain, 0.0, 1.0)
    # Bottom-left: sharp vertical edge surrounded by clean flat regions
    img[128:240, 16:72, :] = 0.15
    img[128:240, 72:128, :] = 0.85
    return img


def _to_u8(x: np.ndarray) -> np.ndarray:
    return np.clip(np.round(x * 255.0), 0, 255).astype(np.uint8)


def _to_t(x: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(x).permute(2, 0, 1)[None].float()


def _gaussian_smooth(img: np.ndarray, sigma: float = 1.6) -> np.ndarray:
    r = int(np.ceil(3.0 * sigma))
    coords = torch.arange(-r, r + 1, dtype=torch.float32)
    k1 = torch.exp(-(coords * coords) / (2.0 * sigma * sigma))
    k1 = k1 / k1.sum()
    k2 = (k1[:, None] * k1[None, :]).view(1, 1, 2 * r + 1, 2 * r + 1).repeat(3, 1, 1, 1)
    t = _to_t(img)
    out = F.conv2d(F.pad(t, (r, r, r, r), mode="reflect"), k2, groups=3)
    return out[0].permute(1, 2, 0).numpy()


def _add_noise(img: np.ndarray, std: float = 0.02, seed: int = 99) -> np.ndarray:
    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, std, size=(img.shape[0], img.shape[1], 1)).astype(np.float32)
    return np.clip(img + noise, 0.0, 1.0)


def _apply_blocking(img: np.ndarray, block: int = 16, shift: int = 0) -> np.ndarray:
    out = img.copy()
    h, w, _ = out.shape
    for y0 in range(-shift, h, block):
        y1 = min(h, y0 + block)
        ys = max(0, y0)
        if y1 <= ys:
            continue
        for x0 in range(-shift, w, block):
            x1 = min(w, x0 + block)
            xs = max(0, x0)
            if x1 <= xs:
                continue
            # Slight deterministic block DC offset mimicking coarse quantization blocking
            bi = (y0 // block) * 7 + (x0 // block) * 13
            delta = 0.04 if (bi % 2 == 0) else -0.04
            out[ys:y1, xs:x1, :] = np.clip(out[ys:y1, xs:x1, :] + delta, 0.0, 1.0)
    return out


def _add_ringing(img: np.ndarray) -> np.ndarray:
    out = img.copy()
    xs = np.arange(16, 128, dtype=np.float32)
    d = xs - 72.0
    osc = 0.08 * np.exp(-np.abs(d) / 14.0) * np.sin(d * 1.1)
    # Apply oscillatory overshoot across the flat bands flanking the sharp edge
    mask = np.abs(d) > 2.0
    out[128:240, 16:128, :] = np.clip(
        out[128:240, 16:128, :] + (osc * mask)[None, :, None],
        0.0,
        1.0,
    )
    return out


def _eval_one(ref: np.ndarray, dist: np.ndarray, loss_fn: LocalGrainLoss) -> tuple[dict[str, float], float]:
    m = _grain_and_artifact_metrics([_to_u8(dist)], [_to_u8(ref)], border=16, scale=2)
    lv = float(loss_fn(_to_t(dist), _to_t(ref)).item())
    return m, lv


def test_v21_metrics_controlled_distortions() -> None:
    ref = _make_reference()
    loss_fn = LocalGrainLoss()

    m_ref, l_ref = _eval_one(ref, ref, loss_fn)
    m_blur, l_blur = _eval_one(ref, _gaussian_smooth(ref), loss_fn)
    m_noise, l_noise = _eval_one(ref, _add_noise(ref), loss_fn)
    m_blk, l_blk = _eval_one(ref, _apply_blocking(ref, block=16, shift=0), loss_fn)
    m_blk_s, l_blk_s = _eval_one(ref, _apply_blocking(ref, block=16, shift=3), loss_fn)
    m_ring, l_ring = _eval_one(ref, _add_ringing(ref), loss_fn)

    print("\n--- v2.1 Controlled Distortion Suite (CPU) ---")
    for name, m, lv in [
        ("reference", m_ref, l_ref),
        ("gaussian_smooth", m_blur, l_blur),
        ("added_noise", m_noise, l_noise),
        ("block_16px", m_blk, l_blk),
        ("block_16px_shift3", m_blk_s, l_blk_s),
        ("edge_ringing", m_ring, l_ring),
    ]:
        print(
            f"{name:18s} | grain_ratio={m['grain_ratio']:.4f} "
            f"clean_flat={m['clean_flat_noise']:.6f} "
            f"multi_blk={m['multi_block_err']:.6f} "
            f"loss={lv:.6f}"
        )

    # 1. Unmodified reference -> minimal artifact penalties
    assert abs(m_ref["grain_ratio"] - 1.0) < 1e-3
    assert m_ref["multi_block_err"] == 0.0
    assert m_ref["clean_flat_noise"] < 3e-4  # float32 E[x^2]-E[x]^2 floor + clamp_min(1e-8)
    assert l_ref < 1e-4

    # 2. Gaussian smoothing -> reduced grain retention
    assert m_blur["grain_ratio"] < m_ref["grain_ratio"]

    # 3. Added random noise -> increased clean-flat penalty
    assert m_noise["clean_flat_noise"] > m_ref["clean_flat_noise"]
    assert l_noise > l_ref

    # 4. Blocking -> increased blockiness
    assert m_blk["multi_block_err"] > m_ref["multi_block_err"]

    # 5. Shifted block boundaries -> similar blockiness penalty (within 15% relative tolerance)
    rel_diff = abs(m_blk_s["multi_block_err"] - m_blk["multi_block_err"]) / max(m_blk["multi_block_err"], 1e-8)
    assert rel_diff <= 0.15, f"shifted blockiness differed by {rel_diff:.2%}"

    # 6. Edge ringing -> increased gradient excess in loss and multi_block_err
    assert l_ring > l_ref
    assert m_ring["multi_block_err"] > m_ref["multi_block_err"]
