"""Private local external dataset loaders & evaluators for CelAnime V1, Berserk, SL, AMN, 4xDBZ, and Slayers-EXE1."""

from __future__ import annotations

import json
from pathlib import Path
import queue
import threading

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from .train_v2 import _degrade_val_frame, _rgb_to_y, _y_ssim


def _match_pairs_in_dirs(lr_dir: Path, hr_dir: Path) -> list[tuple[Path, Path]]:
    if not lr_dir.exists() or not hr_dir.exists():
        raise FileNotFoundError(f"Missing paired dirs: {lr_dir} / {hr_dir}")
    hr_names = {p.name for p in hr_dir.glob("*.png")}
    pairs = [(lr_dir / p.name, hr_dir / p.name) for p in sorted(lr_dir.glob("*.png")) if p.name in hr_names]
    if not pairs:
        raise RuntimeError(f"No matched LR/HR PNG pairs in {lr_dir} and {hr_dir}")
    return pairs


def paired_tile_keys(root: Path, split: str = "train") -> list[tuple[Path, Path]]:
    if (root / split / "lr").exists():
        return _match_pairs_in_dirs(root / split / "lr", root / split / "hr")
    # Support flat {LR,HR} or {lr,hr} roots (e.g. Berserk, SLdataset, AMNdataset)
    lr_dir = root / "LR" if (root / "LR").exists() else root / "lr"
    hr_dir = root / "HR" if (root / "HR").exists() else root / "hr"
    return _match_pairs_in_dirs(lr_dir, hr_dir)


def default_2x_sources(ext_root: Path) -> list[dict]:
    """Curated multi-source 2x real-paired mix (Berserk last 200 frames reserved for val)."""
    return [
        {"name": "celanime-v1", "path": ext_root / "celanime-v1", "split": "train", "weight": 0.50, "slice": None},
        {"name": "berserk", "path": ext_root / "berserk-paired" / "Berserk", "split": "flat", "weight": 0.25, "slice": (0, -200)},
        {"name": "sl-dataset", "path": ext_root / "sl-dataset" / "SLdataset", "split": "flat", "weight": 0.18, "slice": None},
        {"name": "amn-dataset", "path": ext_root / "amn-dataset", "split": "flat", "weight": 0.07, "slice": None},
    ]


def _sample_paired_crops(
    lp: Path, hp: Path, crop: int, scale: int, rng: np.random.Generator, max_crops: int = 8
) -> list[tuple[np.ndarray, np.ndarray]]:
    try:
        with Image.open(lp) as il, Image.open(hp) as ih:
            lr_arr = np.asarray(il.convert("RGB"), dtype=np.uint8)
            hr_arr = np.asarray(ih.convert("RGB"), dtype=np.uint8)
    except Exception:
        return []
    lh, lw = lr_arr.shape[:2]
    if lh < crop or lw < crop or hr_arr.shape[0] < lh * scale or hr_arr.shape[1] < lw * scale:
        return []
    # Amortize full-frame PNG decode cost across multiple random crops
    n_crops = max_crops if min(lh, lw) >= crop * 2 else 1
    out: list[tuple[np.ndarray, np.ndarray]] = []
    for _ in range(n_crops):
        y = int(rng.integers(0, lh - crop + 1))
        x = int(rng.integers(0, lw - crop + 1))
        lc = lr_arr[y : y + crop, x : x + crop]
        hc = hr_arr[y * scale : (y + crop) * scale, x * scale : (x + crop) * scale]
        turns = int(rng.integers(0, 4))
        flip = bool(rng.random() < 0.5)
        if turns:
            lc = np.rot90(lc, turns)
            hc = np.rot90(hc, turns)
        if flip:
            lc = lc[:, ::-1]
            hc = hc[:, ::-1]
        out.append((np.ascontiguousarray(lc), np.ascontiguousarray(hc)))
    return out


def _prefetched_paired_iter(
    loaded: list[tuple[str, list[tuple[Path, Path]], float]],
    crop: int,
    batch: int,
    seed: int,
    scale: int,
    workers: int = 4,
    crops_per_image: int = 8,
    prefetch: int = 8,
):
    weights = np.array([w for _, _, w in loaded], dtype=np.float64)
    weights /= weights.sum()
    q: queue.Queue = queue.Queue(maxsize=prefetch)
    stop = threading.Event()
    pool_lock = threading.Lock()
    crop_pool: list[tuple[np.ndarray, np.ndarray]] = []
    target_pool = max(batch * 4, crops_per_image * 16)

    def worker_fn(wid: int) -> None:
        wrng = np.random.default_rng(seed + 1009 * (wid + 1))
        while not stop.is_set():
            s_idx = int(wrng.choice(len(loaded), p=weights))
            _, pairs, _ = loaded[s_idx]
            lp, hp = pairs[int(wrng.integers(0, len(pairs)))]
            crops = _sample_paired_crops(lp, hp, crop, scale, wrng, max_crops=crops_per_image)
            if not crops:
                continue
            with pool_lock:
                crop_pool.extend(crops)
                # Trim if producers run far ahead
                if len(crop_pool) > target_pool * 2:
                    del crop_pool[: len(crop_pool) - target_pool * 2]
            if len(crop_pool) >= target_pool:
                # Let batcher drain the pool before over-producing
                while not stop.is_set() and len(crop_pool) >= target_pool:
                    threading.Event().wait(0.005)

    def batcher_fn() -> None:
        brng = np.random.default_rng(seed + 7919)
        while not stop.is_set():
            with pool_lock:
                if len(crop_pool) < batch * 2:
                    ready = None
                else:
                    idxs = brng.choice(len(crop_pool), size=batch, replace=False)
                    idx_set = set(idxs.tolist())
                    ready = [crop_pool[i] for i in idxs]
                    crop_pool[:] = [item for i, item in enumerate(crop_pool) if i not in idx_set]
            if ready is None:
                threading.Event().wait(0.005)
                continue
            lr_t = torch.from_numpy(np.stack([c[0] for c in ready])).permute(0, 3, 1, 2)
            hr_t = torch.from_numpy(np.stack([c[1] for c in ready])).permute(0, 3, 1, 2)
            while not stop.is_set():
                try:
                    q.put((lr_t, hr_t), timeout=0.1)
                    break
                except queue.Full:
                    continue

    threads = [threading.Thread(target=worker_fn, args=(i,), daemon=True) for i in range(workers)]
    threads.append(threading.Thread(target=batcher_fn, daemon=True))
    for t in threads:
        t.start()
    try:
        while True:
            yield q.get()
    finally:
        stop.set()
        for t in threads:
            try:
                t.join(timeout=1.0)
            except Exception:
                pass


def paired_sources_batch_iter(
    sources: list[dict],
    crop: int,
    batch: int,
    seed: int = 86,
    scale: int = 2,
    workers: int = 6,
    crops_per_image: int = 16,
    prefetch: int = 8,
):
    """Weighted multi-source real-paired batch iterator with threaded prefetch & multi-crop reuse."""
    loaded: list[tuple[str, list[tuple[Path, Path]], float]] = []
    for src in sources:
        split = src.get("split", "train")
        pairs = paired_tile_keys(Path(src["path"]), split="train" if split == "flat" else split)
        sl = src.get("slice")
        if sl is not None:
            pairs = pairs[sl[0] : sl[1]]
        if not pairs:
            raise RuntimeError(f"Source {src.get('name', src['path'])} yielded 0 pairs")
        loaded.append((src.get("name", str(src["path"])), pairs, float(src.get("weight", 1.0))))
    yield from _prefetched_paired_iter(
        loaded, crop, batch, seed, scale, workers=workers, crops_per_image=crops_per_image, prefetch=prefetch
    )


def _degrade_pair_tensor_fast(hr_chw: torch.Tensor, scale: int, rng: np.random.Generator) -> torch.Tensor:
    """Fast GPU-friendly bicubic downsample + light synthetic H.264-like noise/quantization for temporal pairs."""
    lr = F.interpolate(hr_chw, scale_factor=1.0 / scale, mode="bicubic", align_corners=False, antialias=True).clamp_(0.0, 1.0)
    # Match training distribution variance lightly without blocking on ffmpeg subprocesses per step
    sigma = float(rng.uniform(0.0, 0.012))
    if sigma > 0.0:
        lr = (lr + torch.randn_like(lr) * sigma).clamp_(0.0, 1.0)
    return lr


def _prefetched_tuple_iter(
    sample_fn,
    batch: int,
    seed: int,
    workers: int = 2,
    prefetch: int = 8,
    crops_per_decode: int = 4,
):
    q: queue.Queue = queue.Queue(maxsize=prefetch)
    stop = threading.Event()
    pool_lock = threading.Lock()
    pool: list[tuple[np.ndarray, ...]] = []
    target_pool = max(batch * 3, crops_per_decode * 8)

    def worker_fn(wid: int) -> None:
        wrng = np.random.default_rng(seed + 1009 * (wid + 1))
        while not stop.is_set():
            items = sample_fn(wrng, crops_per_decode)
            if not items:
                continue
            with pool_lock:
                pool.extend(items)
                if len(pool) > target_pool * 2:
                    del pool[: len(pool) - target_pool * 2]
            if len(pool) >= target_pool:
                while not stop.is_set() and len(pool) >= target_pool:
                    threading.Event().wait(0.005)

    def batcher_fn() -> None:
        brng = np.random.default_rng(seed + 7919)
        while not stop.is_set():
            with pool_lock:
                if len(pool) < batch:
                    ready = None
                else:
                    idxs = brng.choice(len(pool), size=batch, replace=False)
                    idx_set = set(idxs.tolist())
                    ready = [pool[i] for i in idxs]
                    pool[:] = [item for i, item in enumerate(pool) if i not in idx_set]
            if ready is None:
                threading.Event().wait(0.005)
                continue
            n_parts = len(ready[0])
            tensors = tuple(
                torch.from_numpy(np.stack([item[k] for item in ready])).permute(0, 3, 1, 2)
                for k in range(n_parts)
            )
            while not stop.is_set():
                try:
                    q.put(tensors, timeout=0.1)
                    break
                except queue.Full:
                    continue

    threads = [threading.Thread(target=worker_fn, args=(i,), daemon=True) for i in range(workers)]
    threads.append(threading.Thread(target=batcher_fn, daemon=True))
    for t in threads:
        t.start()
    try:
        while True:
            yield q.get()
    finally:
        stop.set()
        for t in threads:
            try:
                t.join(timeout=1.0)
            except Exception:
                pass


def sequence_temporal_batch_iter(
    manifest_path: Path,
    corpus_root: Path,
    crop: int,
    batch: int,
    seed: int = 86,
    scale: int = 2,
    workers: int = 2,
    prefetch: int = 8,
    crops_per_decode: int = 4,
):
    """Yield aligned adjacent HR frame pairs (hr_t, hr_t1) with threaded prefetch & multi-crop reuse."""
    rows = [json.loads(line) for line in manifest_path.read_text().splitlines() if line.strip()]
    seqs = [r["files"] for r in rows if len(r.get("files", [])) >= 2]
    if not seqs:
        raise RuntimeError(f"No multi-frame sequences in {manifest_path}")
    crop_hr = crop * scale

    def sample_fn(rng: np.random.Generator, k: int) -> list[tuple[np.ndarray, np.ndarray]]:
        files = seqs[int(rng.integers(0, len(seqs)))]
        i0 = int(rng.integers(0, len(files) - 1))
        p0, p1 = corpus_root / files[i0], corpus_root / files[i0 + 1]
        if not (p0.exists() and p1.exists()):
            return []
        try:
            with Image.open(p0) as im0, Image.open(p1) as im1:
                a0 = np.asarray(im0.convert("RGB"), dtype=np.uint8)
                a1 = np.asarray(im1.convert("RGB"), dtype=np.uint8)
        except Exception:
            return []
        if a0.shape != a1.shape or a0.shape[0] < crop_hr or a0.shape[1] < crop_hr:
            return []
        n_crops = k if min(a0.shape[0], a0.shape[1]) >= crop_hr * 2 else 1
        out: list[tuple[np.ndarray, np.ndarray]] = []
        for _ in range(n_crops):
            y = int(rng.integers(0, a0.shape[0] - crop_hr + 1))
            x = int(rng.integers(0, a0.shape[1] - crop_hr + 1))
            c0 = a0[y : y + crop_hr, x : x + crop_hr]
            c1 = a1[y : y + crop_hr, x : x + crop_hr]
            turns = int(rng.integers(0, 4))
            flip = bool(rng.random() < 0.5)
            if turns:
                c0, c1 = np.rot90(c0, turns), np.rot90(c1, turns)
            if flip:
                c0, c1 = c0[:, ::-1], c1[:, ::-1]
            out.append((np.ascontiguousarray(c0), np.ascontiguousarray(c1)))
        return out

    yield from _prefetched_tuple_iter(
        sample_fn, batch, seed, workers=workers, prefetch=prefetch, crops_per_decode=crops_per_decode
    )


@torch.no_grad()
def _lucas_kanade_flow_level(g0: torch.Tensor, g1: torch.Tensor, win: int = 7) -> torch.Tensor:
    """Single-scale dense Lucas-Kanade optical flow g0 -> g1 in pixel units [B, 2, H, W]."""
    b, _, h, w = g0.shape
    ix = F.pad(g0[:, :, :, 2:] - g0[:, :, :, :-2], (1, 1, 0, 0)) * 0.5
    iy = F.pad(g0[:, :, 2:, :] - g0[:, :, :-2, :], (0, 0, 1, 1)) * 0.5
    it = g1 - g0
    pad = win // 2
    sxx = F.avg_pool2d(ix * ix, win, stride=1, padding=pad)
    syy = F.avg_pool2d(iy * iy, win, stride=1, padding=pad)
    sxy = F.avg_pool2d(ix * iy, win, stride=1, padding=pad)
    sxt = F.avg_pool2d(ix * it, win, stride=1, padding=pad)
    syt = F.avg_pool2d(iy * it, win, stride=1, padding=pad)
    det = sxx * syy - sxy * sxy
    # Ridge regularization avoids exploding flow on flat regions
    reg = 1e-4
    det_r = det + reg * (sxx + syy) + reg * reg
    u = (-(syy + reg) * sxt + sxy * syt) / det_r
    v = (sxy * sxt - (sxx + reg) * syt) / det_r
    return torch.cat([u, v], dim=1).clamp_(-6.0, 6.0)


@torch.no_grad()
def _warp_grid(x: torch.Tensor, flow: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Backward-warp x using flow (t -> t+1) in pixel coordinates. Returns (warped, valid_mask)."""
    b, _, h, w = x.shape
    gy, gx = torch.meshgrid(
        torch.arange(h, device=x.device, dtype=x.dtype),
        torch.arange(w, device=x.device, dtype=x.dtype),
        indexing="ij",
    )
    nx = gx[None] + flow[:, 0]
    ny = gy[None] + flow[:, 1]
    valid = ((nx >= 0.0) & (nx <= w - 1.0) & (ny >= 0.0) & (ny <= h - 1.0)).unsqueeze(1).to(x.dtype)
    gnx = 2.0 * nx / max(w - 1, 1) - 1.0
    gny = 2.0 * ny / max(h - 1, 1) - 1.0
    grid = torch.stack([gnx, gny], dim=-1)
    warped = F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=True)
    return warped, valid


@torch.no_grad()
def _coarse_to_fine_flow(img0: torch.Tensor, img1: torch.Tensor, levels: int = 3) -> torch.Tensor:
    """Fast 3-level coarse-to-fine Lucas-Kanade optical flow [B, 2, H, W] in pixel units."""
    g0 = _rgb_to_y(img0)
    g1 = _rgb_to_y(img1)
    pyr0 = [g0]
    pyr1 = [g1]
    for _ in range(levels - 1):
        pyr0.append(F.avg_pool2d(pyr0[-1], 2, stride=2))
        pyr1.append(F.avg_pool2d(pyr1[-1], 2, stride=2))

    flow = torch.zeros(img0.shape[0], 2, pyr0[-1].shape[-2], pyr0[-1].shape[-1], device=img0.device, dtype=img0.dtype)
    for lvl in range(levels - 1, -1, -1):
        p0, p1 = pyr0[lvl], pyr1[lvl]
        if flow.shape[-2:] != p0.shape[-2:]:
            flow = F.interpolate(flow, size=p0.shape[-2:], mode="bilinear", align_corners=True) * 2.0
        w1, _ = _warp_grid(p1, flow)
        df = _lucas_kanade_flow_level(p0, w1, win=7)
        flow = (flow + df).clamp_(-16.0, 16.0)
    return flow


def confidence_temporal_loss(
    pred_t: torch.Tensor,
    pred_t1: torch.Tensor,
    ref_t: torch.Tensor,
    ref_t1: torch.Tensor,
    *,
    has_hr_pair: bool = True,
    sigma_fb: float = 1.0,
    sigma_i: float = 0.05,
    sigma_m: float = 8.0,
    delta: float = 0.02,
) -> tuple[torch.Tensor, float]:
    """Confidence-weighted robust motion-compensated temporal loss.

    L_temp = sum_p(w_p * rho(e_p)) / (sum_p(w_p) + eps)
    where w_p combines in-bounds mask, forward-backward flow consistency,
    photometric consistency, and motion-magnitude confidence.
    When has_hr_pair=True, e_p compares the predicted temporal residual against
    the true HR temporal residual so genuine lighting/shading shifts aren't blurred.
    """
    with torch.no_grad():
        f_fwd = _coarse_to_fine_flow(ref_t.float(), ref_t1.float(), levels=3)
        f_bwd = _coarse_to_fine_flow(ref_t1.float(), ref_t.float(), levels=3)
        f_bwd_w, valid_fb = _warp_grid(f_bwd, f_fwd)
        fb_err2 = (f_fwd + f_bwd_w).square().sum(dim=1, keepdim=True)
        flow_m2 = f_fwd.square().sum(dim=1, keepdim=True)
        ref_t1_w, valid_r = _warp_grid(ref_t1.float(), f_fwd)
        photo_err = (ref_t.float() - ref_t1_w).abs().mean(dim=1, keepdim=True)
        valid = valid_fb * valid_r
        w_p = (
            valid
            * torch.exp(-fb_err2 / (2.0 * sigma_fb * sigma_fb))
            * torch.exp(-photo_err / sigma_i)
            * torch.exp(-flow_m2 / (2.0 * sigma_m * sigma_m))
        )

    # Differentiable warp of pred_t1 using detached flow f_fwd
    pred_t1_w, _ = _warp_grid(pred_t1.float(), f_fwd)
    if has_hr_pair:
        e_p = (pred_t.float() - pred_t1_w) - (ref_t.float() - ref_t1_w)
    else:
        e_p = pred_t.float() - pred_t1_w

    # Smooth Charbonnier robust penalty rho(e_p) = sqrt(e_p^2 + delta^2) - delta
    rho = torch.sqrt(e_p.square() + delta * delta) - delta
    loss = (w_p * rho).sum() / (w_p.sum() * 3.0 + 1e-6)
    return loss, float(w_p.mean().item())


def paired_batch_iter(
    root: Path,
    crop: int,
    batch: int,
    seed: int = 86,
    split: str = "train",
    scale: int = 2,
    workers: int = 6,
    crops_per_image: int = 16,
    prefetch: int = 8,
):
    pairs = paired_tile_keys(root, split=split)
    loaded = [(root.name, pairs, 1.0)]
    yield from _prefetched_paired_iter(
        loaded, crop, batch, seed, scale, workers=workers, crops_per_image=crops_per_image, prefetch=prefetch
    )


def slayers_sequences(root: Path) -> list[tuple[Path, list[Path]]]:
    hr_dir = root / "hr_p"
    lr_dir = root / "lr"
    seqs = []
    for hp in sorted(hr_dir.glob("*_Frame5.png")):
        stem = hp.name.replace("_Frame5.png", "")
        lrs = [lr_dir / f"{stem}_Frame{i}.png" for i in range(1, 10)]
        if all(p.exists() for p in lrs):
            seqs.append((hp, lrs))
    if not seqs:
        raise RuntimeError(f"No valid 9-frame sequences found under {root}")
    return seqs


def slayers_temporal_batch_iter(
    root: Path,
    crop: int,
    batch: int,
    seed: int = 86,
    scale: int = 2,
    workers: int = 2,
    prefetch: int = 8,
    crops_per_decode: int = 4,
):
    """Yield (lr_center, lr_adj, hr_center) with threaded prefetch & multi-crop reuse."""
    seqs = slayers_sequences(root)
    n = len(seqs)

    def sample_fn(rng: np.random.Generator, k: int) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        hp, lrs = seqs[int(rng.integers(0, n))]
        adj_idx = 3 if rng.random() < 0.5 else 5  # Frame4 or Frame6 adjacent to Frame5
        try:
            with Image.open(lrs[4]) as ic, Image.open(lrs[adj_idx]) as ia, Image.open(hp) as ih:
                lr_c = np.asarray(ic.convert("RGB"), dtype=np.uint8)
                lr_a = np.asarray(ia.convert("RGB"), dtype=np.uint8)
                hr_c = np.asarray(ih.convert("RGB"), dtype=np.uint8)
        except Exception:
            return []
        lh, lw = lr_c.shape[:2]
        if lh < crop or lw < crop or hr_c.shape[0] < lh * scale or hr_c.shape[1] < lw * scale:
            return []
        n_crops = k if min(lh, lw) >= crop * 2 else 1
        out: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        for _ in range(n_crops):
            y = int(rng.integers(0, lh - crop + 1))
            x = int(rng.integers(0, lw - crop + 1))
            c0 = lr_c[y : y + crop, x : x + crop]
            c1 = lr_a[y : y + crop, x : x + crop]
            hc = hr_c[y * scale : (y + crop) * scale, x * scale : (x + crop) * scale]
            turns = int(rng.integers(0, 4))
            flip = bool(rng.random() < 0.5)
            if turns:
                c0, c1, hc = np.rot90(c0, turns), np.rot90(c1, turns), np.rot90(hc, turns)
            if flip:
                c0, c1, hc = c0[:, ::-1], c1[:, ::-1], hc[:, ::-1]
            out.append((np.ascontiguousarray(c0), np.ascontiguousarray(c1), np.ascontiguousarray(hc)))
        return out

    yield from _prefetched_tuple_iter(
        sample_fn, batch, seed, workers=workers, prefetch=prefetch, crops_per_decode=crops_per_decode
    )


def static_temporal_loss(pred_c: torch.Tensor, pred_a: torch.Tensor, lr_c: torch.Tensor, lr_a: torch.Tensor) -> torch.Tensor:
    """Consistency on neighborhoods where adjacent LR frames are unchanged (no fake HR GT needed)."""
    scale = pred_c.shape[-1] // lr_c.shape[-1]
    diff = (lr_c - lr_a).abs().amax(dim=1, keepdim=True)
    stable_lr = (F.max_pool2d(diff, 5, stride=1, padding=2) < 0.035).float()
    stable_hr = F.interpolate(stable_lr, scale_factor=scale, mode="nearest")
    return ((pred_c - pred_a).abs() * stable_hr).sum() / (3.0 * stable_hr.sum()).clamp_min(1.0)


@torch.inference_mode()
def evaluate_real_paired(model, root: Path, scale: int, device: torch.device, max_samples: int = 200) -> dict[str, float]:
    pairs = paired_tile_keys(root, split="val")[:max_samples]
    psnrs, ys, ssims, edges, flats, chromas = [], [], [], [], [], []
    border = 16 * scale
    reg = (..., slice(border, -border), slice(border, -border))
    for lp, hp in pairs:
        lr = torch.from_numpy(np.asarray(Image.open(lp).convert("RGB"), dtype=np.uint8).copy()).permute(2, 0, 1)[None].to(device).float().div_(255.0)
        hr = torch.from_numpy(np.asarray(Image.open(hp).convert("RGB"), dtype=np.uint8).copy()).permute(2, 0, 1)[None].to(device).float().div_(255.0)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            pred = model(lr, scale=scale).float().clamp_(0.0, 1.0)
        pr, hr_r = pred[reg], hr[reg]
        psnrs.append(float(-10.0 * (pr - hr_r).square().mean().clamp_min(1e-12).log10().item()))
        py, hy = _rgb_to_y(pr), _rgb_to_y(hr_r)
        ys.append(float(-10.0 * (py - hy).square().mean().clamp_min(1e-12).log10().item()))
        ssims.append(_y_ssim(py, hy))
        hx, hyd = hy.diff(dim=-1), hy.diff(dim=-2)
        px, pyd = py.diff(dim=-1), py.diff(dim=-2)
        ex, ey = hx.abs() > 0.05, hyd.abs() > 0.05
        fx, fy = hx.abs() < 0.015, hyd.abs() < 0.015
        if (ex.sum() + ey.sum()) > 0:
            edges.append(float((((px - hx).abs()[ex].sum() + (pyd - hyd).abs()[ey].sum()) / (ex.sum() + ey.sum())).item()))
        if (fx.sum() + fy.sum()) > 0:
            flats.append(float((((px - hx).abs()[fx].sum() + (pyd - hyd).abs()[fy].sum()) / (fx.sum() + fy.sum())).item()))
        chromas.append(float((0.5 * (((pr[:, 0:1] - py) - (hr_r[:, 0:1] - hy)).abs().mean() + ((pr[:, 2:3] - py) - (hr_r[:, 2:3] - hy)).abs().mean())).item()))
    return {
        "rgb_psnr": round(float(np.mean(psnrs)), 4),
        "y_psnr": round(float(np.mean(ys)), 4),
        "y_ssim": round(float(np.mean(ssims)), 5),
        "edge_mae": round(float(np.mean(edges)), 6) if edges else 0.0,
        "flat_grad_mae": round(float(np.mean(flats)), 6) if flats else 0.0,
        "chroma_mae": round(float(np.mean(chromas)), 6),
        "n_samples": len(pairs),
    }


@torch.inference_mode()
def evaluate_temporal_consistency(model, eval_manifest: Path, corpus_root: Path, scale: int, device: torch.device, max_seqs: int = 12) -> dict[str, float]:
    """Measure static-region temporal MAE on consecutive frames of frozen-evaluation.jsonl."""
    import tempfile
    rows = [json.loads(l) for l in eval_manifest.read_text().splitlines() if l.strip()]
    step = max(1, len(rows) // max_seqs)
    chosen = rows[::step][:max_seqs]
    static_maes = []
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        for r in chosen:
            if len(r["files"]) < 2:
                continue
            p0, p1 = corpus_root / r["files"][0], corpus_root / r["files"][1]
            if not (p0.exists() and p1.exists()):
                continue
            h0 = Image.open(p0).convert("RGB")
            h1 = Image.open(p1).convert("RGB")
            w, h = h0.size
            unit = 2 * scale
            cw, ch = min(1024, (w // unit) * unit), min(1024, (h // unit) * unit)
            x0, y0 = ((w - cw) // 2 // unit) * unit, ((h - ch) // 2 // unit) * unit
            c0, c1 = h0.crop((x0, y0, x0 + cw, y0 + ch)), h1.crop((x0, y0, x0 + cw, y0 + ch))
            l0 = _degrade_val_frame(c0, scale, 22, tmp)
            l1 = _degrade_val_frame(c1, scale, 22, tmp)
            t0 = torch.from_numpy(np.asarray(l0, dtype=np.uint8).copy()).permute(2, 0, 1)[None].to(device).float().div_(255.0)
            t1 = torch.from_numpy(np.asarray(l1, dtype=np.uint8).copy()).permute(2, 0, 1)[None].to(device).float().div_(255.0)
            hr0 = torch.from_numpy(np.asarray(c0, dtype=np.uint8).copy()).permute(2, 0, 1)[None].to(device).float().div_(255.0)
            hr1 = torch.from_numpy(np.asarray(c1, dtype=np.uint8).copy()).permute(2, 0, 1)[None].to(device).float().div_(255.0)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                pr0 = model(t0, scale=scale).float().clamp_(0.0, 1.0)
                pr1 = model(t1, scale=scale).float().clamp_(0.0, 1.0)
            mh, mw = min(pr0.shape[-2], hr0.shape[-2]), min(pr0.shape[-1], hr0.shape[-1])
            pr0, pr1, hr0, hr1 = pr0[..., :mh, :mw], pr1[..., :mh, :mw], hr0[..., :mh, :mw], hr1[..., :mh, :mw]
            chg = (hr0 - hr1).abs().amax(dim=1, keepdim=True)
            stable = (F.max_pool2d(chg, 5, stride=1, padding=2) < 0.035).float()
            if stable.sum() > 100:
                static_maes.append(float((((pr0 - pr1) - (hr0 - hr1)).abs() * stable).sum().div(3.0 * stable.sum()).item()))
    return {"static_temporal_mae": round(float(np.mean(static_maes)), 6) if static_maes else 0.0, "n_seqs": len(static_maes)}
