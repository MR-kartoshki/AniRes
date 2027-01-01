"""AniRes v2 controlled training & evaluation harness (single-scale and joint multi-scale)."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import subprocess
import tempfile
import time

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from .online_data import fast_online_batches, online_groups
from .train import _build_scheduler, fidelity_loss
from .v2_models import build_v2_model, count_flops_and_params, receptive_field_lr


def _rgb_to_y(x: torch.Tensor) -> torch.Tensor:
    return 0.2126 * x[:, 0:1] + 0.7152 * x[:, 1:2] + 0.0722 * x[:, 2:3]


def _y_ssim(pred_y: torch.Tensor, target_y: torch.Tensor) -> float:
    c1, c2 = 0.01**2, 0.03**2
    mu_x = F.avg_pool2d(pred_y, 7, 1, 3)
    mu_y = F.avg_pool2d(target_y, 7, 1, 3)
    sig_x = F.avg_pool2d(pred_y * pred_y, 7, 1, 3) - mu_x * mu_x
    sig_y = F.avg_pool2d(target_y * target_y, 7, 1, 3) - mu_y * mu_y
    sig_xy = F.avg_pool2d(pred_y * target_y, 7, 1, 3) - mu_x * mu_y
    num = (2 * mu_x * mu_y + c1) * (2 * sig_xy + c2)
    den = (mu_x * mu_x + mu_y * mu_y + c1) * (sig_x + sig_y + c2)
    return float((num / den.clamp_min(1e-12)).mean().item())


def _degrade_val_frame(hr: Image.Image, scale: int, crf: int, tmp: Path) -> Image.Image:
    w, h = hr.size
    lr_w = ((w // scale) // 2) * 2
    lr_h = ((h // scale) // 2) * 2
    lr_clean = hr.resize((lr_w, lr_h), Image.Resampling.BICUBIC)
    in_png = tmp / "in.png"
    out_mp4 = tmp / "out.mp4"
    out_png = tmp / "out.png"
    lr_clean.save(in_png)
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(in_png),
            "-c:v",
            "libx264",
            "-crf",
            str(crf),
            "-preset",
            "medium",
            "-pix_fmt",
            "yuv420p",
            "-colorspace",
            "bt709",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            str(out_mp4),
        ],
        check=True,
    )
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", str(out_mp4), "-frames:v", "1", str(out_png)],
        check=True,
    )
    return Image.open(out_png).convert("RGB")


def load_or_build_val_set(
    manifest_path: Path,
    corpus_root: Path,
    scale: int,
    max_per_title: int = 8,
    crf: int = 22,
    crop_hr: int = 1024,
) -> list[tuple[str, torch.Tensor, torch.Tensor]]:
    """Deterministic RF-safe paired validation crops from frozen-evaluation.jsonl.

    Default crop_hr=1024 gives lr=512 (2x), 341 (3x), 256 (4x), all comfortably exceeding
    even p=4 receptive field (RF=140 LR) so every architecture has a large valid interior.
    """
    cache_path = Path("experiments") / f"val-cache-{scale}x-n{max_per_title}-crf{crf}-hr{crop_hr}.pt"
    if cache_path.exists():
        return torch.load(cache_path, map_location="cpu", weights_only=False)

    rows = [json.loads(line) for line in manifest_path.read_text().splitlines() if line.strip()]
    by_title: dict[str, list[dict]] = {}
    for r in rows:
        by_title.setdefault(r["title"], []).append(r)

    samples: list[tuple[str, torch.Tensor, torch.Tensor]] = []
    # Keep even multiple of 2*scale so LR crops align cleanly with YUV420 and p=4
    unit = 4 * scale
    crop_h = (crop_hr // unit) * unit
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        for title, items in sorted(by_title.items()):
            # Evenly spaced across available sequences for that title
            step = max(1, len(items) // max_per_title)
            chosen = items[::step][:max_per_title]
            for r in chosen:
                mid = r["files"][len(r["files"]) // 2]
                hr_path = corpus_root / mid
                if not hr_path.exists():
                    continue
                hr_full = Image.open(hr_path).convert("RGB")
                w, h = hr_full.size
                # Center crop HR to exact multiple of unit
                ch = min(crop_h, (h // unit) * unit)
                cw = min(crop_h, (w // unit) * unit)
                x0 = ((w - cw) // 2 // unit) * unit
                y0 = ((h - ch) // 2 // unit) * unit
                hr_crop = hr_full.crop((x0, y0, x0 + cw, y0 + ch))
                lr_crop = _degrade_val_frame(hr_crop, scale, crf, tmp)
                lr_t = torch.from_numpy(np.asarray(lr_crop, dtype=np.uint8).copy()).permute(2, 0, 1).unsqueeze(0)
                hr_t = torch.from_numpy(np.asarray(hr_crop, dtype=np.uint8).copy()).permute(2, 0, 1).unsqueeze(0)
                samples.append((title, lr_t, hr_t))

    if not samples:
        raise RuntimeError(f"Validation set is empty! Check manifest={manifest_path} and corpus_root={corpus_root}")
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(samples, cache_path)
    return samples


@torch.inference_mode()
def evaluate_v2(
    model,
    samples: list[tuple[str, torch.Tensor, torch.Tensor]],
    scale: int,
    device: torch.device,
    *,
    common_lr_border: int = 72,
    compute_phase_shift: bool = True,
) -> dict[str, float]:
    rgb_psnrs, y_psnrs, y_ssims = [], [], []
    edge_maes, flat_maes, chroma_maes = [], [], []
    by_title: dict[str, list[float]] = {}
    phase_diffs = []
    border = min(common_lr_border * scale, samples[0][2].shape[-1] // 4) if samples else 0
    reg = (..., slice(border, -border if border else None), slice(border, -border if border else None))
    p = max(1, int(getattr(model, "p", 1)))

    for idx, (title, lr_u8, hr_u8) in enumerate(samples):
        lr = lr_u8.to(device, non_blocking=True).float().div_(255.0)
        hr = hr_u8.to(device, non_blocking=True).float().div_(255.0)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            pred = model(lr, scale=scale).float().clamp_(0.0, 1.0)
        pred_r, hr_r = pred[reg], hr[reg]
        err = pred_r - hr_r
        mse = err.square().mean().clamp_min(1e-12)
        psnr_val = float(-10.0 * mse.log10().item())
        rgb_psnrs.append(psnr_val)
        by_title.setdefault(title, []).append(psnr_val)

        py, hy = _rgb_to_y(pred_r), _rgb_to_y(hr_r)
        y_mse = (py - hy).square().mean().clamp_min(1e-12)
        y_psnrs.append(float(-10.0 * y_mse.log10().item()))
        y_ssims.append(_y_ssim(py, hy))

        # Edge vs flat-region gradient error on HR target luma
        hx = hy.diff(dim=-1)
        hy_d = hy.diff(dim=-2)
        px = py.diff(dim=-1)
        py_d = py.diff(dim=-2)
        edge_mask_x = hx.abs() > 0.05
        edge_mask_y = hy_d.abs() > 0.05
        flat_mask_x = hx.abs() < 0.015
        flat_mask_y = hy_d.abs() < 0.015
        e_num = (px - hx).abs()[edge_mask_x].sum() + (py_d - hy_d).abs()[edge_mask_y].sum()
        e_den = edge_mask_x.sum() + edge_mask_y.sum()
        if e_den > 0:
            edge_maes.append(float((e_num / e_den).item()))
        f_num = (px - hx).abs()[flat_mask_x].sum() + (py_d - hy_d).abs()[flat_mask_y].sum()
        f_den = flat_mask_x.sum() + flat_mask_y.sum()
        if f_den > 0:
            flat_maes.append(float((f_num / f_den).item()))

        # Chroma MAE (Cb/Cr proxy: R-Y, B-Y)
        c_err = ((pred_r[:, 0:1] - py) - (hr_r[:, 0:1] - hy)).abs().mean() + (
            (pred_r[:, 2:3] - py) - (hr_r[:, 2:3] - hy)
        ).abs().mean()
        chroma_maes.append(float((0.5 * c_err).item()))

        # Phase-shift consistency on first 2 samples per title (dx=1, dy=0..p-1)
        if compute_phase_shift and idx < 4 and p > 1:
            shifts = []
            for dy in range(p):
                for dx in range(p):
                    if dy == 0 and dx == 0:
                        continue
                    lr_s = lr[:, :, dy:, dx:]
                    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                        pred_s = model(lr_s, scale=scale).float().clamp_(0.0, 1.0)
                    # Align onto common interior
                    sy, sx = dy * scale, dx * scale
                    sh_h, sh_w = pred_s.shape[-2] - 2 * border, pred_s.shape[-1] - 2 * border
                    if sh_h > 16 and sh_w > 16:
                        a = pred[:, :, sy + border : sy + border + sh_h, sx + border : sx + border + sh_w]
                        b = pred_s[:, :, border : border + sh_h, border : border + sh_w]
                        shifts.append(float((a - b).abs().mean().item()))
            if shifts:
                phase_diffs.append(float(np.mean(shifts)))

    out = {
        "rgb_psnr": round(float(np.mean(rgb_psnrs)), 4),
        "y_psnr": round(float(np.mean(y_psnrs)), 4),
        "y_ssim": round(float(np.mean(y_ssims)), 5),
        "edge_mae": round(float(np.mean(edge_maes)), 6) if edge_maes else 0.0,
        "flat_grad_mae": round(float(np.mean(flat_maes)), 6) if flat_maes else 0.0,
        "chroma_mae": round(float(np.mean(chroma_maes)), 6),
        "phase_shift_mae": round(float(np.mean(phase_diffs)), 6) if phase_diffs else 0.0,
        "by_title": {k: round(float(np.mean(v)), 4) for k, v in sorted(by_title.items())},
        "n_samples": len(samples),
    }
    return out


def _update_ema(ema: torch.nn.Module, model: torch.nn.Module, decay: float) -> None:
    with torch.no_grad():
        for ep, mp in zip(ema.parameters(), model.parameters()):
            ep.mul_(decay).add_(mp, alpha=1.0 - decay)
        for eb, mb in zip(ema.buffers(), model.buffers()):
            eb.copy_(mb)


def _atomic_torch_save(payload: dict, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def _gpu_loss_scale_norm(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return fidelity_loss(pred, target)


def _ohem_fidelity_loss(
    pred: torch.Tensor, target: torch.Tensor, ohem_ratio: float, ohem_boost: float
) -> tuple[torch.Tensor, torch.Tensor]:
    err = pred - target
    pixel = (err.square() + 1e-6).sqrt().mean(dim=(1, 2, 3))
    dx = err.diff(dim=-1)
    dy = err.diff(dim=-2)
    edge = 0.5 * (dx.abs().mean(dim=(1, 2, 3)) + dy.abs().mean(dim=(1, 2, 3)))
    low = F.avg_pool2d(err, 2)
    freq = (err - F.interpolate(low, scale_factor=2, mode="nearest")).abs().mean(dim=(1, 2, 3))
    flat_x = target.diff(dim=-1).abs() < 0.02
    flat_y = target.diff(dim=-2).abs() < 0.02
    flat = 0.5 * ((dx.abs() * flat_x).mean(dim=(1, 2, 3)) + (dy.abs() * flat_y).mean(dim=(1, 2, 3)))
    per_sample = pixel + 0.10 * edge + 0.05 * freq + 0.05 * flat
    b = per_sample.shape[0]
    k = max(1, min(b, int(round(b * ohem_ratio))))
    top_idx = torch.topk(per_sample.detach(), k=k).indices
    weights = torch.ones_like(per_sample)
    weights[top_idx] = ohem_boost
    weights = weights / weights.mean().clamp_min(1e-6)
    return (per_sample * weights).mean(), top_idx


def _to_device(t: torch.Tensor | np.ndarray, device: torch.device, channels_last: bool) -> torch.Tensor:
    ten = t if torch.is_tensor(t) else torch.from_numpy(t)
    if ten.ndim == 4 and ten.shape[-1] == 3:
        ten = ten.permute(0, 3, 1, 2)
    ten = ten.to(device, non_blocking=True)
    if channels_last:
        ten = ten.contiguous(memory_format=torch.channels_last)
    return ten.float().div_(255.0)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--scales", type=int, nargs="+", default=[2], choices=(2, 3, 4))
    parser.add_argument("--steps", type=int, default=8000)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--crop", type=int, default=128)
    parser.add_argument("--crop-hi", type=int, default=0, help="Optional secondary larger LR crop size for mixed-crop training (0 disables)")
    parser.add_argument("--batch-hi", type=int, default=16, help="Batch size for --crop-hi loader")
    parser.add_argument("--crop-hi-prob", type=float, default=0.40, help="Probability of sampling from --crop-hi loader on online steps")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--warmup-steps", type=int, default=400)
    parser.add_argument("--seed", type=int, default=86)
    parser.add_argument("--edge-rep", action="store_true")
    parser.add_argument("--ema-decay", type=float, default=0.999)
    parser.add_argument("--compile", action="store_true", help="Alias for --compile-mode default")
    parser.add_argument(
        "--compile-mode",
        choices=("none", "default", "reduce-overhead"),
        default="none",
        help="torch.compile mode for the main generator forward/backward",
    )
    parser.add_argument("--channels-last", action="store_true", help="Use NHWC channels_last layout for model and batches")
    parser.add_argument("--online-manifest", type=Path, required=True)
    parser.add_argument("--seq-manifest", type=Path, default=None, help="Multi-frame sequence manifest for temporal consistency (defaults to --online-manifest)")
    parser.add_argument("--corpus-root", type=Path, required=True)
    parser.add_argument("--eval-manifest", type=Path, required=True)
    parser.add_argument("--val-per-title", type=int, default=8)
    parser.add_argument("--val-crop-hr", type=int, default=1024)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--crops-per-image", type=int, default=4)
    parser.add_argument("--prefetch", type=int, default=8)
    parser.add_argument("--super-batch", type=int, default=0, help="Batch multiple crops into one ffmpeg call per worker")
    parser.add_argument("--tiled-codec", action="store_true")
    parser.add_argument("--fast-decode", action="store_true")
    parser.add_argument("--validate-every", type=int, default=2000)
    parser.add_argument("--log-every", type=int, default=500)
    parser.add_argument("--save-best", action="store_true")
    parser.add_argument("--save-every", type=int, default=0, help="Save resumable latest.pt every N steps (0 disables)")
    parser.add_argument("--init-from", type=Path, default=None, help="Initialize model & EMA weights from checkpoint")
    parser.add_argument("--resume", type=Path, default=None, help="Resume full training state from checkpoint")
    parser.add_argument(
        "--loss-preset",
        choices=("fidelity", "freq", "dists_lpips", "gan_dists", "v21_refined"),
        default="fidelity",
        help="Loss formulation preset",
    )
    parser.add_argument("--grain-weight", type=float, default=-1.0, help="Override LocalGrainLoss weight (<0 uses preset default)")
    parser.add_argument("--dark-weight", type=float, default=-1.0, help="Override DarkRegionLoss weight (<0 uses preset default)")
    parser.add_argument("--ohem-ratio", type=float, default=0.0, help="Fraction of hardest batch crops to upweight (0 disables)")
    parser.add_argument("--ohem-boost", type=float, default=2.0, help="Weight multiplier for top OHEM crops")
    parser.add_argument("--multiband-weight", type=float, default=0.0, help="Weight for MultiBandFrequencyLoss (0 disables)")
    parser.add_argument("--wavelet-weight", type=float, default=0.0, help="Weight for WaveletDetailLoss (0 disables)")
    parser.add_argument("--adaptive-perc", action="store_true", help="Select top-textured crops for DISTS/LPIPS")
    parser.add_argument("--soft-adapt-perc", action="store_true", help="Select 4 top-textured + 4 remaining crops for DISTS/LPIPS")
    parser.add_argument("--prod-degrade", action="store_true", help="Use AnimeJaNai-inspired production-resolution degradation")
    parser.add_argument("--pcgrad-perc", action="store_true", help="Project conflicting perceptual gradients away from fidelity gradients")
    parser.add_argument("--perceptual-start-frac", type=float, default=0.0, help="Fraction of steps before enabling perceptual/freq loss")
    parser.add_argument("--perceptual-ramp-steps", type=int, default=600, help="Linear ramp steps for perceptual/freq loss")
    parser.add_argument("--perceptual-every", type=int, default=1, help="Run DISTS/LPIPS perceptual losses every N steps (fidelity+freq stay every step)")
    parser.add_argument("--gan-every", type=int, default=1, help="Run PatchGAN G/D losses every N steps")
    parser.add_argument("--fft-weight", type=float, default=-1.0, help="Override FFT log-amp weight (<0 uses preset default)")
    parser.add_argument("--lap-weight", type=float, default=-1.0, help="Override Laplacian high-pass weight (<0 uses preset default)")
    parser.add_argument("--dists-weight", type=float, default=-1.0, help="Override DISTS weight (<0 uses preset default)")
    parser.add_argument("--lpips-weight", type=float, default=-1.0, help="Override LPIPS-VGG weight (<0 uses preset default)")
    parser.add_argument("--gan-weight", type=float, default=-1.0, help="Override PatchGAN hinge G weight (<0 uses preset default)")
    parser.add_argument("--gan-d-warmup-steps", type=int, default=300, help="Discriminator-only warmup steps before G adversarial grad")
    parser.add_argument("--gan-ramp-steps", type=int, default=600, help="Linear ramp steps for G adversarial weight after warmup")
    parser.add_argument("--gan-d-lr", type=float, default=1.5e-4, help="PatchGAN discriminator learning rate")
    parser.add_argument("--paired-dir", type=Path, default=None, help="Real paired LR/HR root (train/{lr,hr} or flat {LR,HR})")
    parser.add_argument("--paired-multi", action="store_true", help="Treat --paired-dir as external root with curated 2x multi-source mix")
    parser.add_argument("--paired-ratio", type=float, default=0.25, help="Probability of sampling a real paired batch")
    parser.add_argument("--temporal-mode", choices=("none", "static", "confidence"), default="none", help="Temporal consistency loss mode")
    parser.add_argument("--temporal-dir", type=Path, default=None, help="Slayers-EXE1 temporal root (hr_p, lr) for static/Slayers mode")
    parser.add_argument("--temporal-weight", type=float, default=0.01, help="Target max temporal consistency weight lambda_max")
    parser.add_argument("--temporal-start-frac", type=float, default=0.6, help="Fraction of steps before ramping temporal weight")
    parser.add_argument("--temporal-every", type=int, default=4, help="Run temporal auxiliary step every N steps")
    parser.add_argument("--eval-paired-dir", type=Path, default=None, help="Real paired val root for final eval")
    parser.add_argument("--eval-temporal", action="store_true", help="Always evaluate frozen static temporal MAE at end")
    parser.add_argument("--ledger", type=Path, default=Path("experiments/ledger.jsonl"))
    args = parser.parse_args()

    scales = tuple(args.scales)
    args.run.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")

    rows = [json.loads(line) for line in args.online_manifest.read_text().splitlines() if line.strip()]
    max_scale = max(scales)
    groups = online_groups(rows, max_scale, args.crop, titles=None)
    if not groups:
        raise RuntimeError(f"No eligible training sequences for scale={max_scale} crop={args.crop}")
    # Fail fast if corpus_root is wrong instead of spinning workers on FileNotFoundError.
    sample_row = next(iter(groups.values()))[0]
    sample_path = args.corpus_root / sample_row["files"][0]
    if not sample_path.exists():
        raise FileNotFoundError(f"Corpus root mismatch: {sample_path} does not exist")

    val_sets = {
        s: load_or_build_val_set(
            args.eval_manifest,
            args.corpus_root,
            s,
            max_per_title=args.val_per_title,
            crop_hr=args.val_crop_hr,
        )
        for s in scales
    }

    compile_mode = args.compile_mode
    if args.compile and compile_mode == "none":
        compile_mode = "default"
    if args.init_from is not None and args.resume is not None:
        raise ValueError("Pass only one of --init-from or --resume")

    raw_model = build_v2_model(args.arch, scales=scales, edge_rep=args.edge_rep)
    cost = count_flops_and_params(raw_model, 1080, 1920, scale=scales[0])
    rf_lr, halo_lr = receptive_field_lr(raw_model)
    train_params = sum(p.numel() for p in raw_model.parameters())
    mem_fmt = torch.channels_last if args.channels_last else torch.contiguous_format
    raw_model = raw_model.to(device=device, memory_format=mem_fmt)
    ema = copy.deepcopy(raw_model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)

    start_step = 0
    best_psnr = -1e9
    best_metrics = {}
    curve = []
    resume_ckpt = None
    if args.resume is not None:
        resume_ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        raw_model.load_state_dict(resume_ckpt["model"])
        ema.load_state_dict(resume_ckpt["ema"])
        start_step = int(resume_ckpt["step"])
        best_psnr = float(resume_ckpt.get("best_psnr", -1e9))
        best_metrics = dict(resume_ckpt.get("best_metrics", {}))
        curve = list(resume_ckpt.get("curve", []))
    elif args.init_from is not None:
        init_ckpt = torch.load(args.init_from, map_location="cpu", weights_only=False)
        sd = init_ckpt.get("ema", init_ckpt.get("model", init_ckpt))
        raw_model.load_state_dict(sd)
        ema.load_state_dict(sd)
        print(f"Initialized weights from {args.init_from} (step={init_ckpt.get('step', '?')})")

    if args.pcgrad_perc:
        import torch._functorch.config as _ft_cfg

        _ft_cfg.donated_buffer = False
    model = torch.compile(raw_model, mode=compile_mode) if compile_mode != "none" else raw_model
    aux_model = raw_model if compile_mode == "reduce-overhead" else model
    optimizer = torch.optim.AdamW(raw_model.parameters(), lr=args.lr, betas=(0.9, 0.99), weight_decay=0.0, fused=True)
    scheduler = _build_scheduler(optimizer, args.steps, args.warmup_steps, eta_min=1e-6)
    if resume_ckpt is not None:
        if "optimizer" in resume_ckpt:
            optimizer.load_state_dict(resume_ckpt["optimizer"])
        if "scheduler" in resume_ckpt:
            scheduler.load_state_dict(resume_ckpt["scheduler"])
        print(f"Resumed {args.run.name} from {args.resume} at step {start_step}/{args.steps} (best_psnr={best_psnr:.3f})")

    # Perceptual / frequency / PatchGAN loss modules (kept outside torch.compile graph)
    loss_preset = args.loss_preset
    freq_loss_fn = None
    dists_loss_fn = None
    lpips_loss_fn = None
    grain_loss_fn = None
    dark_loss_fn = None
    multiband_loss_fn = None
    wavelet_loss_fn = None
    disc = None
    d_opt = None
    fft_w, lap_w, dists_w, lpips_w, gan_w, grain_w, dark_w = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    if loss_preset == "freq":
        fft_w, lap_w = 0.03, 0.05
    elif loss_preset == "dists_lpips":
        fft_w, dists_w, lpips_w = 0.015, 0.04, 0.012
    elif loss_preset == "gan_dists":
        dists_w, gan_w = 0.04, 0.004
    elif loss_preset == "v21_refined":
        fft_w, lap_w, dists_w, lpips_w, grain_w, dark_w = 0.02, 0.02, 0.05, 0.006, 0.04, 0.15
    if args.fft_weight >= 0.0:
        fft_w = args.fft_weight
    if args.lap_weight >= 0.0:
        lap_w = args.lap_weight
    if args.dists_weight >= 0.0:
        dists_w = args.dists_weight
    if args.lpips_weight >= 0.0:
        lpips_w = args.lpips_weight
    if args.gan_weight >= 0.0:
        gan_w = args.gan_weight
    if args.grain_weight >= 0.0:
        grain_w = args.grain_weight
    if args.dark_weight >= 0.0:
        dark_w = args.dark_weight

    if (
        fft_w > 0.0
        or lap_w > 0.0
        or dists_w > 0.0
        or lpips_w > 0.0
        or gan_w > 0.0
        or grain_w > 0.0
        or dark_w > 0.0
        or args.multiband_weight > 0.0
        or args.wavelet_weight > 0.0
    ):
        from .perceptual_losses import (
            DarkRegionLoss,
            FrequencyLoss,
            LightPatchDiscriminator,
            LocalGrainLoss,
            MultiBandFrequencyLoss,
            TrainDISTS,
            TrainLPIPS,
            WaveletDetailLoss,
            d_hinge_loss,
            g_hinge_loss,
        )
        if fft_w > 0.0 or lap_w > 0.0:
            freq_loss_fn = FrequencyLoss(fft_weight=fft_w, lap_weight=lap_w).to(device)
        if dists_w > 0.0:
            dists_loss_fn = TrainDISTS().to(device)
        if lpips_w > 0.0:
            lpips_loss_fn = TrainLPIPS().to(device)
        if grain_w > 0.0:
            grain_loss_fn = LocalGrainLoss().to(device)
        if dark_w > 0.0:
            dark_loss_fn = DarkRegionLoss().to(device)
        if args.multiband_weight > 0.0:
            multiband_loss_fn = MultiBandFrequencyLoss().to(device)
        if args.wavelet_weight > 0.0:
            wavelet_loss_fn = WaveletDetailLoss().to(device)
        if gan_w > 0.0:
            disc = LightPatchDiscriminator().to(device)
            d_opt = torch.optim.AdamW(disc.parameters(), lr=args.gan_d_lr, betas=(0.5, 0.99), weight_decay=0.0)
            if resume_ckpt is not None and "disc" in resume_ckpt and resume_ckpt["disc"] is not None:
                disc.load_state_dict(resume_ckpt["disc"])
            if resume_ckpt is not None and "d_opt" in resume_ckpt and resume_ckpt["d_opt"] is not None:
                d_opt.load_state_dict(resume_ckpt["d_opt"])

    perc_start_step = int(args.steps * args.perceptual_start_frac)

    # One online loader per scale for homogeneous batches
    workers_each = max(1, args.workers // len(scales))
    loaders_hi = {}
    if args.crop_hi > 0:
        groups_hi = online_groups(rows, max_scale, args.crop_hi, titles=None)
        if not groups_hi:
            raise RuntimeError(f"No eligible training sequences for scale={max_scale} crop_hi={args.crop_hi}")
        w_lo = max(1, workers_each - max(2, workers_each // 3))
        w_hi = max(1, workers_each - w_lo)
        loaders_hi = {
            s: fast_online_batches(
                groups_hi,
                args.corpus_root,
                s,
                args.crop_hi,
                args.batch_hi,
                args.seed + 53 * s,
                w_hi,
                crops_per_image=max(4, args.crops_per_image // 2),
                prefetch=max(4, args.prefetch // 2),
                start_step=start_step,
                tiled_codec=args.tiled_codec,
                fast_decode=args.fast_decode,
                super_batch=max(args.batch_hi, args.super_batch // 2),
                prod_degrade=args.prod_degrade,
            )
            for s in scales
        }
    else:
        w_lo = workers_each
    loaders = {
        s: fast_online_batches(
            groups,
            args.corpus_root,
            s,
            args.crop,
            args.batch,
            args.seed + 17 * s,
            w_lo,
            crops_per_image=args.crops_per_image,
            prefetch=args.prefetch,
            start_step=start_step,
            tiled_codec=args.tiled_codec,
            fast_decode=args.fast_decode,
            super_batch=args.super_batch,
            prod_degrade=args.prod_degrade,
        )
        for s in scales
    }

    paired_iter = None
    if args.paired_dir is not None:
        from .external_data import default_2x_sources, paired_batch_iter, paired_sources_batch_iter
        if args.paired_multi and scales[0] == 2:
            paired_iter = paired_sources_batch_iter(
                default_2x_sources(args.paired_dir),
                args.crop,
                args.batch,
                seed=args.seed + 99,
                scale=2,
                workers=6,
                crops_per_image=16,
            )
        else:
            paired_iter = paired_batch_iter(
                args.paired_dir,
                args.crop,
                args.batch,
                seed=args.seed + 99,
                split="train",
                scale=scales[0],
                workers=6,
                crops_per_image=16,
            )
    temporal_mode = args.temporal_mode
    if temporal_mode == "none" and args.temporal_dir is not None:
        temporal_mode = "static"
    temporal_iter = None
    seq_temp_iter = None
    static_temp_fn = None
    conf_temp_fn = None
    if temporal_mode == "static" and args.temporal_dir is not None:
        from .external_data import slayers_temporal_batch_iter, static_temporal_loss
        temporal_iter = slayers_temporal_batch_iter(
            args.temporal_dir, args.crop, min(args.batch, 16), seed=args.seed + 199, scale=scales[0]
        )
        static_temp_fn = static_temporal_loss
    elif temporal_mode == "confidence":
        from .external_data import confidence_temporal_loss, sequence_temporal_batch_iter, slayers_temporal_batch_iter
        conf_temp_fn = confidence_temporal_loss
        seq_temp_iter = sequence_temporal_batch_iter(
            args.seq_manifest or args.online_manifest, args.corpus_root, args.crop, min(args.batch, 16), seed=args.seed + 211, scale=scales[0]
        )
        if args.temporal_dir is not None:
            temporal_iter = slayers_temporal_batch_iter(
                args.temporal_dir, args.crop, min(args.batch, 16), seed=args.seed + 199, scale=scales[0]
            )
    mix_rng = np.random.default_rng(args.seed + 313)
    temp_start_step = int(args.steps * args.temporal_start_frac)
    temp_w_acc = 0.0
    temp_w_n = 0

    t_start = time.perf_counter()
    t_train = 0.0
    loss_acc = 0.0
    d_loss_acc = 0.0
    loss_n = 0
    seen_crops = 0
    seen_lr_pixels = 0
    seen_hr_pixels = 0

    print(
        f"=== RUN {args.run.name} | arch={args.arch} edge_rep={args.edge_rep} scales={scales} "
        f"steps={start_step}->{args.steps} batch={args.batch} crop={args.crop} loss={loss_preset} "
        f"nhwc={args.channels_last} compile={compile_mode} sb={args.super_batch} | "
        f"train_p={train_params:,} fold_p={cost['folded_params']:,} GFLOP(2x)={cost['gflops']} RF={rf_lr} ===",
        flush=True,
    )

    try:
        for step in range(start_step + 1, args.steps + 1):
            s = scales[(step - 1) % len(scales)]
            use_paired = paired_iter is not None and s == scales[0] and mix_rng.random() < args.paired_ratio
            if use_paired:
                lr_raw, hr_raw = next(paired_iter)
            elif loaders_hi and mix_rng.random() < args.crop_hi_prob:
                lr_raw, hr_raw = next(loaders_hi[s])
            else:
                lr_raw, hr_raw = next(loaders[s])
            t0 = time.perf_counter()
            lr_t = _to_device(lr_raw, device, args.channels_last)
            hr_t = _to_device(hr_raw, device, args.channels_last)

            optimizer.zero_grad(set_to_none=True)
            if compile_mode == "reduce-overhead":
                torch.compiler.cudagraph_mark_step_begin()
            with torch.autocast(device.type, dtype=torch.bfloat16):
                pred = model(lr_t, scale=s)
            pred_f = pred.float()
            hr_f = hr_t.float()
            top_idx = None
            if args.ohem_ratio > 0.0:
                loss, top_idx = _ohem_fidelity_loss(pred_f, hr_f, args.ohem_ratio, args.ohem_boost)
            else:
                loss = _gpu_loss_scale_norm(pred_f, hr_f)

            # Perceptual / frequency loss schedule (outside autocast for FP32 FFT/reduction precision)
            perc_active = step > perc_start_step
            run_vgg = perc_active and (step % max(1, args.perceptual_every) == 0)
            run_gan = perc_active and (step % max(1, args.gan_every) == 0)
            disc_pred_crop = None
            disc_hr_crop = None
            perc_loss = None
            if perc_active:
                p_ramp = (
                    min(1.0, (step - perc_start_step) / max(1, args.perceptual_ramp_steps))
                    if args.perceptual_ramp_steps > 0
                    else 1.0
                )
                if freq_loss_fn is not None:
                    loss = loss + p_ramp * freq_loss_fn(pred_f, hr_f)
                if multiband_loss_fn is not None:
                    loss = loss + (p_ramp * args.multiband_weight) * multiband_loss_fn(pred_f, hr_f)
                if wavelet_loss_fn is not None:
                    loss = loss + (p_ramp * args.wavelet_weight) * wavelet_loss_fn(pred_f, hr_f)
                if grain_loss_fn is not None:
                    loss = loss + (p_ramp * grain_w) * grain_loss_fn(pred_f, hr_f)
                if dark_loss_fn is not None:
                    loss = loss + (p_ramp * dark_w) * dark_loss_fn(pred_f, hr_f)
                if run_vgg and (dists_loss_fn is not None or lpips_loss_fn is not None):
                    if args.soft_adapt_perc:
                        with torch.no_grad():
                            ty = 0.2126 * hr_f[:, 0:1] + 0.7152 * hr_f[:, 1:2] + 0.0722 * hr_f[:, 2:3]
                            mt = F.avg_pool2d(ty, 8, stride=8)
                            st = torch.sqrt((F.avg_pool2d(ty * ty, 8, stride=8) - mt * mt).clamp_min(1e-8))
                            tex_frac = (st > 0.006).float().mean(dim=(1, 2, 3))
                            order = torch.argsort(tex_frac, descending=True)
                            k_top = min(4, order.shape[0])
                            rem = order[k_top:]
                            if rem.shape[0] > 4:
                                pick = torch.linspace(0, rem.shape[0] - 1, steps=4, device=rem.device).long()
                                rem = rem[pick]
                            p_idx = torch.cat([order[:k_top], rem])
                        p_vgg = pred_f[p_idx]
                        h_vgg = hr_f[p_idx]
                    elif args.adaptive_perc:
                        with torch.no_grad():
                            ty = 0.2126 * hr_f[:, 0:1] + 0.7152 * hr_f[:, 1:2] + 0.0722 * hr_f[:, 2:3]
                            mt = F.avg_pool2d(ty, 8, stride=8)
                            st = torch.sqrt((F.avg_pool2d(ty * ty, 8, stride=8) - mt * mt).clamp_min(1e-8))
                            tex_frac = (st > 0.006).float().mean(dim=(1, 2, 3))
                            p_idx = torch.topk(tex_frac, k=min(8, tex_frac.shape[0])).indices
                        p_vgg = pred_f[p_idx]
                        h_vgg = hr_f[p_idx]
                    else:
                        p_vgg = pred_f[top_idx] if top_idx is not None else pred_f
                        h_vgg = hr_f[top_idx] if top_idx is not None else hr_f
                    vgg_term = pred_f.new_tensor(0.0)
                    if dists_loss_fn is not None:
                        vgg_term = vgg_term + (p_ramp * dists_w) * dists_loss_fn(p_vgg, h_vgg)
                    if lpips_loss_fn is not None:
                        vgg_term = vgg_term + (p_ramp * lpips_w) * lpips_loss_fn(p_vgg, h_vgg)
                    if args.pcgrad_perc:
                        perc_loss = vgg_term
                    else:
                        loss = loss + vgg_term
                if run_gan and disc is not None:
                    dh, dw = pred_f.shape[-2], pred_f.shape[-1]
                    if dh > 256 or dw > 256:
                        ch, cw = min(dh, 256), min(dw, 256)
                        y0 = int(torch.randint(0, dh - ch + 1, (1,), device=device).item())
                        x0 = int(torch.randint(0, dw - cw + 1, (1,), device=device).item())
                        disc_pred_crop = pred_f[..., y0 : y0 + ch, x0 : x0 + cw]
                        disc_hr_crop = hr_f[..., y0 : y0 + ch, x0 : x0 + cw]
                    else:
                        disc_pred_crop = pred_f
                        disc_hr_crop = hr_f
                    if step > perc_start_step + args.gan_d_warmup_steps:
                        g_step = step - (perc_start_step + args.gan_d_warmup_steps)
                        g_ramp = min(1.0, g_step / max(1, args.gan_ramp_steps)) if args.gan_ramp_steps > 0 else 1.0
                        for p in disc.parameters():
                            p.requires_grad_(False)
                        fake_for_g = disc(disc_pred_crop.clamp(0.0, 1.0))
                        loss = loss + (g_ramp * gan_w) * g_hinge_loss(fake_for_g)

            if temporal_mode == "static" and temporal_iter is not None and static_temp_fn is not None and step % args.temporal_every == 0:
                lc_raw, la_raw, hc_raw = next(temporal_iter)
                lc_t = _to_device(lc_raw, device, args.channels_last)
                la_t = _to_device(la_raw, device, args.channels_last)
                hc_t = _to_device(hc_raw, device, args.channels_last)
                with torch.autocast(device.type, dtype=torch.bfloat16):
                    pc = aux_model(lc_t, scale=s).float()
                with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16):
                    pa = aux_model(la_t, scale=s).float()
                t_loss = _gpu_loss_scale_norm(pc, hc_t.float()) + args.temporal_weight * static_temp_fn(pc, pa, lc_t.float(), la_t.float())
                loss = loss + 0.5 * t_loss
            elif temporal_mode == "confidence" and conf_temp_fn is not None and step > temp_start_step and step % args.temporal_every == 0:
                ramp = min(1.0, max(0.0, (step - temp_start_step) / max(1, args.steps - temp_start_step)))
                lam_t = args.temporal_weight * ramp
                if lam_t > 0.0:
                    if temporal_iter is not None and mix_rng.random() < 0.35:
                        lc_raw, la_raw, hc_raw = next(temporal_iter)
                        lc_t = _to_device(lc_raw, device, args.channels_last)
                        la_t = _to_device(la_raw, device, args.channels_last)
                        hc_t = _to_device(hc_raw, device, args.channels_last)
                        with torch.autocast(device.type, dtype=torch.bfloat16):
                            pc = aux_model(lc_t, scale=s).float()
                        with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16):
                            pa = aux_model(la_t, scale=s).float()
                            ref_c = F.interpolate(lc_t.float(), size=pc.shape[-2:], mode="bicubic", align_corners=False).clamp_(0.0, 1.0)
                            ref_a = F.interpolate(la_t.float(), size=pa.shape[-2:], mode="bicubic", align_corners=False).clamp_(0.0, 1.0)
                        c_loss, w_mean = conf_temp_fn(pc, pa, ref_c, ref_a, has_hr_pair=False)
                        loss = loss + 0.25 * _gpu_loss_scale_norm(pc, hc_t.float()) + lam_t * c_loss
                    elif seq_temp_iter is not None:
                        h0_raw, h1_raw = next(seq_temp_iter)
                        h0_t = _to_device(h0_raw, device, args.channels_last)
                        h1_t = _to_device(h1_raw, device, args.channels_last)
                        l0_t = F.interpolate(h0_t, scale_factor=1.0 / s, mode="bicubic", align_corners=False, antialias=True).clamp_(0.0, 1.0)
                        l1_t = F.interpolate(h1_t, scale_factor=1.0 / s, mode="bicubic", align_corners=False, antialias=True).clamp_(0.0, 1.0)
                        noise_s = float(mix_rng.uniform(0.0, 0.01))
                        if noise_s > 0.0:
                            l0_t = (l0_t + torch.randn_like(l0_t) * noise_s).clamp_(0.0, 1.0)
                            l1_t = (l1_t + torch.randn_like(l1_t) * noise_s).clamp_(0.0, 1.0)
                        if args.channels_last:
                            l0_t = l0_t.contiguous(memory_format=torch.channels_last)
                            l1_t = l1_t.contiguous(memory_format=torch.channels_last)
                        with torch.autocast(device.type, dtype=torch.bfloat16):
                            p0 = aux_model(l0_t, scale=s).float()
                        with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16):
                            p1 = aux_model(l1_t, scale=s).float()
                        c_loss, w_mean = conf_temp_fn(p0, p1, h0_t.float(), h1_t.float(), has_hr_pair=True)
                        loss = loss + lam_t * c_loss
                    temp_w_acc += w_mean
                    temp_w_n += 1

            loss_total = loss + perc_loss if perc_loss is not None else loss
            if not torch.isfinite(loss_total):
                raise RuntimeError(f"Non-finite loss at step {step} (scale={s}): {loss_total.item()}")
            if args.pcgrad_perc and perc_loss is not None:
                params = [p for p in raw_model.parameters() if p.requires_grad]
                g_fid = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
                g_perc = torch.autograd.grad(perc_loss, params, allow_unused=True)
                dot = loss.new_zeros((), dtype=torch.float32)
                fid_norm2 = loss.new_zeros((), dtype=torch.float32)
                for gf, gp in zip(g_fid, g_perc):
                    if gf is not None and gp is not None:
                        gfv = gf.float()
                        dot = dot + (gfv * gp.float()).sum()
                        fid_norm2 = fid_norm2 + (gfv * gfv).sum()
                proj = (dot / (fid_norm2 + 1e-12)) if float(dot.item()) < 0.0 else None
                for p, gf, gp in zip(params, g_fid, g_perc):
                    if gf is None and gp is None:
                        p.grad = None
                    elif gf is None:
                        p.grad = gp
                    elif gp is None:
                        p.grad = gf
                    elif proj is not None:
                        p.grad = gf + (gp - proj.to(dtype=gf.dtype) * gf)
                    else:
                        p.grad = gf + gp
                loss = loss_total.detach()
            else:
                loss.backward()
            torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
            optimizer.step()

            # Discriminator step runs after G step using detached predictions
            if disc is not None and d_opt is not None and perc_active and disc_hr_crop is not None and disc_pred_crop is not None:
                for p in disc.parameters():
                    p.requires_grad_(True)
                d_opt.zero_grad(set_to_none=True)
                real_logits = disc(disc_hr_crop)
                fake_logits = disc(disc_pred_crop.detach().clamp(0.0, 1.0))
                d_loss = d_hinge_loss(real_logits, fake_logits)
                if not torch.isfinite(d_loss):
                    raise RuntimeError(f"Non-finite d_loss at step {step}: {d_loss.item()}")
                d_loss.backward()
                torch.nn.utils.clip_grad_norm_(disc.parameters(), 1.0)
                d_opt.step()
                d_loss_acc += float(d_loss.item())

            scheduler.step()
            _update_ema(ema, raw_model, args.ema_decay if step > 50 else 0.9)
            t_train += time.perf_counter() - t0

            loss_acc += float(loss.item())
            loss_n += 1
            seen_crops += args.batch
            lr_px = args.batch * args.crop * args.crop
            seen_lr_pixels += lr_px
            seen_hr_pixels += lr_px * s * s

            if step % args.log_every == 0 or step == args.steps:
                cps = seen_crops / max(time.perf_counter() - t_start, 1e-6)
                avg_l = loss_acc / max(loss_n, 1)
                d_str = f" d_loss={d_loss_acc / max(loss_n, 1):.4f}" if disc is not None else ""
                loss_acc, d_loss_acc, loss_n = 0.0, 0.0, 0
                print(
                    f"  step {step:>6}/{args.steps} | scale={s}x loss={avg_l:.5f}{d_str} "
                    f"lr={optimizer.param_groups[0]['lr']:.2e} cps={cps:.1f}",
                    flush=True,
                )

            if step % args.validate_every == 0 or step == args.steps:
                ev = {}
                for vs in scales:
                    ev[f"{vs}x"] = evaluate_v2(
                        ema, val_sets[vs], vs, device, common_lr_border=72, compute_phase_shift=(step == args.steps)
                    )
                primary = ev[f"{scales[0]}x"]["rgb_psnr"]
                curve.append({"step": step, "elapsed_s": round(time.perf_counter() - t_start, 1), "eval": ev})
                summary_str = " | ".join(
                    f"{k}: PSNR={v['rgb_psnr']:.3f} Y={v['y_psnr']:.3f} SSIM={v['y_ssim']:.4f} "
                    f"edge={v['edge_mae']:.5f} flat={v['flat_grad_mae']:.5f} chroma={v['chroma_mae']:.5f}"
                    + (f" phase={v['phase_shift_mae']:.5f}" if step == args.steps else "")
                    for k, v in ev.items()
                )
                print(f"  [VAL step {step}] {summary_str}", flush=True)
                if primary > best_psnr:
                    best_psnr = primary
                    best_metrics = ev
                    if args.save_best:
                        _atomic_torch_save(
                            {
                                "arch": args.arch,
                                "edge_rep": args.edge_rep,
                                "scales": scales,
                                "loss_preset": loss_preset,
                                "step": step,
                                "ema": ema.state_dict(),
                                "model": raw_model.state_dict(),
                                "metrics": ev,
                            },
                            args.run / "best.pt",
                        )

            if args.save_every > 0 and (step % args.save_every == 0 or step == args.steps):
                _atomic_torch_save(
                    {
                        "arch": args.arch,
                        "edge_rep": args.edge_rep,
                        "scales": scales,
                        "loss_preset": loss_preset,
                        "step": step,
                        "model": raw_model.state_dict(),
                        "ema": ema.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "scheduler": scheduler.state_dict(),
                        "disc": disc.state_dict() if disc is not None else None,
                        "d_opt": d_opt.state_dict() if d_opt is not None else None,
                        "best_psnr": best_psnr,
                        "best_metrics": best_metrics,
                        "curve": curve,
                    },
                    args.run / "latest.pt",
                )
    finally:
        for gen in loaders.values():
            gen.close()
        for gen in loaders_hi.values():
            gen.close()

    real_paired_eval = {}
    temporal_eval = {}
    if args.eval_paired_dir is not None or args.eval_temporal:
        from .external_data import evaluate_real_paired, evaluate_temporal_consistency
        if args.eval_paired_dir is not None:
            real_paired_eval = evaluate_real_paired(ema, args.eval_paired_dir, scales[0], device)
        temporal_eval = evaluate_temporal_consistency(ema, args.eval_manifest, args.corpus_root, scales[0], device)
        rp_str = (
            f"PSNR={real_paired_eval['rgb_psnr']:.3f} Y={real_paired_eval['y_psnr']:.3f} "
            f"SSIM={real_paired_eval['y_ssim']:.4f} edge={real_paired_eval['edge_mae']:.5f} "
            f"chroma={real_paired_eval['chroma_mae']:.5f} | "
            if real_paired_eval else ""
        )
        print(f"  [EXTRA VAL] {rp_str}temp_mae={temporal_eval['static_temporal_mae']:.6f}")

    wall_s = time.perf_counter() - t_start
    result = {
        "run": args.run.name,
        "arch": args.arch,
        "edge_rep": args.edge_rep,
        "scales": list(scales),
        "steps": args.steps,
        "batch": args.batch,
        "crop": args.crop,
        "lr": args.lr,
        "seed": args.seed,
        "compile": compile_mode != "none",
        "compile_mode": compile_mode,
        "channels_last": bool(args.channels_last),
        "super_batch": args.super_batch,
        "loss_preset": loss_preset,
        "perceptual_every": max(1, args.perceptual_every),
        "gan_every": max(1, args.gan_every),
        "loss_weights": {
            "fft": fft_w,
            "lap": lap_w,
            "dists": dists_w,
            "lpips": lpips_w,
            "gan": gan_w,
            "grain": grain_w,
            "dark": dark_w,
        },
        "paired_ratio": args.paired_ratio if args.paired_dir else 0.0,
        "paired_multi": bool(args.paired_multi),
        "temporal_mode": temporal_mode,
        "temporal_weight": args.temporal_weight if temporal_mode != "none" else 0.0,
        "temporal_start_frac": args.temporal_start_frac if temporal_mode == "confidence" else 0.0,
        "temporal_conf_mean": round(temp_w_acc / temp_w_n, 4) if temp_w_n else 0.0,
        "train_params": train_params,
        "folded_params": cost["folded_params"],
        "gflops_1080p": cost["gflops"],
        "body_traffic_gb": cost["body_traffic_gb"],
        "rf_lr": rf_lr,
        "halo_lr": halo_lr,
        "seen_crops": seen_crops,
        "seen_lr_pixels": seen_lr_pixels,
        "seen_hr_pixels": seen_hr_pixels,
        "wall_s": round(wall_s, 1),
        "crops_per_sec": round(seen_crops / max(wall_s, 1e-6), 1),
        "best_eval": best_metrics,
        "final_eval": curve[-1]["eval"] if curve else {},
        "real_paired_eval": real_paired_eval,
        "temporal_eval": temporal_eval,
        "curve": curve,
    }
    (args.run / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    args.ledger.parent.mkdir(parents=True, exist_ok=True)
    with args.ledger.open("a") as f:
        f.write(json.dumps(result) + "\n")
    print(f"DONE {args.run.name} in {wall_s:.1f}s ({seen_crops/wall_s:.1f} crops/s)")


if __name__ == "__main__":
    main()
