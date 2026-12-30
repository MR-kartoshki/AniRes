"""Expanded perceptual (LPIPS-VGG, LPIPS-Alex, DISTS) + blind visual & motion comparison suite.

Compares AniRes v1 (2x), AniRes v2 (Phase 5 candidate), AnimeJaNai V3.1 Performance,
and AnimeJaNai V3.1 Balanced (via native `libaji_cuda.so` / `aji_encode --backend cuda`)
plus a bicubic reference anchor across:
- Controlled degradations: frozen-evaluation.jsonl (24 crops @ CRF 22 + 12 hard crops @ CRF 28)
- Genuine low-res sources: CelAnime V1 val (200 pairs) + held-out Berserk (last 100 frames)
- Motion sequences: 11 controlled 3-frame sequences + 2 genuine vintage Slayers-EXE1 9-frame clips

Generates:
- Full metrics JSON (PSNR, Y-PSNR, Y-SSIM, LPIPS-VGG, LPIPS-Alex, DISTS, Edge/Flat/Chroma MAE, TempMAE)
- Sealed blind visual kit (12 challenging static crops + 4 synchronized quad motion MP4s + answer key)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image, ImageDraw
import torch
from torch.nn import functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from anires.perceptual_metrics import PerceptualEvaluator
from anires.train_v2 import _degrade_val_frame, _rgb_to_y, _y_ssim, load_or_build_val_set
from anires.v2_models import build_v2_model


def write_aji_conf(conf_path: Path, onnx_name: str, backend: str = "cuda", precision: str = "fp16") -> None:
    stem = onnx_name[:-5] if onnx_name.endswith(".onnx") else onnx_name
    conf_path.write_text(
        "[global]\n"
        "config_version=2\n"
        f"backend={backend}\n"
        "logging=no\n\n"
        "[slot_1]\n"
        f"profile_name={stem}\n"
        "chain_1_max_fps=120\n"
        f"chain_1_model_1_name={stem}\n"
        f"native_span_precision={precision}\n"
    )


def run_aji_ffv1_batch(
    aji_encode: Path,
    model_dir: Path,
    onnx_name: str,
    lr_list: list[np.ndarray],
    work_dir: Path,
    backend: str = "cuda",
) -> list[np.ndarray]:
    """Run uint8 HWC RGB frames (bucketing mixed resolutions) through native libaji_cuda via BT.709 lossless FFV1."""
    work_dir.mkdir(parents=True, exist_ok=True)
    buckets: dict[tuple[int, int], list[int]] = {}
    for i, arr in enumerate(lr_list):
        buckets.setdefault(arr.shape[:2], []).append(i)
    results: list[np.ndarray | None] = [None] * len(lr_list)
    for (h, w), idxs in buckets.items():
        bdir = work_dir / f"s_{h}x{w}"
        in_dir = bdir / "in"
        out_dir = bdir / "out"
        in_dir.mkdir(parents=True, exist_ok=True)
        out_dir.mkdir(parents=True, exist_ok=True)
        for j, i in enumerate(idxs):
            Image.fromarray(lr_list[i]).save(in_dir / f"{j:04d}.png")
        in_mkv = bdir / "in.mkv"
        out_mkv = bdir / "out.mkv"
        conf = bdir / "aji.conf"
        write_aji_conf(conf, onnx_name, backend=backend)
        subprocess.run(
            [
                "ffmpeg", "-y", "-loglevel", "error", "-framerate", "24",
                "-i", str(in_dir / "%04d.png"), "-c:v", "ffv1", "-level", "3",
                "-pix_fmt", "yuv444p",
                "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
                "-vf", "scale=in_color_matrix=bt709:out_color_matrix=bt709",
                str(in_mkv),
            ],
            check=True,
        )
        subprocess.run(
            [
                str(aji_encode), "--input", str(in_mkv), "--output", str(out_mkv),
                "--conf", str(conf), "--slot", "1", "--model-dir", str(model_dir),
                "--backend", backend, "--no-reuse-held-frames", "--overwrite",
                "--no-audio", "--no-subs", "--no-chapters", "--progress", "none",
                "--vcodec", "ffv1", "--pix-fmt", "yuv444p",
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", str(out_mkv), str(out_dir / "%04d.png")],
            check=True,
        )
        for j, i in enumerate(idxs):
            results[i] = np.asarray(Image.open(out_dir / f"{j + 1:04d}.png").convert("RGB"), dtype=np.uint8)
    return [r for r in results if r is not None]


def run_anires_native_batch(
    anires_bin: Path,
    asr_model: Path,
    lr_list: list[np.ndarray],
    work_dir: Path,
) -> list[np.ndarray]:
    """Run identically sized uint8 HWC RGB frames through native `anires` engine via BT.709 lossless FFV1."""
    work_dir.mkdir(parents=True, exist_ok=True)
    in_dir = work_dir / "in"
    out_dir = work_dir / "out"
    in_dir.mkdir(exist_ok=True)
    out_dir.mkdir(exist_ok=True)
    for i, arr in enumerate(lr_list):
        Image.fromarray(arr).save(in_dir / f"{i:04d}.png")
    in_mkv = work_dir / "in.mkv"
    out_mkv = work_dir / "out.mkv"
    # Note: anires decodes H.264/HEVC via NVDEC and outputs BT.709; use lossless PyTorch folded FP16 for ASR1/ASR2
    # only if ffv1 fails, otherwise verify directly.
    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error", "-framerate", "24",
            "-i", str(in_dir / "%04d.png"), "-c:v", "ffv1", "-level", "3",
            "-pix_fmt", "yuv444p",
            "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
            str(in_mkv),
        ],
        check=True,
    )
    p = subprocess.run(
        [str(anires_bin), "upscale", "--model", str(asr_model), "--no-cache", "--no-progress", "--codec", "libx264", "--cq", "0", str(in_mkv), str(out_mkv)],
        capture_output=True, text=True
    )
    if p.returncode != 0:
        raise RuntimeError(f"anires failed: {p.stderr[-400:]}")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(out_mkv), str(out_dir / "%04d.png")], check=True)
    return [np.asarray(Image.open(out_dir / f"{i + 1:04d}.png").convert("RGB"), dtype=np.uint8) for i in range(len(lr_list))]


@torch.inference_mode()
def run_pytorch_batch(model: torch.nn.Module, lr_list: list[np.ndarray], scale: int, device: torch.device) -> list[np.ndarray]:
    outs: list[np.ndarray] = []
    for arr in lr_list:
        t = torch.from_numpy(arr.copy()).permute(2, 0, 1)[None].to(device).float().div_(255.0)
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            pr = (model(t, scale=scale) if hasattr(model, "heads") else model(t)).float().clamp_(0.0, 1.0)
        outs.append((pr[0].permute(1, 2, 0).cpu().numpy() * 255.0 + 0.5).clip(0, 255).astype(np.uint8))
    return outs


def run_bicubic_batch(lr_list: list[np.ndarray], scale: int = 2) -> list[np.ndarray]:
    outs = []
    for arr in lr_list:
        im = Image.fromarray(arr)
        up = im.resize((im.size[0] * scale, im.size[1] * scale), Image.Resampling.BICUBIC)
        outs.append(np.asarray(up, dtype=np.uint8))
    return outs


def score_set(
    preds: list[np.ndarray],
    hrs: list[np.ndarray],
    peval: PerceptualEvaluator,
    border: int,
) -> dict[str, float]:
    psnrs, y_psnrs, y_ssims, lv_l, la_l, d_l, edges, flats, chromas = [], [], [], [], [], [], [], [], []
    reg = (..., slice(border, -border if border else None), slice(border, -border if border else None))
    for pa, ha in zip(preds, hrs):
        pr = torch.from_numpy(pa.copy()).permute(2, 0, 1)[None].float().div_(255.0)[reg]
        hr = torch.from_numpy(ha.copy()).permute(2, 0, 1)[None].float().div_(255.0)[reg]
        psnrs.append(float(-10.0 * (pr - hr).square().mean().clamp_min(1e-12).log10().item()))
        py, hy = _rgb_to_y(pr), _rgb_to_y(hr)
        y_psnrs.append(float(-10.0 * (py - hy).square().mean().clamp_min(1e-12).log10().item()))
        y_ssims.append(_y_ssim(py, hy))
        sc = peval.score(pr, hr)
        lv_l.append(sc["lpips_vgg"])
        la_l.append(sc["lpips_alex"])
        d_l.append(sc["dists"])
        hx, hyd = hy.diff(dim=-1), hy.diff(dim=-2)
        px, pyd = py.diff(dim=-1), py.diff(dim=-2)
        ex, ey = hx.abs() > 0.05, hyd.abs() > 0.05
        fx, fy = hx.abs() < 0.015, hyd.abs() < 0.015
        if (ex.sum() + ey.sum()) > 0:
            edges.append(float((((px - hx).abs()[ex].sum() + (pyd - hyd).abs()[ey].sum()) / (ex.sum() + ey.sum())).item()))
        if (fx.sum() + fy.sum()) > 0:
            flats.append(float((((px - hx).abs()[fx].sum() + (pyd - hyd).abs()[fy].sum()) / (fx.sum() + fy.sum())).item()))
        chromas.append(float((0.5 * (((pr[:, 0:1] - py) - (hr[:, 0:1] - hy)).abs().mean() + ((pr[:, 2:3] - py) - (hr[:, 2:3] - hy)).abs().mean())).item()))
    return {
        "rgb_psnr": round(float(np.mean(psnrs)), 4),
        "y_psnr": round(float(np.mean(y_psnrs)), 4),
        "y_ssim": round(float(np.mean(y_ssims)), 5),
        "lpips_vgg": round(float(np.mean(lv_l)), 5),
        "lpips_alex": round(float(np.mean(la_l)), 5),
        "dists": round(float(np.mean(d_l)), 5),
        "edge_mae": round(float(np.mean(edges)), 6) if edges else 0.0,
        "flat_grad_mae": round(float(np.mean(flats)), 6) if flats else 0.0,
        "chroma_mae": round(float(np.mean(chromas)), 6),
        "n_samples": len(preds),
    }


def edge_complexity(arr: np.ndarray) -> float:
    y = 0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]
    lap = np.abs(y[1:-1, 1:-1] * 4.0 - y[:-2, 1:-1] - y[2:, 1:-1] - y[1:-1, :-2] - y[1:-1, 2:])
    return float(lap.mean())


def make_label_tile(arr: np.ndarray, label: str, max_side: int = 512) -> Image.Image:
    im = Image.fromarray(arr)
    if max(im.size) > max_side:
        im = im.resize((max_side, int(im.size[1] * max_side / im.size[0])), Image.Resampling.NEAREST)
    draw = ImageDraw.Draw(im)
    draw.rectangle([8, 8, 44, 40], fill=(0, 0, 0))
    draw.text((20, 17), label, fill=(255, 255, 255))
    return im


def pick_detail_crop(hr_arr: np.ndarray, size: int = 512) -> tuple[int, int]:
    """Select the highest-detail non-border window so visual comparisons test edges/grain/textures."""
    h, w = hr_arr.shape[:2]
    if h <= size or w <= size:
        return 0, 0
    best = (0, 0, -1.0)
    step = max(64, size // 4)
    for y in range(32, max(33, h - size - 32), step):
        for x in range(32, max(33, w - size - 32), step):
            sc = edge_complexity(hr_arr[y : y + size, x : x + size])
            if sc > best[2]:
                best = (x, y, sc)
    return best[0], best[1]


def write_quad_video(
    frames_by_letter: dict[str, list[np.ndarray]],
    out_mp4: Path,
    fps: int,
    tmp_dir: Path,
    loops: int = 4,
) -> None:
    """Create ping-pong MP4 clips for each letter + synchronized 2x2 quad blind MP4."""
    letters = ["A", "B", "C", "D"]
    seq_len = len(frames_by_letter["A"])
    # Ping-pong sequence to expose temporal flicker / boil
    order = list(range(seq_len)) + list(range(seq_len - 2, 0, -1))
    order = order * loops
    quad_dir = tmp_dir / f"quad_{out_mp4.stem}"
    quad_dir.mkdir(parents=True, exist_ok=True)
    h, w = frames_by_letter["A"][0].shape[:2]
    cw, ch = min(w, 640), min(h, 540)
    # Center crop for quad view so native pixels stay sharp
    x0, y0 = (w - cw) // 2, (h - ch) // 2
    for fi, idx in enumerate(order):
        tiles = {}
        for lt in letters:
            crop = frames_by_letter[lt][idx][y0 : y0 + ch, x0 : x0 + cw]
            im = Image.fromarray(crop)
            draw = ImageDraw.Draw(im)
            draw.rectangle([8, 8, 44, 40], fill=(0, 0, 0))
            draw.text((20, 17), lt, fill=(255, 255, 255))
            tiles[lt] = im
        canvas = Image.new("RGB", (cw * 2, ch * 2))
        canvas.paste(tiles["A"], (0, 0))
        canvas.paste(tiles["B"], (cw, 0))
        canvas.paste(tiles["C"], (0, ch))
        canvas.paste(tiles["D"], (cw, ch))
        canvas.save(quad_dir / f"{fi:04d}.png")
    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps),
            "-i", str(quad_dir / "%04d.png"),
            "-c:v", "libx264", "-crf", "12", "-preset", "slow", "-pix_fmt", "yuv420p",
            str(out_mp4),
        ],
        check=True,
    )
    for lt in letters:
        lt_dir = tmp_dir / f"{out_mp4.stem}_{lt}"
        lt_dir.mkdir(parents=True, exist_ok=True)
        for fi, idx in enumerate(order):
            Image.fromarray(frames_by_letter[lt][idx]).save(lt_dir / f"{fi:04d}.png")
        subprocess.run(
            [
                "ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps),
                "-i", str(lt_dir / "%04d.png"),
                "-c:v", "libx264", "-crf", "12", "-preset", "slow", "-pix_fmt", "yuv420p",
                str(out_mp4.parent / f"{out_mp4.stem.replace('_quad_blind', '')}_{lt}.mp4"),
            ],
            check=True,
        )


def load_v1_model(v1_safetensors: Path, device: torch.device) -> torch.nn.Module:
    from anires.model import AniRes
    from anires.safetensors_io import load_safetensors
    sd, meta = load_safetensors(v1_safetensors)
    m = AniRes(
        width=int(meta.get("width", 32)),
        blocks=int(meta.get("blocks", 5)),
        gate=meta.get("gate", "tanh"),
        scales=(int(meta.get("scale", 2)),),
    )
    if meta.get("format") == "folded":
        m = m.folded()
    m.load_state_dict(sd, strict=True)
    return m.to(device).eval()


def load_v2_ckpt(ckpt_path: Path, device: torch.device) -> torch.nn.Module:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    m = build_v2_model(ckpt["arch"], scales=tuple(ckpt["scales"]), edge_rep=ckpt["edge_rep"])
    m.load_state_dict(ckpt["ema"])
    return m.folded().to(device).eval()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--aji-root", type=Path, required=True)
    parser.add_argument("--v1-weights", type=Path, required=True, help="Released AniRes v1 2x .safetensors")
    parser.add_argument("--v2-ckpt", type=Path, required=True, help="AniRes v2 2x best.pt checkpoint")
    parser.add_argument("--eval-manifest", type=Path, required=True)
    parser.add_argument("--corpus-root", type=Path, required=True)
    parser.add_argument("--celanime-root", type=Path, required=True)
    parser.add_argument("--berserk-root", type=Path, required=True)
    parser.add_argument("--slayers-root", type=Path, required=True)
    parser.add_argument("--blind-out", type=Path, required=True)
    parser.add_argument("--metrics-out", type=Path, default=REPO_ROOT / "experiments" / "eval-perceptual-vs-animejanai.json")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    peval = PerceptualEvaluator(device)
    aji_encode = args.aji_root / "inference" / "aji_encode"
    aji_onnx = args.aji_root / "onnx"
    perf_onnx = "2x_AnimeJaNai_HD_V3.1_Performance_SPANF3_b5f48_unshuffle_fp16.onnx"
    bal_onnx = "2x_AnimeJaNai_HD_V3.1_Balanced_SPANF3_b8f64_unshuffle_fp16.onnx"

    m_v1 = load_v1_model(args.v1_weights, device)
    m_v2 = load_v2_ckpt(args.v2_ckpt, device)

    def run_all_models(lrs: list[np.ndarray], tmp_sub: Path, include_bicubic: bool = True) -> dict[str, list[np.ndarray]]:
        out = {
            "anires_v1_2x": run_pytorch_batch(m_v1, lrs, 2, device),
            "anires_v2_p5": run_pytorch_batch(m_v2, lrs, 2, device),
            "animejanai_v31_perf": run_aji_ffv1_batch(aji_encode, aji_onnx, perf_onnx, lrs, tmp_sub / "perf"),
            "animejanai_v31_bal": run_aji_ffv1_batch(aji_encode, aji_onnx, bal_onnx, lrs, tmp_sub / "bal"),
        }
        if include_bicubic:
            out["bicubic"] = run_bicubic_batch(lrs, 2)
        return out

    # 1. Load controlled CRF 22 frozen suite (24 crops) + build hard CRF 28 suite (12 crops)
    fv22 = load_or_build_val_set(args.eval_manifest, args.corpus_root, 2, max_per_title=8, crop_hr=1024)
    fv22_titles = [t for t, _, _ in fv22]
    fv22_lrs = [l[0].permute(1, 2, 0).numpy() for _, l, _ in fv22]
    fv22_hrs = [h[0].permute(1, 2, 0).numpy() for _, _, h in fv22]

    fv28_titles, fv28_lrs, fv28_hrs = [], [], []
    with tempfile.TemporaryDirectory() as td_c:
        tmp_c = Path(td_c)
        for i in range(0, len(fv22), 2):
            title, _, hr_t = fv22[i]
            hr_arr = hr_t[0].permute(1, 2, 0).numpy()
            lr_im = _degrade_val_frame(Image.fromarray(hr_arr), 2, 28, tmp_c)
            fv28_titles.append(title)
            fv28_lrs.append(np.asarray(lr_im, dtype=np.uint8))
            fv28_hrs.append(hr_arr)

    # 2. Load genuine LR datasets: CelAnime V1 val (200) & Berserk held-out last 100
    cel_lr_dir, cel_hr_dir = args.celanime_root / "val" / "lr", args.celanime_root / "val" / "hr"
    cel_names = sorted(set(p.name for p in cel_lr_dir.glob("*.png")) & set(p.name for p in cel_hr_dir.glob("*.png")))[:200]
    cel_lrs = [np.asarray(Image.open(cel_lr_dir / n).convert("RGB"), dtype=np.uint8) for n in cel_names]
    cel_hrs = [np.asarray(Image.open(cel_hr_dir / n).convert("RGB"), dtype=np.uint8) for n in cel_names]

    ber_lr_dir, ber_hr_dir = args.berserk_root / "LR", args.berserk_root / "HR"
    ber_names = sorted(set(p.name for p in ber_lr_dir.glob("*.png")) & set(p.name for p in ber_hr_dir.glob("*.png")))[-100:]
    ber_lrs = [np.asarray(Image.open(ber_lr_dir / n).convert("RGB"), dtype=np.uint8) for n in ber_names]
    ber_hrs = [np.asarray(Image.open(ber_hr_dir / n).convert("RGB"), dtype=np.uint8) for n in ber_names]

    # 3. Temporal sequences: 11 controlled 3-frame sequences + 2 genuine Slayers-EXE1 9-frame sequences
    eval_rows = [json.loads(l) for l in args.eval_manifest.read_text().splitlines() if l.strip()]
    step = max(1, len(eval_rows) // 12)
    ctrl_seqs = []
    with tempfile.TemporaryDirectory() as td_t:
        tmp_t = Path(td_t)
        for r in eval_rows[::step][:12]:
            if len(r["files"]) < 3:
                continue
            ps = [args.corpus_root / r["files"][k] for k in range(3)]
            if not all(p.exists() for p in ps):
                continue
            ims = [Image.open(p).convert("RGB") for p in ps]
            w, h = ims[0].size
            cw, ch = min(1024, (w // 8) * 8), min(1024, (h // 8) * 8)
            x0, y0 = ((w - cw) // 2 // 8) * 8, ((h - ch) // 2 // 8) * 8
            hr_crops = [np.asarray(im.crop((x0, y0, x0 + cw, y0 + ch)), dtype=np.uint8) for im in ims]
            lr_crops = [np.asarray(_degrade_val_frame(Image.fromarray(hc), 2, 22, tmp_t), dtype=np.uint8) for hc in hr_crops]
            ctrl_seqs.append((r["title"], lr_crops, hr_crops))

    sl_hr = args.slayers_root / "hr_p"
    sl_lr = args.slayers_root / "lr"
    sl_stems = sorted(p.name.replace("_Frame5.png", "") for p in sl_hr.glob("*_Frame5.png"))
    sl_seqs = []
    for st in sl_stems[:: max(1, len(sl_stems) // 2)][:2]:
        frms = [np.asarray(Image.open(sl_lr / f"{st}_Frame{i}.png").convert("RGB"), dtype=np.uint8) for i in range(1, 10)]
        sl_seqs.append((st, frms))

    results: dict = {
        "controlled_crf22": {},
        "controlled_crf28": {},
        "genuine_celanime_val": {},
        "genuine_berserk_val": {},
        "temporal_controlled_crf22": {},
    }

    args.blind_out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    answer_key: dict = {"static_cases": {}, "motion_clips": {}}
    blind_models = ["anires_v1_2x", "anires_v2_p5", "animejanai_v31_perf", "animejanai_v31_bal"]

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)

        print("=== Evaluating controlled CRF 22 (24 crops) ===", flush=True)
        preds_22 = run_all_models(fv22_lrs, tmp / "fv22")
        for mname, plist in preds_22.items():
            results["controlled_crf22"][mname] = score_set(plist, fv22_hrs, peval, border=144)
            s = results["controlled_crf22"][mname]
            print(f"  {mname:<22} PSNR={s['rgb_psnr']:.3f} SSIM={s['y_ssim']:.4f} LPIPSv={s['lpips_vgg']:.4f} LPIPSa={s['lpips_alex']:.4f} DISTS={s['dists']:.4f}")

        print("=== Evaluating controlled CRF 28 (12 hard crops) ===", flush=True)
        preds_28 = run_all_models(fv28_lrs, tmp / "fv28")
        for mname, plist in preds_28.items():
            results["controlled_crf28"][mname] = score_set(plist, fv28_hrs, peval, border=144)
            s = results["controlled_crf28"][mname]
            print(f"  {mname:<22} PSNR={s['rgb_psnr']:.3f} SSIM={s['y_ssim']:.4f} LPIPSv={s['lpips_vgg']:.4f} LPIPSa={s['lpips_alex']:.4f} DISTS={s['dists']:.4f}")

        print("=== Evaluating genuine CelAnime V1 val (200 pairs) ===", flush=True)
        preds_cel = run_all_models(cel_lrs, tmp / "cel")
        for mname, plist in preds_cel.items():
            results["genuine_celanime_val"][mname] = score_set(plist, cel_hrs, peval, border=32)
            s = results["genuine_celanime_val"][mname]
            print(f"  {mname:<22} PSNR={s['rgb_psnr']:.3f} SSIM={s['y_ssim']:.4f} LPIPSv={s['lpips_vgg']:.4f} LPIPSa={s['lpips_alex']:.4f} DISTS={s['dists']:.4f}")

        print("=== Evaluating genuine Berserk held-out val (100 frames) ===", flush=True)
        preds_ber = run_all_models(ber_lrs, tmp / "ber")
        for mname, plist in preds_ber.items():
            results["genuine_berserk_val"][mname] = score_set(plist, ber_hrs, peval, border=32)
            s = results["genuine_berserk_val"][mname]
            print(f"  {mname:<22} PSNR={s['rgb_psnr']:.3f} SSIM={s['y_ssim']:.4f} LPIPSv={s['lpips_vgg']:.4f} LPIPSa={s['lpips_alex']:.4f} DISTS={s['dists']:.4f}")

        print("=== Evaluating temporal consistency (11 controlled sequences) ===", flush=True)
        flat_lrs = [frm for _, lrs, _ in ctrl_seqs for frm in lrs]
        preds_t = run_all_models(flat_lrs, tmp / "temp", include_bicubic=False)
        for mname, plist in preds_t.items():
            s_maes = []
            for si, (_, _, hrs) in enumerate(ctrl_seqs):
                p0 = torch.from_numpy(plist[3 * si].copy()).permute(2, 0, 1)[None].float().div_(255.0)
                p1 = torch.from_numpy(plist[3 * si + 1].copy()).permute(2, 0, 1)[None].float().div_(255.0)
                hr0 = torch.from_numpy(hrs[0].copy()).permute(2, 0, 1)[None].float().div_(255.0)
                hr1 = torch.from_numpy(hrs[1].copy()).permute(2, 0, 1)[None].float().div_(255.0)
                chg = (hr0 - hr1).abs().amax(dim=1, keepdim=True)
                stable = (F.max_pool2d(chg, 5, stride=1, padding=2) < 0.035).float()
                if stable.sum() > 100:
                    s_maes.append(float((((p0 - p1) - (hr0 - hr1)).abs() * stable).sum().div(3.0 * stable.sum()).item()))
            results["temporal_controlled_crf22"][mname] = {"static_temporal_mae": round(float(np.mean(s_maes)), 6), "n_seqs": len(s_maes)}
            print(f"  {mname:<22} TempMAE={results['temporal_controlled_crf22'][mname]['static_temporal_mae']:.6f}")

        # === Generate 12 Blind Static Cases ===
        print("=== Generating 12 blind static visual comparison cases ===", flush=True)
        selected_cases: list[tuple[str, np.ndarray, dict[str, np.ndarray], np.ndarray]] = []

        def pick_top(indices, k, label, lrs, preds_dict, hrs):
            scored = sorted(indices, key=lambda i: edge_complexity(hrs[i]), reverse=True)[:k]
            for idx in scored:
                selected_cases.append((label, lrs[idx], {m: preds_dict[m][idx] for m in blind_models}, hrs[idx]))

        sl_idxs = [i for i, t in enumerate(fv22_titles) if "sol-levante" in t.lower()]
        ev_idxs = [i for i, t in enumerate(fv22_titles) if "evangelion" in t.lower()]
        ed_idxs = [i for i, t in enumerate(fv22_titles) if "edgerunners" in t.lower()]
        sl28_idxs = [i for i, t in enumerate(fv28_titles) if "sol-levante" in t.lower()]
        ed28_idxs = [i for i, t in enumerate(fv28_titles) if "edgerunners" in t.lower()]

        pick_top(sl_idxs, 2, "controlled_crf22_detailed_bg", fv22_lrs, preds_22, fv22_hrs)
        pick_top(sl28_idxs, 1, "controlled_crf28_compression_grain", fv28_lrs, preds_28, fv28_hrs)
        pick_top(ev_idxs, 2, "controlled_crf22_fine_linework", fv22_lrs, preds_22, fv22_hrs)
        pick_top(ed_idxs, 1, "controlled_crf22_modern_anime", fv22_lrs, preds_22, fv22_hrs)
        pick_top(ed28_idxs, 1, "controlled_crf28_heavy_comp", fv28_lrs, preds_28, fv28_hrs)
        pick_top(list(range(len(cel_hrs))), 3, "genuine_celanime_vintage", cel_lrs, preds_cel, cel_hrs)
        pick_top(list(range(len(ber_hrs))), 2, "genuine_berserk_grain_texture", ber_lrs, preds_ber, ber_hrs)

        for ci, (cat, lr_arr, m_preds, hr_arr) in enumerate(selected_cases, 1):
            cx, cy = pick_detail_crop(hr_arr, size=512)
            ch_s = min(512, hr_arr.shape[0] - cy)
            cw_s = min(512, hr_arr.shape[1] - cx)
            order = list(blind_models)
            rng.shuffle(order)
            letters = ["A", "B", "C", "D"]
            mapping = {lt: m for lt, m in zip(letters, order)}
            answer_key["static_cases"][f"case_{ci:02d}"] = {"category": cat, "crop": [cx, cy, cw_s, ch_s], "mapping": mapping}

            lr_up = np.asarray(Image.fromarray(lr_arr).resize((hr_arr.shape[1], hr_arr.shape[0]), Image.Resampling.BICUBIC), dtype=np.uint8)
            Image.fromarray(lr_up[cy : cy + ch_s, cx : cx + cw_s]).save(args.blind_out / f"case_{ci:02d}_lr_bicubic.png")
            grid_tiles = {}
            for lt in letters:
                crop = m_preds[mapping[lt]][cy : cy + ch_s, cx : cx + cw_s]
                Image.fromarray(crop).save(args.blind_out / f"case_{ci:02d}_{lt}.png")
                grid_tiles[lt] = make_label_tile(crop, lt, max_side=512)
            tw, th = grid_tiles["A"].size
            grid = Image.new("RGB", (tw * 2, th * 2))
            grid.paste(grid_tiles["A"], (0, 0))
            grid.paste(grid_tiles["B"], (tw, 0))
            grid.paste(grid_tiles["C"], (0, th))
            grid.paste(grid_tiles["D"], (tw, th))
            grid.save(args.blind_out / f"case_{ci:02d}_grid_blind.png")

        # === Generate 4 Blind Motion Video Clips ===
        print("=== Generating 4 blind motion video clips ===", flush=True)
        # 2 controlled-degradation motion sequences
        for mi in range(min(2, len(ctrl_seqs))):
            title = ctrl_seqs[mi * 4 if mi * 4 < len(ctrl_seqs) else mi][0]
            si = mi * 4 if mi * 4 < len(ctrl_seqs) else mi
            order = list(blind_models)
            rng.shuffle(order)
            letters = ["A", "B", "C", "D"]
            mapping = {lt: m for lt, m in zip(letters, order)}
            answer_key["motion_clips"][f"clip_{mi + 1:02d}"] = {"source": f"controlled_crf22_{title}", "mapping": mapping}
            by_lt = {lt: preds_t[mapping[lt]][3 * si : 3 * si + 3] for lt in letters}
            write_quad_video(by_lt, args.blind_out / f"clip_{mi + 1:02d}_quad_blind.mp4", fps=8, tmp_dir=tmp / "vids", loops=6)

        # 2 genuine vintage LR motion sequences (Slayers-EXE1 9-frame windows)
        for mi, (st, frms) in enumerate(sl_seqs):
            sl_preds = run_all_models(frms, tmp / f"sl_vid_{mi}", include_bicubic=False)
            order = list(blind_models)
            rng.shuffle(order)
            letters = ["A", "B", "C", "D"]
            mapping = {lt: m for lt, m in zip(letters, order)}
            answer_key["motion_clips"][f"clip_{mi + 3:02d}"] = {"source": f"genuine_vintage_lr_{st}", "mapping": mapping}
            by_lt = {lt: sl_preds[mapping[lt]] for lt in letters}
            write_quad_video(by_lt, args.blind_out / f"clip_{mi + 3:02d}_quad_blind.mp4", fps=12, tmp_dir=tmp / "vids", loops=3)

    (args.blind_out / "ANSWER_KEY_DO_NOT_PEEK.json").write_text(json.dumps(answer_key, indent=2) + "\n")
    (args.blind_out / "README_BLIND_EVAL.txt").write_text(
        "AniRes v2 Blind Visual & Motion Comparison Kit\n"
        "=============================================\n"
        "4 models shuffled independently per case/clip as A, B, C, D.\n"
        "Do NOT open ANSWER_KEY_DO_NOT_PEEK.json until you finish scoring.\n\n"
        "Static cases (case_01 .. case_12):\n"
        "  case_XX_lr_bicubic.png  - bicubic reference crop\n"
        "  case_XX_grid_blind.png  - 2x2 contact sheet (A|B over C|D)\n"
        "  case_XX_{A,B,C,D}.png   - full-res 512x512 native 2x crops\n\n"
        "Motion clips (clip_01 .. clip_04, CRF 12 ping-pong):\n"
        "  clip_XX_quad_blind.mp4  - synchronized 2x2 quad (A|B over C|D)\n"
        "  clip_XX_{A,B,C,D}.mp4   - full-res individual clips\n\n"
        "Reply with your preferred letter(s) per case/clip (e.g. 'case_01: C > A > B > D').\n"
    )
    args.metrics_out.parent.mkdir(parents=True, exist_ok=True)
    args.metrics_out.write_text(json.dumps(results, indent=2) + "\n")
    print(f"Saved metrics -> {args.metrics_out}")
    print(f"Saved blind kit -> {args.blind_out} (12 static cases + 4 motion clips)")


if __name__ == "__main__":
    main()
