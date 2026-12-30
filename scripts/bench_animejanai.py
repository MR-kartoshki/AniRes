"""Benchmark AnimeJaNai V3.1 models on native libaji (aji_encode --backend cuda) vs AniRes.

Measures under identical conditions on the target RTX GPU:
1. End-to-end 4K video upscaling (180 unique H.264 1080p frames -> 3840x2160,
   hevc_nvenc p4 bf=3 cq=23, yuv420p, held-frame reuse / caching DISABLED).
2. Restoration quality & static temporal consistency on the exact same frozen
   2x validation suite (24 full-res crops) and held-out CelAnime V1 val (200 pairs)
   plus 11 consecutive-frame frozen temporal sequences.

Requires VideoJaNai / animejanai-inference (`aji_encode` + `libaji_cuda.so`) staged locally.
"""

from __future__ import annotations

import argparse
import ctypes
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from anires.export_asr2 import export_asr2
from anires.train_v2 import _degrade_val_frame, _rgb_to_y, _y_ssim, load_or_build_val_set
from anires.v2_models import build_v2_model


def make_test_clip(path: Path, w: int = 1920, h: int = 1080, frames: int = 180) -> None:
    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "lavfi", "-i", f"testsrc2=size={w}x{h}:rate=24:duration={frames / 24:.3f}",
            "-frames:v", str(frames),
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
            str(path),
        ],
        check=True,
    )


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


def bench_aji_video(
    aji_encode: Path,
    model_dir: Path,
    onnx_name: str,
    clip: Path,
    out_mkv: Path,
    backend: str = "cuda",
    precision: str = "fp16",
    tmp: Path | None = None,
) -> dict:
    assert tmp is not None
    conf = tmp / f"aji_{onnx_name}.conf"
    write_aji_conf(conf, onnx_name, backend=backend, precision=precision)
    # Warmup / ensure any JIT/kernel load is paid before timing
    warm_clip = tmp / "warm_10.mp4"
    if not warm_clip.exists():
        make_test_clip(warm_clip, 1920, 1080, frames=10)
    subprocess.run(
        [
            str(aji_encode), "--input", str(warm_clip), "--output", str(out_mkv),
            "--conf", str(conf), "--slot", "1", "--model-dir", str(model_dir),
            "--backend", backend, "--no-reuse-held-frames", "--overwrite",
            "--no-audio", "--no-subs", "--no-chapters", "--progress", "none",
            "--vcodec", "hevc_nvenc", "--pix-fmt", "yuv420p",
            "--vquality", "-preset p4 -bf 3 -rc constqp -qp 23",
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    t0 = time.perf_counter()
    proc = subprocess.run(
        [
            str(aji_encode), "--input", str(clip), "--output", str(out_mkv),
            "--conf", str(conf), "--slot", "1", "--model-dir", str(model_dir),
            "--backend", backend, "--no-reuse-held-frames", "--overwrite",
            "--no-audio", "--no-subs", "--no-chapters", "--progress", "none",
            "--vcodec", "hevc_nvenc", "--pix-fmt", "yuv420p",
            "--vquality", "-preset p4 -bf 3 -rc constqp -qp 23",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    dt = time.perf_counter() - t0
    return {
        "model": onnx_name,
        "backend": f"libaji-{backend}-{precision}",
        "e2e_seconds": round(dt, 3),
        "e2e_fps": round(180.0 / max(dt, 1e-6), 2),
        "stdout_tail": proc.stdout.strip().splitlines()[-3:],
    }


def eval_aji_via_video(
    aji_encode: Path,
    model_dir: Path,
    onnx_name: str,
    samples: list[tuple[str, torch.Tensor, torch.Tensor]],
    tmp: Path,
    backend: str = "cuda",
    precision: str = "fp16",
    border_lr: int = 72,
) -> dict:
    """Lossless RGB/FFV1 roundtrip through aji_encode for exact native libaji numerical quality eval."""
    conf = tmp / f"eval_{onnx_name}.conf"
    write_aji_conf(conf, onnx_name, backend=backend, precision=precision)
    # Group samples by identical LR resolution (all frozen val crops are 512x512)
    psnrs, y_psnrs, y_ssims, edges, flats, chromas = [], [], [], [], [], []
    border = border_lr * 2
    reg = (..., slice(border, -border), slice(border, -border))

    in_dir = tmp / "eval_in"
    in_dir.mkdir(exist_ok=True)
    lh, lw = samples[0][1].shape[-2:]
    in_mkv = tmp / "eval_in.mkv"
    out_mkv = tmp / "eval_out.mkv"
    # Encode frames losslessly as ffv1 yuv444p (or png->ffv1) so decoder feeds exact input frames
    for idx, (_, lr_u8, _) in enumerate(samples):
        arr = lr_u8[0].permute(1, 2, 0).numpy()
        Image.fromarray(arr).save(in_dir / f"{idx:04d}.png")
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
    )
    out_dir = tmp / "eval_out"
    out_dir.mkdir(exist_ok=True)
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", str(out_mkv), str(out_dir / "%04d.png")],
        check=True,
    )
    for idx, (_, _, hr_u8) in enumerate(samples):
        pred_arr = np.asarray(Image.open(out_dir / f"{idx + 1:04d}.png").convert("RGB"), dtype=np.uint8)
        pr = torch.from_numpy(pred_arr.copy()).permute(2, 0, 1)[None].float().div_(255.0)[reg]
        hr = hr_u8.float().div_(255.0)[reg]
        psnrs.append(float(-10.0 * (pr - hr).square().mean().clamp_min(1e-12).log10().item()))
        py, hy = _rgb_to_y(pr), _rgb_to_y(hr)
        y_psnrs.append(float(-10.0 * (py - hy).square().mean().clamp_min(1e-12).log10().item()))
        y_ssims.append(_y_ssim(py, hy))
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
        "edge_mae": round(float(np.mean(edges)), 6) if edges else 0.0,
        "flat_grad_mae": round(float(np.mean(flats)), 6) if flats else 0.0,
        "chroma_mae": round(float(np.mean(chromas)), 6),
        "n_samples": len(samples),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--aji-root", type=Path, required=True, help="Path to videojanai/animejanai dir")
    parser.add_argument("--anires-bin", type=Path, default=REPO_ROOT / "engine" / "build" / "anires")
    parser.add_argument("--eval-manifest", type=Path, required=True)
    parser.add_argument("--corpus-root", type=Path, required=True)
    parser.add_argument("--celanime-root", type=Path, default=None, help="Optional CelAnime V1 root for real-paired val (200 pairs)")
    parser.add_argument("--backend", default="cuda")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "experiments" / "competitor-animejanai.json")
    parser.add_argument("--models", nargs="*", default=[
        "2x_AnimeJaNai_HD_V3.1_Performance_SPANF3_b5f48_unshuffle_fp16.onnx",
        "2x_AnimeJaNai_HD_V3.1_Balanced_SPANF3_b8f64_unshuffle_fp16.onnx",
        "2x_AnimeJaNai_HD_V3.1Sharp1_Performance_SPANF3_b5f48_unshuffle_fp16.onnx",
        "2x_AnimeJaNai_HD_V3.1Sharp1_Balanced_SPANF3_b8f64_unshuffle_fp16.onnx",
    ])
    args = parser.parse_args()

    aji_encode = args.aji_root / "inference" / "aji_encode"
    model_dir = args.aji_root / "onnx"
    val_sets = load_or_build_val_set(args.eval_manifest, args.corpus_root, 2, max_per_title=8, crop_hr=1024)

    # Build CelAnime V1 val sample list (first 200 pairs) and 11 consecutive temporal sequences if provided
    cel_samples: list[tuple[str, torch.Tensor, torch.Tensor]] = []
    if args.celanime_root is not None and (args.celanime_root / "val" / "lr").exists():
        from anires.external_data import paired_tile_keys
        for lp, hp in paired_tile_keys(args.celanime_root, split="val")[:200]:
            lr_u8 = torch.from_numpy(np.asarray(Image.open(lp).convert("RGB"), dtype=np.uint8).copy()).permute(2, 0, 1)[None]
            hr_u8 = torch.from_numpy(np.asarray(Image.open(hp).convert("RGB"), dtype=np.uint8).copy()).permute(2, 0, 1)[None]
            cel_samples.append((lp.name, lr_u8, hr_u8))

    temp_seqs: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
    rows = [json.loads(l) for l in args.eval_manifest.read_text().splitlines() if l.strip()]
    step = max(1, len(rows) // 12)
    with tempfile.TemporaryDirectory() as td_t:
        tmp_t = Path(td_t)
        for r in rows[::step][:12]:
            if len(r["files"]) < 2:
                continue
            p0, p1 = args.corpus_root / r["files"][0], args.corpus_root / r["files"][1]
            if not (p0.exists() and p1.exists()):
                continue
            h0, h1 = Image.open(p0).convert("RGB"), Image.open(p1).convert("RGB")
            w, h = h0.size
            cw, ch = min(1024, (w // 8) * 8), min(1024, (h // 8) * 8)
            x0, y0 = ((w - cw) // 2 // 8) * 8, ((h - ch) // 2 // 8) * 8
            c0, c1 = h0.crop((x0, y0, x0 + cw, y0 + ch)), h1.crop((x0, y0, x0 + cw, y0 + ch))
            l0, l1 = _degrade_val_frame(c0, 2, 22, tmp_t), _degrade_val_frame(c1, 2, 22, tmp_t)
            t0 = torch.from_numpy(np.asarray(l0, dtype=np.uint8).copy()).permute(2, 0, 1)[None]
            t1 = torch.from_numpy(np.asarray(l1, dtype=np.uint8).copy()).permute(2, 0, 1)[None]
            hr0 = torch.from_numpy(np.asarray(c0, dtype=np.uint8).copy()).permute(2, 0, 1)[None]
            hr1 = torch.from_numpy(np.asarray(c1, dtype=np.uint8).copy()).permute(2, 0, 1)[None]
            temp_seqs.append((t0, t1, hr0, hr1))

    results: dict = {"video_e2e_4k": [], "frozen_val_2x": {}, "celanime_val_2x": {}, "temporal_eval_2x": {}}
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        clip = tmp / "in_2x.mp4"
        out_mkv = tmp / "out_2x.mkv"
        make_test_clip(clip, 1920, 1080, frames=180)
        for m_idx, onnx_name in enumerate(args.models):
            if not (model_dir / onnx_name).exists():
                print(f"Skipping missing model: {onnx_name}")
                continue
            m_tag = f"m{m_idx}"
            print(f"=== Benchmarking {onnx_name} ({args.backend}) ===", flush=True)
            vres = bench_aji_video(aji_encode, model_dir, onnx_name, clip, out_mkv, backend=args.backend, tmp=tmp)
            print(f"  E2E 4K: {vres['e2e_fps']} FPS ({vres['e2e_seconds']} s)", flush=True)
            results["video_e2e_4k"].append(vres)
            q_dir = tmp / f"fv_{m_tag}"
            q_dir.mkdir(exist_ok=True)
            qres = eval_aji_via_video(aji_encode, model_dir, onnx_name, val_sets, q_dir, backend=args.backend)
            print(f"  Frozen 2x: PSNR={qres['rgb_psnr']} Y={qres['y_psnr']} SSIM={qres['y_ssim']} edge={qres['edge_mae']} chroma={qres['chroma_mae']}", flush=True)
            results["frozen_val_2x"][onnx_name] = qres
            if cel_samples:
                # CelAnime val tiles may vary slightly in size; bucket by (H, W)
                by_sz: dict[tuple[int, int], list[tuple[str, torch.Tensor, torch.Tensor]]] = {}
                for item in cel_samples:
                    by_sz.setdefault(tuple(item[1].shape[-2:]), []).append(item)
                cel_psnr, cel_y, cel_ssim, cel_edge, cel_chroma, cel_n = [], [], [], [], [], 0
                for sz, grp in by_sz.items():
                    sub_dir = tmp / f"cel_{m_tag}_{sz[0]}x{sz[1]}"
                    sub_dir.mkdir(exist_ok=True)
                    r_sz = eval_aji_via_video(aji_encode, model_dir, onnx_name, grp, sub_dir, backend=args.backend, border_lr=16)
                    w_n = r_sz["n_samples"]
                    cel_psnr.append(r_sz["rgb_psnr"] * w_n)
                    cel_y.append(r_sz["y_psnr"] * w_n)
                    cel_ssim.append(r_sz["y_ssim"] * w_n)
                    cel_edge.append(r_sz["edge_mae"] * w_n)
                    cel_chroma.append(r_sz["chroma_mae"] * w_n)
                    cel_n += w_n
                cres = {
                    "rgb_psnr": round(sum(cel_psnr) / cel_n, 4),
                    "y_psnr": round(sum(cel_y) / cel_n, 4),
                    "y_ssim": round(sum(cel_ssim) / cel_n, 5),
                    "edge_mae": round(sum(cel_edge) / cel_n, 6),
                    "chroma_mae": round(sum(cel_chroma) / cel_n, 6),
                    "n_samples": cel_n,
                }
                print(f"  CelAnime 2x ({cel_n}): PSNR={cres['rgb_psnr']} Y={cres['y_psnr']} SSIM={cres['y_ssim']} edge={cres['edge_mae']} chroma={cres['chroma_mae']}", flush=True)
                results["celanime_val_2x"][onnx_name] = cres
            if temp_seqs:
                t_dir = tmp / f"temp_{m_tag}"
                t_dir.mkdir(exist_ok=True)
                t_in = t_dir / "t_in"
                t_out = t_dir / "t_out"
                t_in.mkdir(exist_ok=True); t_out.mkdir(exist_ok=True)
                fi = 0
                for t0, t1, _, _ in temp_seqs:
                    for frm in (t0, t1):
                        Image.fromarray(frm[0].permute(1, 2, 0).numpy()).save(t_in / f"{fi:04d}.png")
                        fi += 1
                in_mkv, out_t_mkv = t_dir / "t_in.mkv", t_dir / "t_out.mkv"
                conf = t_dir / "t.conf"
                write_aji_conf(conf, onnx_name, backend=args.backend)
                subprocess.run([
                    "ffmpeg", "-y", "-loglevel", "error", "-framerate", "24",
                    "-i", str(t_in / "%04d.png"), "-c:v", "ffv1", "-level", "3",
                    "-pix_fmt", "yuv444p",
                    "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
                    "-vf", "scale=in_color_matrix=bt709:out_color_matrix=bt709",
                    str(in_mkv),
                ], check=True)
                subprocess.run([str(aji_encode), "--input", str(in_mkv), "--output", str(out_t_mkv), "--conf", str(conf), "--slot", "1", "--model-dir", str(model_dir), "--backend", args.backend, "--no-reuse-held-frames", "--overwrite", "--no-audio", "--no-subs", "--no-chapters", "--progress", "none", "--vcodec", "ffv1", "--pix-fmt", "yuv444p"], check=True)
                subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(out_t_mkv), str(t_out / "%04d.png")], check=True)
                s_maes = []
                for si, (_, _, hr0_u8, hr1_u8) in enumerate(temp_seqs):
                    p0_a = np.asarray(Image.open(t_out / f"{2 * si + 1:04d}.png").convert("RGB"), dtype=np.uint8)
                    p1_a = np.asarray(Image.open(t_out / f"{2 * si + 2:04d}.png").convert("RGB"), dtype=np.uint8)
                    pr0 = torch.from_numpy(p0_a.copy()).permute(2, 0, 1)[None].float().div_(255.0)
                    pr1 = torch.from_numpy(p1_a.copy()).permute(2, 0, 1)[None].float().div_(255.0)
                    hr0 = hr0_u8.float().div_(255.0)
                    hr1 = hr1_u8.float().div_(255.0)
                    chg = (hr0 - hr1).abs().amax(dim=1, keepdim=True)
                    stable = (F.max_pool2d(chg, 5, stride=1, padding=2) < 0.035).float()
                    if stable.sum() > 100:
                        s_maes.append(float((((pr0 - pr1) - (hr0 - hr1)).abs() * stable).sum().div(3.0 * stable.sum()).item()))
                tres = {"static_temporal_mae": round(float(np.mean(s_maes)), 6), "n_seqs": len(s_maes)}
                print(f"  TempMAE 2x ({len(s_maes)}): {tres['static_temporal_mae']}", flush=True)
                results["temporal_eval_2x"][onnx_name] = tres

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2) + "\n")
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
