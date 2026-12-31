"""Comprehensive final production benchmarks for AniRes v2 (2x, 3x, 4x) vs AniRes v1 and competitors.

Evaluates:
- Controlled CRF 22 (24 crops) and CRF 28 (12 hard crops)
- Genuine low-res sources: CelAnime V1 val (200) & Berserk held-out (100) for 2x; 4xDBZ_Scans val (40) for 4x
- Static temporal MAE (11 controlled sequences)
- Full metric suite: RGB PSNR, Y-PSNR, Y-SSIM, LPIPS-VGG, LPIPS-Alex, DISTS, Edge MAE, Flat MAE, Chroma MAE, TempMAE
- Sustained native C++20/CUDA throughput: `anires bench --frames 100` and uncached E2E `anires upscale` (`hevc_nvenc p4 bf=3 cq=23`, 180 unique H.264 frames)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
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

from anires.external_data import paired_tile_keys
from anires.model import AniRes
from anires.perceptual_metrics import PerceptualEvaluator
from anires.train_v2 import _degrade_val_frame, load_or_build_val_set
from anires.v2_models import build_v2_model
from scripts.eval_perceptual_blind import run_bicubic_batch, run_pytorch_batch, score_set


def _load_v2(ckpt_path: Path, device: torch.device) -> torch.nn.Module:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    m = build_v2_model(ck["arch"], scales=tuple(ck["scales"]), edge_rep=bool(ck.get("edge_rep", False)))
    m.load_state_dict(ck.get("ema", ck.get("model", ck)))
    return m.to(device).eval()


def _load_v1(ckpt_path: Path, scale: int, device: torch.device) -> torch.nn.Module:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ck.get("ema", ck.get("model", ck))
    m = AniRes(scales=(scale,), width=32, blocks=5, gate="tanh")
    m.load_state_dict(sd, strict=True)
    return m.to(device).eval()


def _unpack(vs):
    return (
        [lr[0].permute(1, 2, 0).numpy() for _, lr, _ in vs],
        [hr[0].permute(1, 2, 0).numpy() for _, _, hr in vs],
    )


def _eval_temp(model: torch.nn.Module, ctrl_seqs: list[tuple[list[np.ndarray], list[np.ndarray]]], scale: int, device: torch.device) -> dict[str, float]:
    s_maes = []
    for lrs, hrs in ctrl_seqs:
        preds = run_pytorch_batch(model, lrs, scale, device)
        p0 = torch.from_numpy(preds[0].copy()).permute(2, 0, 1)[None].float().div_(255.0)
        p1 = torch.from_numpy(preds[1].copy()).permute(2, 0, 1)[None].float().div_(255.0)
        hr0 = torch.from_numpy(hrs[0].copy()).permute(2, 0, 1)[None].float().div_(255.0)
        hr1 = torch.from_numpy(hrs[1].copy()).permute(2, 0, 1)[None].float().div_(255.0)
        mh, mw = min(p0.shape[-2], hr0.shape[-2]), min(p0.shape[-1], hr0.shape[-1])
        p0, p1, hr0, hr1 = p0[..., :mh, :mw], p1[..., :mh, :mw], hr0[..., :mh, :mw], hr1[..., :mh, :mw]
        chg = (hr0 - hr1).abs().amax(dim=1, keepdim=True)
        stable = (F.max_pool2d(chg, 5, stride=1, padding=2) < 0.035).float()
        if stable.sum() > 100:
            s_maes.append(float((((p0 - p1) - (hr0 - hr1)).abs() * stable).sum().div(3.0 * stable.sum()).item()))
    return {"static_temporal_mae": round(float(np.mean(s_maes)), 6) if s_maes else 0.0, "n_seqs": len(s_maes)}


def _build_ctrl_seqs(eval_manifest: Path, corpus_root: Path, scale: int, max_seqs: int = 12) -> list[tuple[list[np.ndarray], list[np.ndarray]]]:
    rows = [json.loads(l) for l in eval_manifest.read_text().splitlines() if l.strip()]
    step = max(1, len(rows) // max_seqs)
    chosen = rows[::step][:max_seqs]
    seqs = []
    unit = 2 * scale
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
            cw, ch = min(1024, (w // unit) * unit), min(1024, (h // unit) * unit)
            x0, y0 = ((w - cw) // 2 // unit) * unit, ((h - ch) // 2 // unit) * unit
            c0, c1 = h0.crop((x0, y0, x0 + cw, y0 + ch)), h1.crop((x0, y0, x0 + cw, y0 + ch))
            l0 = np.asarray(_degrade_val_frame(c0, scale, 22, tmp), dtype=np.uint8)
            l1 = np.asarray(_degrade_val_frame(c1, scale, 22, tmp), dtype=np.uint8)
            seqs.append(([l0, l1], [np.asarray(c0, dtype=np.uint8), np.asarray(c1, dtype=np.uint8)]))
    return seqs


def _make_synth_h264(out_mp4: Path, w: int, h: int, frames: int = 180) -> None:
    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "lavfi", "-i", f"testsrc2=size={w}x{h}:rate=24:duration={frames / 24.0:.4f}",
            "-frames:v", str(frames),
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
            "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
            str(out_mp4),
        ],
        check=True,
    )


def _bench_native(anires_bin: Path, model_path: Path, in_mp4: Path, out_mp4: Path, w: int, h: int, frames: int = 180) -> dict:
    p_b = subprocess.run(
        [str(anires_bin), "bench", "--model", str(model_path), "--size", f"{w}x{h}", "--frames", "100"],
        capture_output=True, text=True, check=True,
    )
    b_json = {}
    for line in p_b.stdout.splitlines():
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            b_json = json.loads(line)
            break

    t0 = time.perf_counter()
    p_u = subprocess.run(
        [
            str(anires_bin), "upscale", "--model", str(model_path),
            "--no-cache", "--no-progress",
            "--codec", "hevc_nvenc", "--preset", "p4", "--cq", "23", "--bf", "3",
            str(in_mp4), str(out_mp4),
        ],
        capture_output=True, text=True, check=True,
    )
    wall_s = time.perf_counter() - t0
    e2e_fps = frames / max(wall_s, 1e-6)
    m = re.search(r"([0-9]+\.[0-9]+)\s*FPS", p_u.stdout + "\n" + p_u.stderr)
    return {
        "model": model_path.name,
        "input_size": f"{w}x{h}",
        "bench_median_ms": b_json.get("median_ms"),
        "bench_fps": b_json.get("fps"),
        "bench_tflops": b_json.get("tflops"),
        "e2e_frames": frames,
        "e2e_wall_s": round(wall_s, 3),
        "e2e_fps_measured": round(e2e_fps, 2),
        "e2e_fps_reported": float(m.group(1)) if m else None,
    }


def main() -> None:
    import os
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-json", type=Path, default=Path("experiments/v2-final-benchmarks.json"))
    ap.add_argument("--data-root", type=Path, default=Path(os.environ.get("ANIRES_DATA_ROOT", str(REPO_ROOT.parent / "private"))))
    ap.add_argument("--v1-root", type=Path, default=Path(os.environ.get("ANIRES_V1_ROOT", str(REPO_ROOT.parent))))
    ap.add_argument("--dbz-root", type=Path, default=Path(os.environ.get("ANIRES_DBZ_ROOT", str(Path(os.environ.get("ANIRES_EXT_ROOT", str(REPO_ROOT.parent / "external"))) / "dbz-4x"))))
    args = ap.parse_args()

    v2 = REPO_ROOT
    root = args.v1_root
    eval_man = args.data_root / "frozen-evaluation.jsonl"
    corpus = args.data_root
    dbz_root = args.dbz_root
    anires_bin = v2 / "engine/build/anires"
    device = torch.device("cuda")
    peval = PerceptualEvaluator(device=device)

    out: dict = {
        "scales": {},
        "native_throughput": {},
    }

    # Reuse completed 2x final production benchmark JSON + AnimeJaNai V3.1 anchor
    p2x_prod = json.loads((v2 / "experiments/eval-v2-2x-prod-vs-animejanai.json").read_text())
    p2x_ref = json.loads((v2 / "experiments/eval-perceptual-vs-animejanai.json").read_text())
    out["scales"]["2x"] = {
        "controlled_crf22": {
            "bicubic": p2x_ref["controlled_crf22"]["bicubic"],
            "animejanai_v31_perf": p2x_ref["controlled_crf22"]["animejanai_v31_perf"],
            "animejanai_v31_bal": p2x_ref["controlled_crf22"]["animejanai_v31_bal"],
            "anires_v1_2x": p2x_ref["controlled_crf22"]["anires_v1_2x"],
            "anires_v2_2x_s1_fidelity": p2x_prod["controlled_crf22"]["v2_2x_s1_fidelity"],
            "anires_v2_2x_s2_prod": p2x_prod["controlled_crf22"]["v2_2x_s2_prod"],
        },
        "controlled_crf28": {
            "bicubic": p2x_ref["controlled_crf28"]["bicubic"],
            "animejanai_v31_perf": p2x_ref["controlled_crf28"]["animejanai_v31_perf"],
            "animejanai_v31_bal": p2x_ref["controlled_crf28"]["animejanai_v31_bal"],
            "anires_v1_2x": p2x_ref["controlled_crf28"]["anires_v1_2x"],
            "anires_v2_2x_s1_fidelity": p2x_prod["controlled_crf28"]["v2_2x_s1_fidelity"],
            "anires_v2_2x_s2_prod": p2x_prod["controlled_crf28"]["v2_2x_s2_prod"],
        },
        "celanime_val200": {
            "bicubic": p2x_ref["genuine_celanime_val"]["bicubic"],
            "animejanai_v31_perf": p2x_ref["genuine_celanime_val"]["animejanai_v31_perf"],
            "animejanai_v31_bal": p2x_ref["genuine_celanime_val"]["animejanai_v31_bal"],
            "anires_v1_2x": p2x_ref["genuine_celanime_val"]["anires_v1_2x"],
            "anires_v2_2x_s1_fidelity": p2x_prod["celanime_val200"]["v2_2x_s1_fidelity"],
            "anires_v2_2x_s2_prod": p2x_prod["celanime_val200"]["v2_2x_s2_prod"],
        },
        "berserk_val100": {
            "bicubic": p2x_ref["genuine_berserk_val"]["bicubic"],
            "animejanai_v31_perf": p2x_ref["genuine_berserk_val"]["animejanai_v31_perf"],
            "animejanai_v31_bal": p2x_ref["genuine_berserk_val"]["animejanai_v31_bal"],
            "anires_v1_2x": p2x_ref["genuine_berserk_val"]["anires_v1_2x"],
            "anires_v2_2x_s1_fidelity": p2x_prod["berserk_val100"]["v2_2x_s1_fidelity"],
            "anires_v2_2x_s2_prod": p2x_prod["berserk_val100"]["v2_2x_s2_prod"],
        },
        "temporal": {
            "animejanai_v31_perf": p2x_ref["temporal_controlled_crf22"]["animejanai_v31_perf"],
            "animejanai_v31_bal": p2x_ref["temporal_controlled_crf22"]["animejanai_v31_bal"],
            "anires_v1_2x": p2x_ref["temporal_controlled_crf22"]["anires_v1_2x"],
            "anires_v2_2x_s1_fidelity": p2x_prod["temporal"]["v2_2x_s1_fidelity"],
            "anires_v2_2x_s2_prod": p2x_prod["temporal"]["v2_2x_s2_prod"],
        },
    }

    # Evaluate 3x & 4x
    for scale in (3, 4):
        print(f"\n=== Evaluating {scale}x quality & perceptual suite ===", flush=True)
        val22 = load_or_build_val_set(eval_man, corpus, scale, max_per_title=8, crf=22, crop_hr=1024)
        val28 = load_or_build_val_set(eval_man, corpus, scale, max_per_title=4, crf=28, crop_hr=1024)
        lr22, hr22 = _unpack(val22)
        lr28, hr28 = _unpack(val28)
        ctrl_seqs = _build_ctrl_seqs(eval_man, corpus, scale, max_seqs=12)

        dbz_lr, dbz_hr = [], []
        if scale == 4:
            pairs = paired_tile_keys(dbz_root, split="val")[:40]
            dbz_lr = [np.asarray(Image.open(lp).convert("RGB"), dtype=np.uint8) for lp, _ in pairs]
            dbz_hr = [np.asarray(Image.open(hp).convert("RGB"), dtype=np.uint8) for _, hp in pairs]

        res: dict = {"controlled_crf22": {}, "controlled_crf28": {}, "temporal": {}}
        if scale == 4:
            res["dbz4x_val40"] = {}

        # Bicubic reference
        b22 = run_bicubic_batch(lr22, scale)
        b28 = run_bicubic_batch(lr28, scale)
        res["controlled_crf22"]["bicubic"] = score_set(b22, hr22, peval, border=72 * scale)
        res["controlled_crf28"]["bicubic"] = score_set(b28, hr28, peval, border=72 * scale)
        if scale == 4:
            b_dbz = run_bicubic_batch(dbz_lr, scale)
            res["dbz4x_val40"]["bicubic"] = score_set(b_dbz, dbz_hr, peval, border=16 * scale)
        print(f"  bicubic         CRF22={res['controlled_crf22']['bicubic']['rgb_psnr']:.3f} LPIPSv={res['controlled_crf22']['bicubic']['lpips_vgg']:.4f} DISTS={res['controlled_crf22']['bicubic']['dists']:.4f}")

        models = [
            (f"anires_v1_{scale}x", _load_v1(root / f"runs/ct-illus-{scale}x-opt/best.pt", scale, device)),
            (f"anires_v2_{scale}x_s1_fidelity", _load_v2(v2 / f"experiments/runs/prod-v2-{scale}x-s1-fidelity/best.pt", device)),
            (f"anires_v2_{scale}x_s2_prod", _load_v2(v2 / f"experiments/runs/prod-v2-{scale}x-s2-dists_lpips/latest.pt", device)),
        ]
        for mname, model in models:
            p22 = run_pytorch_batch(model, lr22, scale, device)
            p28 = run_pytorch_batch(model, lr28, scale, device)
            res["controlled_crf22"][mname] = score_set(p22, hr22, peval, border=72 * scale)
            res["controlled_crf28"][mname] = score_set(p28, hr28, peval, border=72 * scale)
            res["temporal"][mname] = _eval_temp(model, ctrl_seqs, scale, device)
            extra = ""
            if scale == 4:
                p_dbz = run_pytorch_batch(model, dbz_lr, scale, device)
                res["dbz4x_val40"][mname] = score_set(p_dbz, dbz_hr, peval, border=16 * scale)
                d = res["dbz4x_val40"][mname]
                extra = f" | DBZ={d['rgb_psnr']:.3f} LPIPSv={d['lpips_vgg']:.4f} DISTS={d['dists']:.4f}"
            c = res["controlled_crf22"][mname]
            t = res["temporal"][mname]["static_temporal_mae"]
            print(f"  {mname:<25} CRF22={c['rgb_psnr']:.3f} SSIM={c['y_ssim']:.4f} LPIPSv={c['lpips_vgg']:.4f} DISTS={c['dists']:.4f} Temp={t:.6f}{extra}", flush=True)
            del model
            torch.cuda.empty_cache()

        out["scales"][f"{scale}x"] = res

    # Sustained native E2E 4K throughput (180 unique H.264 frames, hevc_nvenc p4 bf=3 cq=23, --no-cache)
    print("\n=== Sustained native E2E 4K throughput (RTX 3060 Ti, uncached) ===", flush=True)
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        for scale, (w, h) in [(2, (1920, 1080)), (3, (1280, 720)), (4, (960, 540))]:
            in_mp4 = tmp / f"src_{w}x{h}.mp4"
            _make_synth_h264(in_mp4, w, h, frames=180)
            out["native_throughput"][f"{scale}x"] = {}
            for tag, mpath in [
                (f"anires_v1_{scale}x", root / f"release/huggingface/anires-v1-{scale}x.asr"),
                (f"anires_v2_{scale}x", v2 / f"experiments/releases/v2/anires-v2-{scale}x-dists_lpips.asr"),
            ]:
                out_mp4 = tmp / f"out_{tag}.mkv"
                r = _bench_native(anires_bin, mpath, in_mp4, out_mp4, w, h, frames=180)
                out["native_throughput"][f"{scale}x"][tag] = r
                print(f"  {tag:<16} {w}x{h}->4K | bench={r['bench_median_ms']} ms ({r['bench_fps']} FPS) | E2E={r['e2e_fps_measured']} FPS (reported={r['e2e_fps_reported']})", flush=True)

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nSaved {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
