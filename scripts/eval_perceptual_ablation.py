"""Evaluate perceptual loss ablation checkpoints on controlled CRF22/28, real-paired, and temporal suites."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from anires.external_data import evaluate_temporal_consistency, paired_tile_keys
from anires.perceptual_metrics import PerceptualEvaluator
from anires.train_v2 import load_or_build_val_set
from anires.v2_models import build_v2_model
from scripts.eval_perceptual_blind import pick_detail_crop, run_pytorch_batch, score_set


def _load_model(ckpt_path: Path, device: torch.device) -> torch.nn.Module:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    arch = ckpt["arch"]
    edge_rep = bool(ckpt.get("edge_rep", False))
    scales = tuple(ckpt.get("scales", (2,)))
    model = build_v2_model(arch, scales=scales, edge_rep=edge_rep)
    model.load_state_dict(ckpt.get("ema", ckpt.get("model", ckpt)))
    return model.to(device).eval()


def _save_strip(
    tiles: list[tuple[str, np.ndarray]], out_path: Path, crop_box: tuple[int, int, int, int]
) -> None:
    x0, y0, x1, y1 = crop_box
    w, h = x1 - x0, y1 - y0
    pad = 4
    header = 24
    canvas = Image.new("RGB", (len(tiles) * (w + pad) - pad, h + header), (18, 18, 22))
    draw = ImageDraw.Draw(canvas)
    for i, (label, arr) in enumerate(tiles):
        crop = Image.fromarray(arr[y0:y1, x0:x1])
        ox = i * (w + pad)
        canvas.paste(crop, (ox, header))
        draw.text((ox + 6, 6), label, fill=(240, 240, 245))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models", nargs="+", required=True, help="name=path pairs")
    ap.add_argument("--eval-manifest", type=Path, required=True)
    ap.add_argument("--corpus-root", type=Path, required=True)
    ap.add_argument("--cel-root", type=Path, required=True)
    ap.add_argument("--berserk-root", type=Path, required=True)
    ap.add_argument("--scale", type=int, default=2)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--out-crops", type=Path, required=True)
    ap.add_argument("--ref-json", type=Path, default=None, help="Optional eval-perceptual-vs-animejanai.json for reference anchor")
    args = ap.parse_args()

    device = torch.device("cuda")
    peval = PerceptualEvaluator(device=device)
    s = args.scale

    print("Loading evaluation sets...", flush=True)
    val22 = load_or_build_val_set(args.eval_manifest, args.corpus_root, s, max_per_title=8, crf=22, crop_hr=1024)
    val28 = load_or_build_val_set(args.eval_manifest, args.corpus_root, s, max_per_title=4, crf=28, crop_hr=1024)

    def _unpack(vs):
        return (
            [lr[0].permute(1, 2, 0).numpy() for _, lr, _ in vs],
            [hr[0].permute(1, 2, 0).numpy() for _, _, hr in vs],
        )

    lr22, hr22 = _unpack(val22)
    lr28, hr28 = _unpack(val28)

    cel_pairs = paired_tile_keys(args.cel_root, split="val")[:200]
    lr_cel = [np.asarray(Image.open(lp).convert("RGB"), dtype=np.uint8) for lp, _ in cel_pairs]
    hr_cel = [np.asarray(Image.open(hp).convert("RGB"), dtype=np.uint8) for _, hp in cel_pairs]

    ber_pairs = paired_tile_keys(args.berserk_root, split="flat")[-100:]
    lr_ber = [np.asarray(Image.open(lp).convert("RGB"), dtype=np.uint8) for lp, _ in ber_pairs]
    hr_ber = [np.asarray(Image.open(hp).convert("RGB"), dtype=np.uint8) for _, hp in ber_pairs]

    items: list[tuple[str, Path]] = []
    for spec in args.models:
        name, path_s = spec.split("=", 1)
        items.append((name, Path(path_s)))

    results: dict[str, dict] = {
        "controlled_crf22": {},
        "controlled_crf28": {},
        "celanime_val200": {},
        "berserk_val100": {},
        "temporal": {},
        "delta_vs_first": {},
    }

    if args.ref_json and args.ref_json.exists():
        ref = json.loads(args.ref_json.read_text())
        for key in ("controlled_crf22", "controlled_crf28", "celanime_val200", "berserk_val100"):
            if key in ref and "animejanai_v31_bal" in ref[key]:
                results[key]["ref_animejanai_v31_bal"] = ref[key]["animejanai_v31_bal"]
            if key in ref and "anires_v1_2x" in ref[key]:
                results[key]["ref_anires_v1_2x"] = ref[key]["anires_v1_2x"]

    strip_22: dict[str, np.ndarray] = {}
    strip_ber: dict[str, np.ndarray] = {}
    strip_28: dict[str, np.ndarray] = {}
    idx22 = 16  # sol-levante high-detail sample
    idx28 = 4   # evangelion hard compression sample
    idx_ber = 25

    for name, ckpt_path in items:
        print(f"\nEvaluating {name} ({ckpt_path})...", flush=True)
        model = _load_model(ckpt_path, device)
        p22 = run_pytorch_batch(model, lr22, s, device)
        p28 = run_pytorch_batch(model, lr28, s, device)
        p_cel = run_pytorch_batch(model, lr_cel, s, device)
        p_ber = run_pytorch_batch(model, lr_ber, s, device)
        t_ev = evaluate_temporal_consistency(model, args.eval_manifest, args.corpus_root, s, device, max_seqs=12)

        results["controlled_crf22"][name] = score_set(p22, hr22, peval, border=72 * s)
        results["controlled_crf28"][name] = score_set(p28, hr28, peval, border=72 * s)
        results["celanime_val200"][name] = score_set(p_cel, hr_cel, peval, border=16 * s)
        results["berserk_val100"][name] = score_set(p_ber, hr_ber, peval, border=16 * s)
        results["temporal"][name] = t_ev

        strip_22[name] = p22[idx22]
        strip_28[name] = p28[idx28]
        strip_ber[name] = p_ber[idx_ber]

        c22 = results["controlled_crf22"][name]
        c28 = results["controlled_crf28"][name]
        cc = results["celanime_val200"][name]
        cb = results["berserk_val100"][name]
        print(
            f"  CRF22: PSNR={c22['rgb_psnr']:.3f} SSIM={c22['y_ssim']:.4f} LPIPSv={c22['lpips_vgg']:.4f} DISTS={c22['dists']:.4f} Edge={c22['edge_mae']:.5f} Chroma={c22['chroma_mae']:.5f}\n"
            f"  CRF28: PSNR={c28['rgb_psnr']:.3f} LPIPSv={c28['lpips_vgg']:.4f} DISTS={c28['dists']:.4f}\n"
            f"  Cel  : PSNR={cc['rgb_psnr']:.3f} LPIPSv={cc['lpips_vgg']:.4f} DISTS={cc['dists']:.4f}\n"
            f"  Ber  : PSNR={cb['rgb_psnr']:.3f} LPIPSv={cb['lpips_vgg']:.4f} DISTS={cb['dists']:.4f}\n"
            f"  Temp : {t_ev['static_temporal_mae']:.6f}",
            flush=True,
        )
        del model
        torch.cuda.empty_cache()

    # Save 384x384 high-detail comparison strips (GT + all evaluated arms)
    args.out_crops.mkdir(parents=True, exist_ok=True)
    for tag, hr_img, preds_map in [
        ("crf22_sollevante", hr22[idx22], strip_22),
        ("crf28_evangelion", hr28[idx28], strip_28),
        ("berserk_grainy", hr_ber[idx_ber], strip_ber),
    ]:
        x0, y0 = pick_detail_crop(hr_img, size=384)
        tiles = [("GT", hr_img)] + [(n, preds_map[n]) for n, _ in items]
        _save_strip(tiles, args.out_crops / f"{tag}.png", (x0, y0, x0 + 384, y0 + 384))

    # Pairwise MAD between P0 (first arm) and each arm
    base_name = items[0][0]
    for n, _ in items[1:]:
        results["delta_vs_first"][n] = {
            "crf22_mad_255": round(float(np.abs(strip_22[n].astype(np.float32) - strip_22[base_name].astype(np.float32)).mean()), 3),
            "berserk_mad_255": round(float(np.abs(strip_ber[n].astype(np.float32) - strip_ber[base_name].astype(np.float32)).mean()), 3),
            "crf22_lpips_vgg_delta": round(results["controlled_crf22"][n]["lpips_vgg"] - results["controlled_crf22"][base_name]["lpips_vgg"], 5),
            "crf22_dists_delta": round(results["controlled_crf22"][n]["dists"] - results["controlled_crf22"][base_name]["dists"], 5),
            "berserk_dists_delta": round(results["berserk_val100"][n]["dists"] - results["berserk_val100"][base_name]["dists"], 5),
            "temp_delta": round(results["temporal"][n]["static_temporal_mae"] - results["temporal"][base_name]["static_temporal_mae"], 6),
        }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nSaved {args.out_json} and strips in {args.out_crops}", flush=True)


if __name__ == "__main__":
    main()
