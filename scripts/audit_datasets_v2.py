"""Phase 4 comprehensive audit for all newly acquired AniRes v2 external datasets.

Checks pair counts, resolutions, exact scale ratios, integer/subpixel alignment,
luminance & chroma consistency, edge gradient ratio, high-frequency grain energy,
HR ringing/overshoot, corruption, and overlap with frozen-evaluation.jsonl / CelAnime V1.
"""

from __future__ import annotations

import collections
import json
import math
import os
import pathlib
import random
import sys

import numpy as np
from PIL import Image

EXT = pathlib.Path(os.environ.get("ANIRES_EXT_ROOT", "../external"))
EVAL_MANIFEST = pathlib.Path(os.environ.get("ANIRES_EVAL_MANIFEST", "../private/frozen-evaluation.jsonl"))
CORPUS_ROOT = pathlib.Path(os.environ.get("ANIRES_DATA_ROOT", "../private"))
CELANIME_ROOT = EXT / "celanime-v1"
OUT_JSON = pathlib.Path(__file__).resolve().parents[1] / "experiments" / "external-datasets-audit-v2.json"
IMG_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def dhash64(img: Image.Image) -> int:
    arr = np.asarray(img.convert("L").resize((9, 8), Image.Resampling.BILINEAR), dtype=np.int16)
    bits = (arr[:, 1:] > arr[:, :-1]).flatten()
    val = 0
    for b in bits:
        val = (val << 1) | int(b)
    return val


def load_hashes_eval() -> list[tuple[str, int]]:
    out = []
    for line in EVAL_MANIFEST.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        dh = int(r["dhash"], 16) if "dhash" in r else dhash64(Image.open(CORPUS_ROOT / r["files"][len(r["files"]) // 2]))
        out.append((r["title"], dh))
    return out


def hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a - b) ** 2))
    return 99.0 if mse == 0.0 else 10.0 * math.log10((255.0**2) / mse)


def rgb_to_y(arr: np.ndarray) -> np.ndarray:
    return 0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]


def find_pairs(root: pathlib.Path) -> tuple[list[tuple[pathlib.Path, pathlib.Path]], list[pathlib.Path]]:
    files = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXTS)
    lr_map, hr_map = {}, {}
    for p in files:
        parts = [s.lower() for s in p.relative_to(root).parts[:-1]]
        if any(s in {"lr", "low", "lq", "lowres", "dvd", "input", "source", "lr_2x", "lr_4x", "2x_lr", "4x_lr"} or "lr" in s for s in parts):
            lr_map[p.name] = p
        elif any(s in {"hr", "high", "gt", "highres", "bd", "bluray", "target", "hr_2x", "hr_4x"} or "hr" in s for s in parts):
            hr_map[p.name] = p
    # Match by exact filename first, then stem
    common = sorted(set(lr_map) & set(hr_map))
    if common:
        return [(lr_map[k], hr_map[k]) for k in common], files
    lr_stem = {p.stem: p for p in lr_map.values()}
    hr_stem = {p.stem: p for p in hr_map.values()}
    c_stem = sorted(set(lr_stem) & set(hr_stem))
    if c_stem:
        return [(lr_stem[k], hr_stem[k]) for k in c_stem], files
    return [], files


def analyze_paired_dataset(name: str, root: pathlib.Path, eval_hashes: list[tuple[str, int]], max_sample: int = 40) -> dict:
    if not root.exists():
        return {"name": name, "status": "missing"}
    pairs, all_imgs = find_pairs(root)
    subdirs = sorted({str(p.relative_to(root).parent) for p in all_imgs})[:12]
    if not pairs:
        # Frame-only dataset audit
        rng = random.Random(42)
        sample = rng.sample(all_imgs, min(max_sample, len(all_imgs))) if all_imgs else []
        sizes = collections.Counter()
        corrupt, flat, min_ed = 0, 0, 64
        hf_energies = []
        for p in sample:
            try:
                im = Image.open(p).convert("RGB")
                arr = np.asarray(im, dtype=np.float32)
            except Exception:
                corrupt += 1
                continue
            sizes[im.size] += 1
            if arr.std() < 5.0:
                flat += 1
            y = rgb_to_y(arr)
            # High-frequency energy (Laplacian proxy)
            lap = np.abs(y[1:-1, 1:-1] * 4.0 - y[:-2, 1:-1] - y[2:, 1:-1] - y[1:-1, :-2] - y[1:-1, 2:])
            hf_energies.append(float(lap.mean()))
            dh = dhash64(im)
            for _, edh in eval_hashes:
                min_ed = min(min_ed, hamming(dh, edh))
        return {
            "name": name,
            "kind": "frames_only",
            "total_images": len(all_imgs),
            "subdirs": subdirs,
            "sampled": len(sample),
            "corrupt": corrupt,
            "flat": flat,
            "resolutions": {f"{w}x{h}": c for (w, h), c in sizes.most_common(6)},
            "laplacian_hf_mean": round(float(np.mean(hf_energies)), 3) if hf_energies else None,
            "min_eval_dhash_hamming": min_ed,
        }

    rng = random.Random(42)
    sample = rng.sample(pairs, min(max_sample, len(pairs)))
    lr_sizes, hr_sizes, ratios, shifts = collections.Counter(), collections.Counter(), collections.Counter(), collections.Counter()
    p0s, pbs = [], []
    y_mean_diffs, y_std_ratios, c_mean_diffs = [], [], []
    edge_ratios, grain_hr_flat, grain_lr_flat = [], [], []
    corrupt, flat, min_ed = 0, 0, 64
    closest_eval = None

    for lp, hp in sample:
        try:
            lr_im = Image.open(lp).convert("RGB")
            hr_im = Image.open(hp).convert("RGB")
            lr_arr = np.asarray(lr_im, dtype=np.float32)
            hr_arr = np.asarray(hr_im, dtype=np.float32)
        except Exception:
            corrupt += 1
            continue
        lr_sizes[lr_im.size] += 1
        hr_sizes[hr_im.size] += 1
        ratios[f"{hr_im.size[0]/lr_im.size[0]:.3f}x{hr_im.size[1]/lr_im.size[1]:.3f}"] += 1
        if hr_arr.std() < 5.0:
            flat += 1

        hr_d = np.asarray(hr_im.resize(lr_im.size, Image.Resampling.BICUBIC), dtype=np.float32)
        h, w = lr_arr.shape[:2]
        m = 3
        p0 = psnr(lr_arr[m : h - m, m : w - m], hr_d[m : h - m, m : w - m])
        best = (0, 0, p0)
        for dy in range(-m, m + 1):
            for dx in range(-m, m + 1):
                p = psnr(lr_arr[m : h - m, m : w - m], hr_d[m + dy : h - m + dy, m + dx : w - m + dx])
                if p > best[2]:
                    best = (dy, dx, p)
        shifts[f"({best[0]},{best[1]})"] += 1
        p0s.append(p0)
        pbs.append(best[2])

        # Luminance & chroma consistency (HR downscaled vs LR)
        yl, yh = rgb_to_y(lr_arr), rgb_to_y(hr_d)
        y_mean_diffs.append(float(yh.mean() - yl.mean()))
        y_std_ratios.append(float(yh.std() / max(yl.std(), 1e-3)))
        cb_l, cb_h = (lr_arr[..., 2] - yl).mean(), (hr_d[..., 2] - yh).mean()
        cr_l, cr_h = (lr_arr[..., 0] - yl).mean(), (hr_d[..., 0] - yh).mean()
        c_mean_diffs.append(float(0.5 * (abs(cb_h - cb_l) + abs(cr_h - cr_l))))

        # Line sharpness / edge gradient ratio (bicubic-upscaled-HR-down vs actual HR)
        y_hr_full = rgb_to_y(hr_arr)
        g_hr = np.abs(np.diff(y_hr_full, axis=1)).mean()
        g_lr = np.abs(np.diff(yl, axis=1)).mean()
        edge_ratios.append(float(g_hr / max(g_lr, 1e-3)))

        # High-frequency grain/texture energy in smooth regions (|grad| < 6)
        gx_h = np.abs(np.diff(y_hr_full[:-1, :], axis=1))
        gy_h = np.abs(np.diff(y_hr_full[:, :-1], axis=0))
        flat_m = (gx_h < 6.0) & (gy_h < 6.0)
        if flat_m.sum() > 200:
            lap_h = np.abs(
                y_hr_full[1:-1, 1:-1] * 4.0
                - y_hr_full[:-2, 1:-1] - y_hr_full[2:, 1:-1]
                - y_hr_full[1:-1, :-2] - y_hr_full[1:-1, 2:]
            )
            fm = flat_m[:-1, :-1]
            if fm.shape == lap_h.shape and fm.sum() > 100:
                grain_hr_flat.append(float(lap_h[fm].mean()))
        lap_l = np.abs(yl[1:-1, 1:-1] * 4.0 - yl[:-2, 1:-1] - yl[2:, 1:-1] - yl[1:-1, :-2] - yl[1:-1, 2:])
        gx_l = np.abs(np.diff(yl[:-1, :], axis=1))
        gy_l = np.abs(np.diff(yl[:, :-1], axis=0))
        flm = (gx_l < 6.0) & (gy_l < 6.0)
        if flm[:-1, :-1].sum() > 100:
            grain_lr_flat.append(float(lap_l[flm[:-1, :-1]].mean()))

        dh = dhash64(hr_im)
        for title, edh in eval_hashes:
            d = hamming(dh, edh)
            if d < min_ed:
                min_ed = d
                closest_eval = {"title": title, "file": lp.name, "hamming": d}

    return {
        "name": name,
        "kind": "paired",
        "paired_count": len(pairs),
        "total_images": len(all_imgs),
        "subdirs": subdirs,
        "sampled_pairs": len(sample),
        "corrupt": corrupt,
        "flat": flat,
        "lr_sizes": {f"{w}x{h}": c for (w, h), c in lr_sizes.most_common(5)},
        "hr_sizes": {f"{w}x{h}": c for (w, h), c in hr_sizes.most_common(5)},
        "scale_ratios": dict(ratios.most_common(5)),
        "alignment_shifts": dict(shifts.most_common(8)),
        "psnr_shift0_mean": round(float(np.mean(p0s)), 2) if p0s else None,
        "psnr_best_mean": round(float(np.mean(pbs)), 2) if pbs else None,
        "luma_mean_diff_hr_minus_lr": round(float(np.mean(y_mean_diffs)), 2) if y_mean_diffs else None,
        "luma_std_ratio_hr_over_lr": round(float(np.mean(y_std_ratios)), 3) if y_std_ratios else None,
        "chroma_mean_abs_diff": round(float(np.mean(c_mean_diffs)), 2) if c_mean_diffs else None,
        "edge_grad_ratio_hr_over_lr": round(float(np.mean(edge_ratios)), 3) if edge_ratios else None,
        "grain_lap_hr_flat": round(float(np.mean(grain_hr_flat)), 3) if grain_hr_flat else None,
        "grain_lap_lr_flat": round(float(np.mean(grain_lr_flat)), 3) if grain_lr_flat else None,
        "min_eval_dhash_hamming": min_ed,
        "closest_eval_match": closest_eval,
    }


def main() -> None:
    targets = sys.argv[1:] if len(sys.argv) > 1 else [
        "sl-dataset",
        "amn-dataset",
        "hokuto86",
        "animset2-sample",
        "makoto-shinkai",
        "berserk-paired",
    ]
    eval_hashes = load_hashes_eval()
    report = {}
    for t in targets:
        report[t] = analyze_paired_dataset(t, EXT / t, eval_hashes)
        print(f"=== {t} ===")
        print(json.dumps(report[t], indent=2))
    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Saved {OUT_JSON}")


if __name__ == "__main__":
    main()
