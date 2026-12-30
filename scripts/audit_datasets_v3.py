"""Comprehensive audit for Enhance Everything / Zarxrax / HFA2k / TrueScale v2 datasets.

Checks:
- Eval contamination (filename keywords + dhash64 Hamming <= 6 vs frozen-evaluation.jsonl)
  and optional quarantine (--quarantine moves flagged files to _excluded_eval/).
- Cross-dataset duplicate overlap (dhash64 Hamming <= 4 vs celanime-v1, berserk, makoto-shinkai, and siblings).
- Pair count, resolution distribution, scale ratio, integer/subpixel alignment, luma/chroma shift,
  Laplacian high-frequency / flat-grain energy, corruption count, and Western vs anime title breakdown.
"""

from __future__ import annotations

import argparse
import collections
import json
import math
from pathlib import Path
import random
import re
import shutil

import numpy as np
from PIL import Image

IMG_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
EVAL_KEYWORDS = ("sol_levante", "sol-levante", "sollevante", "evangelion", "eva_", "eva-", "edgerunner", "cyberpunk")
WESTERN_KEYWORDS = (
    "disney", "looney", "tom", "jerry", "pooh", "simpson", "futurama", "pixar", "dreamworks",
    "batman", "superman", "spider", "avatar", "korra", "scooby", "flintstone", "jetson",
    "snow_white", "cinderella", "bambi", "pinocchio", "fantasia", "dumbo", "aladdin", "lion_king",
    "mulan", "tarzan", "hercules", "shrek", "spongebob", "adventure_time", "gravity_falls",
    "steven_universe", "rick_and_morty", "bojack", "arcane", "invincible", "castlevania",
    "warner", "mgm", "fleischer", "hanna", "barbera", "donald", "mickey", "bugs", "daffy",
    "peanuts", "garfield", "popeye", "pink_panther", "powerpuff", "dexter", "samurai_jack",
    "tmnt", "gargoyles", "animaniacs", "tiny_toon", "chip", "duck_tales", "ducktales",
    "akira",  # note: checked separately below — keep anime explicitly listed
)
WESTERN_KEYWORDS = tuple(k for k in WESTERN_KEYWORDS if k != "akira")


def dhash64(img: Image.Image) -> int:
    arr = np.asarray(img.convert("L").resize((9, 8), Image.Resampling.BILINEAR), dtype=np.int16)
    bits = (arr[:, 1:] > arr[:, :-1]).flatten()
    val = 0
    for b in bits:
        val = (val << 1) | int(b)
    return val


def hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def rgb_to_y(arr: np.ndarray) -> np.ndarray:
    return 0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a - b) ** 2))
    return 99.0 if mse == 0.0 else 10.0 * math.log10((255.0 ** 2) / mse)


def title_prefix(name: str) -> str:
    stem = Path(name).stem
    m = re.match(r"^([A-Za-z][A-Za-z0-9_'\-. ]{1,30}?)(?:__|_frame|_\d+|-\d+|\s+\d+|\s*\()", stem)
    if m:
        return m.group(1).strip(" _-").lower()
    return stem[:16].lower()


def classify_western(label: str) -> bool:
    low = label.lower()
    return any(k in low for k in WESTERN_KEYWORDS)


def load_eval_hashes(manifest: Path, corpus_root: Path) -> list[tuple[str, int]]:
    out = []
    for line in manifest.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if "dhash" in r:
            dh = int(r["dhash"], 16)
        else:
            p = corpus_root / r["files"][len(r["files"]) // 2]
            if not p.exists():
                continue
            dh = dhash64(Image.open(p))
        out.append((r["title"], dh))
    return out


def build_ref_hashes(root: Path, max_n: int = 300) -> set[int]:
    if not root.exists():
        return set()
    imgs = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXTS and "_excluded_eval" not in p.parts)
    if not imgs:
        return set()
    rng = random.Random(42)
    sample = rng.sample(imgs, min(max_n, len(imgs)))
    out = set()
    for p in sample:
        try:
            with Image.open(p) as im:
                out.add(dhash64(im))
        except Exception:
            continue
    return out


def find_pairs(root: Path) -> tuple[list[tuple[Path, Path]], list[Path]]:
    imgs = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXTS and "_excluded_eval" not in p.parts)
    lr_map, hr_map = {}, {}
    for p in imgs:
        parts = [s.lower() for s in p.relative_to(root).parts[:-1]]
        if any(s in {"lr", "low", "lq", "lowres", "dvd", "input", "source", "lr_2x", "lr_4x", "2x_lr", "4x_lr", "x2", "x4"} or re.search(r"\b(lr|lq|low)\b", s) for s in parts):
            lr_map[p.stem] = p
        elif any(s in {"hr", "high", "gt", "highres", "bd", "bluray", "target", "hr_2x", "hr_4x"} or re.search(r"\b(hr|gt|high)\b", s) for s in parts):
            hr_map[p.stem] = p
    common = sorted(set(lr_map) & set(hr_map))
    if common:
        return [(lr_map[k], hr_map[k]) for k in common], imgs
    return [], imgs


def best_shift(lr_y: np.ndarray, hr_y_down: np.ndarray, rad: int = 3) -> tuple[int, int, float]:
    h, w = lr_y.shape
    best = (0, 0, -1e9)
    for dy in range(-rad, rad + 1):
        for dx in range(-rad, rad + 1):
            a = lr_y[max(0, dy) : h + min(0, dy), max(0, dx) : w + min(0, dx)]
            b = hr_y_down[max(0, -dy) : h + min(0, -dy), max(0, -dx) : w + min(0, -dx)]
            p = psnr(a, b)
            if p > best[2]:
                best = (dx, dy, p)
    return best


def audit_dataset(
    name: str,
    root: Path,
    eval_hashes: list[tuple[str, int]],
    ref_hashes: dict[str, set[int]],
    *,
    quarantine: bool = False,
    max_sample: int = 60,
) -> tuple[dict, set[int]]:
    if not root.exists():
        return {"name": name, "status": "missing"}, set()
    pairs, imgs = find_pairs(root)
    if not imgs:
        return {"name": name, "status": "empty"}, set()

    # Full filename eval keyword scan
    kw_flagged: list[Path] = []
    for p in imgs:
        low = str(p.relative_to(root)).lower()
        if any(k in low for k in EVAL_KEYWORDS):
            kw_flagged.append(p)
    if quarantine and kw_flagged:
        qdir = root / "_excluded_eval"
        for p in kw_flagged:
            rel = p.relative_to(root)
            dst = qdir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(p), str(dst))
        # Re-scan after quarantine
        pairs, imgs = find_pairs(root)

    # Title prefix breakdown
    scan_paths = [hp for _, hp in pairs] if pairs else imgs
    title_counts = collections.Counter(title_prefix(p.name) for p in scan_paths)
    western_titles = {t: c for t, c in title_counts.items() if classify_western(t)}
    western_frac = sum(western_titles.values()) / max(1, len(scan_paths))

    rng = random.Random(86)
    res_counts = collections.Counter()
    corrupt = 0
    flat = 0
    dhash_flagged = []
    min_eval_ham = 64
    cross_dups = collections.Counter()
    sampled_hashes: set[int] = set()
    lap_hr_list, flat_grain_hr, flat_grain_lr = [], [], []
    scale_ratios = collections.Counter()
    shifts = collections.Counter()
    psnrs, luma_diffs, chroma_diffs, edge_ratios = [], [], [], []

    if pairs:
        sample = rng.sample(pairs, min(max_sample, len(pairs)))
        for lp, hp in sample:
            try:
                il = Image.open(lp).convert("RGB")
                ih = Image.open(hp).convert("RGB")
                al = np.asarray(il, dtype=np.float32)
                ah = np.asarray(ih, dtype=np.float32)
            except Exception:
                corrupt += 1
                continue
            lw, lh = il.size
            hw, hh = ih.size
            res_counts[f"{lw}x{lh}->{hw}x{hh}"] += 1
            sr = round(hw / max(1, lw), 3)
            scale_ratios[sr] += 1
            if ah.std() < 5.0:
                flat += 1
            dh = dhash64(ih)
            sampled_hashes.add(dh)
            for etitle, edh in eval_hashes:
                hdist = hamming(dh, edh)
                min_eval_ham = min(min_eval_ham, hdist)
                if hdist <= 6:
                    dhash_flagged.append((hp.name, etitle, hdist))
                    if quarantine and hp.exists():
                        for target in (lp, hp):
                            dst = root / "_excluded_eval" / target.relative_to(root)
                            dst.parent.mkdir(parents=True, exist_ok=True)
                            shutil.move(str(target), str(dst))
                    break
            for rname, rset in ref_hashes.items():
                if any(hamming(dh, rh) <= 4 for rh in rset):
                    cross_dups[rname] += 1

            yh = rgb_to_y(ah)
            lap_h = np.abs(yh[1:-1, 1:-1] * 4.0 - yh[:-2, 1:-1] - yh[2:, 1:-1] - yh[1:-1, :-2] - yh[1:-1, 2:])
            lap_hr_list.append(float(lap_h.mean()))
            if sr in (2.0, 4.0):
                ih_down = ih.resize((lw, lh), Image.Resampling.BICUBIC)
                ad = np.asarray(ih_down, dtype=np.float32)
                yl = rgb_to_y(al)
                yd = rgb_to_y(ad)
                dx, dy, bp = best_shift(yl, yd, rad=3)
                shifts[f"({dx},{dy})"] += 1
                psnrs.append(bp)
                luma_diffs.append(float((yl - yd).mean()))
                cb_l, cr_l = al[..., 2] - yl, al[..., 0] - yl
                cb_d, cr_d = ad[..., 2] - yd, ad[..., 0] - yd
                chroma_diffs.append(float(0.5 * (np.abs(cb_l - cb_d).mean() + np.abs(cr_l - cr_d).mean())))
                gx_h = np.abs(np.diff(yd, axis=1)).mean()
                gx_l = np.abs(np.diff(yl, axis=1)).mean()
                if gx_l > 0.5:
                    edge_ratios.append(float(gx_h / gx_l))
                # Flat-region grain proxy (align masks to Laplacian interior [H-2, W-2])
                flat_m = np.abs(np.diff(yh[1:-1, :-1], axis=1)) < 2.0
                if flat_m.sum() > 200:
                    flat_grain_hr.append(float(lap_h[flat_m].mean()))
                lap_l = np.abs(yl[1:-1, 1:-1] * 4.0 - yl[:-2, 1:-1] - yl[2:, 1:-1] - yl[1:-1, :-2] - yl[1:-1, 2:])
                flat_ml = np.abs(np.diff(yl[1:-1, :-1], axis=1)) < 2.0
                if flat_ml.sum() > 200:
                    flat_grain_lr.append(float(lap_l[flat_ml].mean()))
    else:
        sample = rng.sample(imgs, min(max_sample, len(imgs)))
        for p in sample:
            try:
                im = Image.open(p).convert("RGB")
                arr = np.asarray(im, dtype=np.float32)
            except Exception:
                corrupt += 1
                continue
            res_counts[f"{im.size[0]}x{im.size[1]}"] += 1
            if arr.std() < 5.0:
                flat += 1
            dh = dhash64(im)
            sampled_hashes.add(dh)
            for etitle, edh in eval_hashes:
                hdist = hamming(dh, edh)
                min_eval_ham = min(min_eval_ham, hdist)
                if hdist <= 6:
                    dhash_flagged.append((p.name, etitle, hdist))
                    if quarantine and p.exists():
                        dst = root / "_excluded_eval" / p.relative_to(root)
                        dst.parent.mkdir(parents=True, exist_ok=True)
                        shutil.move(str(p), str(dst))
                    break
            for rname, rset in ref_hashes.items():
                if any(hamming(dh, rh) <= 4 for rh in rset):
                    cross_dups[rname] += 1
            y = rgb_to_y(arr)
            lap = np.abs(y[1:-1, 1:-1] * 4.0 - y[:-2, 1:-1] - y[2:, 1:-1] - y[1:-1, :-2] - y[1:-1, 2:])
            lap_hr_list.append(float(lap.mean()))

    report = {
        "name": name,
        "kind": "paired" if pairs else "hr_frames",
        "total_images": len(imgs),
        "total_pairs": len(pairs),
        "eval_keyword_flagged": len(kw_flagged),
        "eval_keyword_examples": [str(p.relative_to(root)) for p in kw_flagged[:5]],
        "eval_dhash_flagged_in_sample": len(dhash_flagged),
        "eval_dhash_examples": dhash_flagged[:5],
        "min_eval_hamming": int(min_eval_ham),
        "cross_dataset_dups_in_sample": dict(cross_dups),
        "western_fraction_est": round(western_frac, 3),
        "top_titles": dict(title_counts.most_common(12)),
        "western_titles": dict(collections.Counter(western_titles).most_common(10)),
        "sampled": len(sample),
        "corrupt": corrupt,
        "flat": flat,
        "resolutions": dict(res_counts.most_common(6)),
        "laplacian_hf_hr_mean": round(float(np.mean(lap_hr_list)), 3) if lap_hr_list else None,
    }
    if pairs:
        report.update({
            "scale_ratios": dict(scale_ratios.most_common(6)),
            "shifts": dict(shifts.most_common(6)),
            "psnr_lr_vs_bicubic_hr": round(float(np.mean(psnrs)), 3) if psnrs else None,
            "luma_diff_mean": round(float(np.mean(luma_diffs)), 3) if luma_diffs else None,
            "chroma_diff_mean": round(float(np.mean(chroma_diffs)), 3) if chroma_diffs else None,
            "edge_grad_ratio_hr_lr": round(float(np.mean(edge_ratios)), 3) if edge_ratios else None,
            "flat_grain_hr": round(float(np.mean(flat_grain_hr)), 3) if flat_grain_hr else None,
            "flat_grain_lr": round(float(np.mean(flat_grain_lr)), 3) if flat_grain_lr else None,
        })
    return report, sampled_hashes


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ext-root", type=Path, required=True)
    parser.add_argument("--eval-manifest", type=Path, required=True)
    parser.add_argument("--corpus-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--quarantine", action="store_true")
    parser.add_argument("--only", nargs="*", default=None)
    args = parser.parse_args()

    eval_hashes = load_eval_hashes(args.eval_manifest, args.corpus_root)
    print(f"Loaded {len(eval_hashes)} frozen eval dhashes")

    ref_hashes = {
        "celanime-v1": build_ref_hashes(args.ext_root / "celanime-v1" / "train" / "hr", max_n=400),
        "berserk": build_ref_hashes(args.ext_root / "berserk-paired" / "Berserk" / "HR", max_n=300),
        "makoto-shinkai": build_ref_hashes(args.ext_root / "makoto-shinkai", max_n=300),
    }

    targets = [
        ("modern-animation-1080-v3", args.ext_root / "modern-animation-1080-v3"),
        ("classic-animation", args.ext_root / "classic-animation"),
        ("hfa2k", args.ext_root / "hfa2k"),
        ("hfa2k-ludvae", args.ext_root / "hfa2k-ludvae"),
        ("truescale-v2", args.ext_root / "truescale-v2"),
    ]
    if args.only:
        targets = [(n, p) for n, p in targets if n in args.only]

    results = {}
    if args.out.exists():
        results = json.loads(args.out.read_text())

    for name, path in targets:
        print(f"Auditing {name} ({path})...", flush=True)
        rep, sh = audit_dataset(name, path, eval_hashes, ref_hashes, quarantine=args.quarantine)
        results[name] = rep
        if sh:
            ref_hashes[name] = sh
        print(f"  {name}: kind={rep.get('kind')} imgs={rep.get('total_images')} pairs={rep.get('total_pairs')} "
              f"kw_flag={rep.get('eval_keyword_flagged')} dhash_flag={rep.get('eval_dhash_flagged_in_sample')} "
              f"min_ham={rep.get('min_eval_hamming')} west={rep.get('western_fraction_est')} "
              f"corrupt={rep.get('corrupt')} hf={rep.get('laplacian_hf_hr_mean')}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2) + "\n")
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
