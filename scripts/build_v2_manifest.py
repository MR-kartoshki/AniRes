"""Build unified AniRes v2 HR online-training manifest combining anime sequences + illustrations + curated external HR anime sets.

External HR anime sets (eval-decontaminated, Western-excluded):
- makoto-shinkai
- modern-animation-1080-v3 (curated-manifest.json anime_files only)
- classic-animation (curated-manifest.json anime_files only, natural film grain)
- hfa2k (512x512 high-frequency anime tiles)

Creates a symlink `external_hr -> <ext-root>` inside `<corpus-root>` so `online_data.py` resolves
every row relative to `--corpus-root` with zero absolute paths in the manifest.
"""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path
import re

import numpy as np
from PIL import Image

IMG_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
EVAL_KEYWORDS = ("sol_levante", "sol-levante", "sollevante", "evangelion", "eva_", "eva-", "edgerunner", "cyberpunk")


def dhash64(img: Image.Image) -> int:
    arr = np.asarray(img.convert("L").resize((9, 8), Image.Resampling.BILINEAR), dtype=np.int16)
    bits = (arr[:, 1:] > arr[:, :-1]).flatten()
    val = 0
    for b in bits:
        val = (val << 1) | int(b)
    return val


def hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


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


def collect_external_entries(ext_root: Path, eval_hashes: list[tuple[str, int]]) -> tuple[list[dict], dict]:
    sources: list[tuple[str, str, list[Path], str]] = []

    ms_dir = ext_root / "makoto-shinkai"
    if ms_dir.exists():
        files = sorted(p for p in ms_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXTS and "_excluded_eval" not in p.parts)
        sources.append(("makoto-shinkai", "painted", files, "makoto-shinkai"))

    for ds_name, style in (("modern-animation-1080-v3", "modern-anime"), ("classic-animation", "cel-grain")):
        ds_dir = ext_root / ds_name
        man = ds_dir / "curated-manifest.json"
        if man.exists():
            data = json.loads(man.read_text())
            files = [ds_dir / rel for rel in data["anime_files"] if (ds_dir / rel).exists()]
            sources.append((ds_name, style, files, ds_name))

    hfa_dir = ext_root / "hfa2k" / "hfa2k"
    if not hfa_dir.exists():
        hfa_dir = ext_root / "hfa2k"
    if hfa_dir.exists():
        files = sorted(p for p in hfa_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXTS and "_excluded_eval" not in p.parts)
        sources.append(("hfa2k", "high-freq-anime", files, "hfa2k"))

    rows: list[dict] = []
    stats: dict[str, dict] = {}
    for title_group, style, files, origin in sources:
        kept = 0
        skipped_kw = 0
        skipped_dhash = 0
        skipped_small = 0
        skipped_corrupt = 0
        for p in files:
            low = str(p.relative_to(ext_root)).lower()
            if any(k in low for k in EVAL_KEYWORDS):
                skipped_kw += 1
                continue
            try:
                with Image.open(p) as im:
                    w, h = im.size
                    if min(w, h) < 512:
                        skipped_small += 1
                        continue
                    dh = dhash64(im)
            except Exception:
                skipped_corrupt += 1
                continue
            if any(hamming(dh, edh) <= 6 for _, edh in eval_hashes):
                skipped_dhash += 1
                continue
            rel = str(Path("external_hr") / p.relative_to(ext_root))
            sub = re.sub(r"\d+$", "", p.stem).lower() or title_group
            rows.append({
                "id": f"{origin}:{p.stem}",
                "origin": origin,
                "title": title_group,
                "sub_title": sub,
                "style": style,
                "split": "train",
                "files": [rel],
                "width": int(w),
                "height": int(h),
                "dhash": f"{dh:016x}",
                "use": "private research",
            })
            kept += 1
        stats[origin] = {
            "candidates": len(files),
            "kept": kept,
            "skipped_kw": skipped_kw,
            "skipped_dhash": skipped_dhash,
            "skipped_small": skipped_small,
            "skipped_corrupt": skipped_corrupt,
        }
        print(f"  {origin}: kept={kept}/{len(files)} (kw={skipped_kw}, dhash={skipped_dhash}, small={skipped_small}, corrupt={skipped_corrupt})", flush=True)
    return rows, stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-manifest", type=Path, required=True)
    parser.add_argument("--corpus-root", type=Path, required=True)
    parser.add_argument("--ext-root", type=Path, required=True)
    parser.add_argument("--eval-manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--summary-out", type=Path, required=True)
    args = parser.parse_args()

    # Ensure symlink corpus_root/external_hr -> ext_root
    link = args.corpus_root / "external_hr"
    if not link.exists() and not link.is_symlink():
        link.symlink_to(args.ext_root.resolve())
        print(f"Created symlink {link} -> {args.ext_root.resolve()}")
    elif link.is_symlink() and link.resolve() != args.ext_root.resolve():
        raise RuntimeError(f"Symlink {link} points to {link.resolve()}, expected {args.ext_root.resolve()}")

    eval_hashes = load_eval_hashes(args.eval_manifest, args.corpus_root)
    print(f"Loaded {len(eval_hashes)} eval dhashes")

    base_rows = [json.loads(line) for line in args.base_manifest.read_text().splitlines() if line.strip()]
    base_titles = collections.Counter(r.get("title", "unknown") for r in base_rows)
    print(f"Base manifest: {len(base_rows)} rows ({len(base_titles)} titles)")

    ext_rows, ext_stats = collect_external_entries(args.ext_root, eval_hashes)
    all_rows = base_rows + ext_rows

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as f:
        for r in all_rows:
            f.write(json.dumps(r) + "\n")

    summary = {
        "base_rows": len(base_rows),
        "external_hr_rows": len(ext_rows),
        "total_rows": len(all_rows),
        "external_stats": ext_stats,
        "titles_total": len(collections.Counter(r.get("title", "unknown") for r in all_rows)),
        "eval_hashes_checked": len(eval_hashes),
        "note": "hfa2k tiles are 512x512 so eligible for crop=128 at 2x/3x and crop=96 at 4x (side=(crop+32)*scale)",
    }
    args.summary_out.parent.mkdir(parents=True, exist_ok=True)
    args.summary_out.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Wrote {len(all_rows)} rows to {args.out}")
    print(f"Wrote summary to {args.summary_out}")


if __name__ == "__main__":
    main()
