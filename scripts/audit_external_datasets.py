"""Audit Slayers-EXE1-window-temporal (local) and CelAnime V1 (remote HTTP Range ZIP).

Checks structure, dimensions, alignment, motion/flat stats, license files, and overlap
against private/frozen-evaluation.jsonl (evangelion, edgerunners, sol-levante).
"""

from __future__ import annotations

import collections
import io
import json
import math
import os
import pathlib
import random
import re
import urllib.request
import zipfile

import numpy as np
from PIL import Image

EVAL_MANIFEST = pathlib.Path(os.environ.get("ANIRES_EVAL_MANIFEST", "../private/frozen-evaluation.jsonl"))
CORPUS_ROOT = pathlib.Path(os.environ.get("ANIRES_DATA_ROOT", "../private"))
SLAYERS_DIR = pathlib.Path(os.environ.get("ANIRES_EXT_ROOT", "../external")) / "slayers-exe1"
CELANIME_URL = os.environ.get("CELANIME_ZIP_URL", "")
OUT_JSON = pathlib.Path(__file__).resolve().parents[1] / "experiments" / "external-datasets-audit.json"


def dhash64(img: Image.Image) -> int:
    arr = np.asarray(img.convert("L").resize((9, 8), Image.Resampling.BILINEAR), dtype=np.int16)
    bits = (arr[:, 1:] > arr[:, :-1]).flatten()
    val = 0
    for b in bits:
        val = (val << 1) | int(b)
    return val


def load_eval_hashes() -> list[tuple[str, int]]:
    out = []
    for line in EVAL_MANIFEST.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        dh = int(r["dhash"], 16) if "dhash" in r else None
        if dh is None:
            p = CORPUS_ROOT / r["files"][len(r["files"]) // 2]
            dh = dhash64(Image.open(p))
        out.append((r["title"], dh))
    return out


def hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def audit_slayers(eval_hashes: list[tuple[str, int]]) -> dict:
    if not SLAYERS_DIR.exists():
        return {"status": "missing"}
    all_files = sorted(p for p in SLAYERS_DIR.rglob("*") if p.is_file())
    meta_files = [str(p.relative_to(SLAYERS_DIR)) for p in all_files if p.suffix.lower() in {".txt", ".md", ".json", ".yaml", ".yml", ".csv", ".license"}]
    img_files = [p for p in all_files if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}]

    # Group by parent directory (each sequence expected to be a folder of 9 frames)
    by_seq: dict[pathlib.Path, list[pathlib.Path]] = collections.defaultdict(list)
    for p in img_files:
        by_seq[p.parent].append(p)

    seq_lens = collections.Counter(len(v) for v in by_seq.values())
    sizes = collections.Counter()
    modes = collections.Counter()
    corrupt = 0
    blank = 0
    motion_maes = []
    exact_dups = 0
    min_eval_dist = 64
    closest_eval = None

    rng = random.Random(42)
    sample_seqs = sorted(by_seq.keys())
    if len(sample_seqs) > 80:
        sample_seqs = rng.sample(sample_seqs, 80)

    for seq_dir in sample_seqs:
        frames = sorted(by_seq[seq_dir])
        prev_arr = None
        for i, fp in enumerate(frames):
            try:
                im = Image.open(fp)
                im.load()
                sizes[im.size] += 1
                modes[im.mode] += 1
                arr = np.asarray(im.convert("RGB"), dtype=np.float32)
            except Exception:
                corrupt += 1
                continue
            if arr.std() < 1.0:
                blank += 1
            if i == len(frames) // 2:
                dh = dhash64(im)
                for title, edh in eval_hashes:
                    d = hamming(dh, edh)
                    if d < min_eval_dist:
                        min_eval_dist = d
                        closest_eval = {"title": title, "seq": str(seq_dir.relative_to(SLAYERS_DIR)), "hamming": d}
            if prev_arr is not None and arr.shape == prev_arr.shape:
                diff = float(np.abs(arr - prev_arr).mean())
                motion_maes.append(diff)
                if diff == 0.0:
                    exact_dups += 1
            prev_arr = arr

    motion_np = np.array(motion_maes, dtype=np.float64) if motion_maes else np.zeros(1)
    top_layout = [str(p.relative_to(SLAYERS_DIR)) for p in img_files[:5]]
    return {
        "status": "ok",
        "total_images": len(img_files),
        "total_sequences": len(by_seq),
        "sequence_lengths": {str(k): v for k, v in sorted(seq_lens.items())},
        "meta_files": meta_files[:20],
        "sample_paths": top_layout,
        "sampled_sequences": len(sample_seqs),
        "resolutions": {f"{w}x{h}": c for (w, h), c in sizes.most_common(10)},
        "modes": dict(modes),
        "corrupt_in_sample": corrupt,
        "blank_in_sample": blank,
        "frame_pairs_checked": len(motion_maes),
        "exact_duplicate_pair_frac": round(exact_dups / max(1, len(motion_maes)), 4),
        "low_motion_pair_frac_lt_1": round(float((motion_np < 1.0).mean()), 4),
        "motion_mae_p10_p50_p90": [round(float(np.percentile(motion_np, q)), 3) for q in (10, 50, 90)],
        "min_eval_dhash_hamming": min_eval_dist,
        "closest_eval_match": closest_eval,
    }


class HttpRangeFile(io.RawIOBase):
    """Minimal seekable read-only file backed by HTTP Range requests."""

    def __init__(self, url: str) -> None:
        self.url = url
        self.pos = 0
        self.bytes_read = 0
        req = urllib.request.Request(url, headers={"Range": "bytes=0-0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            cr = resp.headers.get("Content-Range", "")
            m = re.search(r"/(\d+)$", cr)
            if not m:
                raise RuntimeError(f"Server did not return Content-Range total size: {cr!r}")
            self.size = int(m.group(1))
        # Small read-ahead cache for central directory scanning
        self._cache_start = 0
        self._cache_data = b""

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self.size + offset
        self.pos = max(0, min(self.pos, self.size))
        return self.pos

    def read(self, n: int = -1) -> bytes:
        if self.pos >= self.size:
            return b""
        if n < 0:
            n = self.size - self.pos
        end = min(self.size, self.pos + n)
        if self._cache_start <= self.pos and end <= self._cache_start + len(self._cache_data):
            s = self.pos - self._cache_start
            out = self._cache_data[s : s + (end - self.pos)]
            self.pos = end
            return out
        # Fetch at least 64 KiB for tiny seeks, capped nicely
        fetch_len = max(end - self.pos, 65536)
        fetch_end = min(self.size - 1, self.pos + fetch_len - 1)
        # If reading near EOF (end of central dir), fetch backward window too
        fetch_start = self.pos
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={fetch_start}-{fetch_end}"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = resp.read()
        self.bytes_read += len(data)
        self._cache_start = fetch_start
        self._cache_data = data
        out = data[: end - self.pos]
        self.pos = fetch_start + len(out)
        return out


def _psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a - b) ** 2))
    return 99.0 if mse == 0.0 else 10.0 * math.log10((255.0**2) / mse)


def _best_shift(lr: np.ndarray, hr_down: np.ndarray, max_shift: int = 2) -> tuple[int, int, float, float]:
    h, w = lr.shape[:2]
    m = max_shift
    p0 = _psnr(lr[m : h - m, m : w - m], hr_down[m : h - m, m : w - m])
    best = (0, 0, p0)
    for dy in range(-m, m + 1):
        for dx in range(-m, m + 1):
            p = _psnr(lr[m : h - m, m : w - m], hr_down[m + dy : h - m + dy, m + dx : w - m + dx])
            if p > best[2]:
                best = (dy, dx, p)
    return best[0], best[1], p0, best[2]


def audit_celanime_remote(eval_hashes: list[tuple[str, int]]) -> dict:
    hf = HttpRangeFile(CELANIME_URL)
    print(f"CelAnime remote size: {hf.size / 1e9:.2f} GB")
    zf = zipfile.ZipFile(hf)
    names = [n for n in zf.namelist() if not n.endswith("/")]
    print(f"CelAnime central dir entries: {len(names)} (bytes read so far: {hf.bytes_read/1e6:.2f} MB)")

    exts = collections.Counter(pathlib.PurePosixPath(n).suffix.lower() for n in names)
    meta_files = [n for n in names if pathlib.PurePosixPath(n).suffix.lower() in {".txt", ".md", ".json", ".csv", ".license"}]

    # Separate LR / HR paths heuristically
    lr_map: dict[str, str] = {}
    hr_map: dict[str, str] = {}
    top_dirs = collections.Counter()
    for n in names:
        parts = n.split("/")
        top_dirs["/".join(parts[: min(2, len(parts) - 1)])] += 1
        low = n.lower()
        if any(seg in {"lr", "low", "lowres", "lq", "downscaled", "input"} for seg in (p.lower() for p in parts[:-1])):
            lr_map[parts[-1]] = n
        elif any(seg in {"hr", "high", "highres", "hq", "gt", "target"} for seg in (p.lower() for p in parts[:-1])):
            hr_map[parts[-1]] = n

    # Check title prefixes in filenames / paths
    eval_kw = ("evangelion", "eva_", "eva-", "edgerunner", "sol_levante", "sol-levante", "sollevante")
    suspicious_paths = [n for n in names if any(k in n.lower() for k in eval_kw)][:30]

    common_keys = sorted(set(lr_map) & set(hr_map))
    prefix_counts = collections.Counter()
    for k in (common_keys or [pathlib.PurePosixPath(n).name for n in names]):
        # Prefix before trailing digits / tile index
        m = re.match(r"^(.+?)[-_]\d+", k)
        prefix_counts[m.group(1) if m else k[:12]] += 1

    rng = random.Random(42)
    sample_keys = rng.sample(common_keys, min(40, len(common_keys))) if common_keys else []

    lr_sizes = collections.Counter()
    hr_sizes = collections.Counter()
    ratios = collections.Counter()
    shifts = collections.Counter()
    psnr_0 = []
    psnr_best = []
    flat_hr = 0
    corrupt = 0
    min_eval_dist = 64
    closest_eval = None

    for k in sample_keys:
        try:
            lr_im = Image.open(io.BytesIO(zf.read(lr_map[k]))).convert("RGB")
            hr_im = Image.open(io.BytesIO(zf.read(hr_map[k]))).convert("RGB")
        except Exception:
            corrupt += 1
            continue
        lr_sizes[lr_im.size] += 1
        hr_sizes[hr_im.size] += 1
        ratios[f"{hr_im.size[0]/lr_im.size[0]:.2f}x{hr_im.size[1]/lr_im.size[1]:.2f}"] += 1
        lr_arr = np.asarray(lr_im, dtype=np.float32)
        hr_arr = np.asarray(hr_im, dtype=np.float32)
        if hr_arr.std() < 5.0:
            flat_hr += 1
        hr_down = np.asarray(hr_im.resize(lr_im.size, Image.Resampling.BICUBIC), dtype=np.float32)
        dy, dx, p0, pb = _best_shift(lr_arr, hr_down, max_shift=2)
        shifts[f"({dy},{dx})"] += 1
        psnr_0.append(p0)
        psnr_best.append(pb)
        dh = dhash64(hr_im)
        for title, edh in eval_hashes:
            d = hamming(dh, edh)
            if d < min_eval_dist:
                min_eval_dist = d
                closest_eval = {"title": title, "key": k, "hamming": d}

    return {
        "status": "ok",
        "archive_bytes": hf.size,
        "remote_bytes_read": hf.bytes_read,
        "total_entries": len(names),
        "extensions": dict(exts),
        "top_dirs": dict(top_dirs.most_common(20)),
        "meta_files": meta_files[:20],
        "sample_entries": names[:10],
        "paired_count": len(common_keys),
        "suspicious_eval_keyword_paths": suspicious_paths,
        "distinct_prefixes_count": len(prefix_counts),
        "top_prefixes": dict(prefix_counts.most_common(35)),
        "sampled_pairs": len(sample_keys),
        "corrupt_in_sample": corrupt,
        "flat_hr_in_sample": flat_hr,
        "lr_sizes": {f"{w}x{h}": c for (w, h), c in lr_sizes.most_common(5)},
        "hr_sizes": {f"{w}x{h}": c for (w, h), c in hr_sizes.most_common(5)},
        "scale_ratios": dict(ratios),
        "alignment_shifts": dict(shifts.most_common(10)),
        "psnr_lr_vs_bicubic_hr_shift0_mean": round(float(np.mean(psnr_0)), 2) if psnr_0 else None,
        "psnr_lr_vs_bicubic_hr_best_mean": round(float(np.mean(psnr_best)), 2) if psnr_best else None,
        "psnr_lr_vs_bicubic_hr_shift0_p10_p50_p90": [round(float(np.percentile(psnr_0, q)), 2) for q in (10, 50, 90)] if psnr_0 else None,
        "min_eval_dhash_hamming": min_eval_dist,
        "closest_eval_match": closest_eval,
    }


def main() -> None:
    eval_hashes = load_eval_hashes()
    print(f"Loaded {len(eval_hashes)} frozen eval dhashes")
    report = {
        "slayers_exe1": audit_slayers(eval_hashes),
        "celanime_v1_remote": audit_celanime_remote(eval_hashes),
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
