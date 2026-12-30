"""Extract a clean, eval-isolated CelAnime V1 subset directly via HTTP Range requests.

Strictly excludes evangelion / edgerunners / sol_levante titles.
Splits `val_*` titles into val/ and all remaining titles evenly into train/.
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import io
import json
import os
import pathlib
import random
import re
import threading
import urllib.request
import zipfile

CELANIME_URL = os.environ.get("CELANIME_ZIP_URL", "")
OUT_ROOT = pathlib.Path(os.environ.get("ANIRES_EXT_ROOT", "../external")) / "celanime-v1"
EXCLUDE_KW = ("evangelion", "edgerunner", "sol_levante", "sol-levante", "sollevante")
TRAIN_TARGET = 10000
VAL_TARGET = 400
WORKERS = 8

_tls = threading.local()


def _get_zf(url: str, size: int) -> tuple[zipfile.ZipFile, "RangeFile"]:
    if not hasattr(_tls, "pair"):
        rf = RangeFile(url, size)
        _tls.pair = (zipfile.ZipFile(rf), rf)
    return _tls.pair


class RangeFile(io.RawIOBase):
    def __init__(self, url: str, size: int) -> None:
        self.url = url
        self.size = size
        self.pos = 0
        self._cs = 0
        self._cd = b""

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
        if self._cs <= self.pos and end <= self._cs + len(self._cd):
            s = self.pos - self._cs
            out = self._cd[s : s + (end - self.pos)]
            self.pos = end
            return out
        fetch_len = max(end - self.pos, 65536)
        fetch_end = min(self.size - 1, self.pos + fetch_len - 1)
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{fetch_end}"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = resp.read()
        self._cs = self.pos
        self._cd = data
        out = data[: end - self.pos]
        self.pos += len(out)
        return out


def fetch_entry(url: str, size: int, info_map: dict[str, tuple[int, int]], entry: str, dest: pathlib.Path) -> bool:
    if dest.exists() and dest.stat().st_size > 0:
        return True
    try:
        # Direct local file header read using ZipInfo offset from main central dir
        header_off, comp_size = info_map[entry]
        # Fetch local header + compressed payload (+ small padding for variable extra field)
        fetch_end = min(size - 1, header_off + 256 + comp_size)
        req = urllib.request.Request(url, headers={"Range": f"bytes={header_off}-{fetch_end}"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            buf = resp.read()
        # Local file header layout: sig(4) ver(2) flags(2) method(2) time(2) date(2) crc(4) csz(4) usz(4) fnlen(2) exlen(2)
        import struct, zlib
        if buf[:4] != b"PK\x03\x04":
            return False
        method = struct.unpack_from("<H", buf, 8)[0]
        fn_len, ex_len = struct.unpack_from("<HH", buf, 26)
        data_start = 30 + fn_len + ex_len
        payload = buf[data_start : data_start + comp_size]
        if len(payload) < comp_size:
            return False
        if method == 0:
            raw = payload
        elif method == 8:
            raw = zlib.decompress(payload, -zlib.MAX_WBITS)
        else:
            return False
        dest.write_bytes(raw)
        return True
    except Exception:
        return False


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default=CELANIME_URL, help="Direct download URL (or set CELANIME_ZIP_URL env var)")
    parser.add_argument("--out", type=pathlib.Path, default=OUT_ROOT)
    parser.add_argument("--train-target", type=int, default=TRAIN_TARGET)
    parser.add_argument("--val-target", type=int, default=VAL_TARGET)
    parser.add_argument("--workers", type=int, default=WORKERS)
    args = parser.parse_args()
    if not args.url:
        raise SystemExit("Provide --url or set CELANIME_ZIP_URL")
    out_root = args.out
    req = urllib.request.Request(args.url, headers={"Range": "bytes=0-0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        size = int(re.search(r"/(\d+)$", resp.headers["Content-Range"]).group(1))
    print(f"Remote archive size: {size / 1e9:.2f} GB")

    rf = RangeFile(args.url, size)
    zf = zipfile.ZipFile(rf)
    infos = zf.infolist()
    info_map = {zi.filename: (zi.header_offset, zi.compress_size) for zi in infos if not zi.is_dir()}

    lr_map, hr_map = {}, {}
    excluded = 0
    for name in info_map:
        low = name.lower()
        if any(k in low for k in EXCLUDE_KW):
            excluded += 1
            continue
        if name.startswith("lr/"):
            lr_map[name[3:]] = name
        elif name.startswith("hr/"):
            hr_map[name[3:]] = name
    print(f"Excluded {excluded} eval-keyword entries (incl. evangelion)")

    common = sorted(set(lr_map) & set(hr_map))
    val_keys = [k for k in common if k.startswith("val_")]
    train_keys = [k for k in common if not k.startswith("val_")]

    # Balanced round-robin sampling by title prefix so all 28 remaining vintage shows contribute
    rng = random.Random(86)
    def sample_balanced(keys: list[str], target: int) -> list[str]:
        by_pref: dict[str, list[str]] = collections.defaultdict(list)
        for k in keys:
            m = re.match(r"^(.+?)[-_]\d+", k)
            by_pref[m.group(1) if m else k[:12]].append(k)
        for v in by_pref.values():
            rng.shuffle(v)
        chosen = []
        prefs = sorted(by_pref.keys())
        idx = 0
        while len(chosen) < min(target, len(keys)):
            added = False
            for p in prefs:
                if idx < len(by_pref[p]):
                    chosen.append(by_pref[p][idx])
                    added = True
                    if len(chosen) >= target:
                        break
            if not added:
                break
            idx += 1
        return chosen

    sel_train = sample_balanced(train_keys, args.train_target)
    sel_val = sample_balanced(val_keys, args.val_target)
    print(f"Selected {len(sel_train)} train pairs ({len(set(k.split('__')[0] for k in sel_train))} titles) and {len(sel_val)} val pairs ({len(set(k.split('__')[0] for k in sel_val))} titles)")

    for split in ("train", "val"):
        (out_root / split / "lr").mkdir(parents=True, exist_ok=True)
        (out_root / split / "hr").mkdir(parents=True, exist_ok=True)

    jobs = []
    for k in sel_train:
        jobs.append((lr_map[k], out_root / "train" / "lr" / k))
        jobs.append((hr_map[k], out_root / "train" / "hr" / k))
    for k in sel_val:
        jobs.append((lr_map[k], out_root / "val" / "lr" / k))
        jobs.append((hr_map[k], out_root / "val" / "hr" / k))

    ok = 0
    fail = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(fetch_entry, args.url, size, info_map, e, d) for e, d in jobs]
        for i, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            if fut.result():
                ok += 1
            else:
                fail += 1
            if i % 2000 == 0 or i == len(jobs):
                print(f"  progress: {i}/{len(jobs)} (ok={ok}, fail={fail})", flush=True)

    # Keep only complete LR+HR pairs
    manifest = {
        "source": "CelAnime V1 (private local research only; copyrighted anime)",
        "excluded_keywords": list(EXCLUDE_KW),
        "excluded_entries": excluded,
        "train_pairs": sum(1 for k in sel_train if (out_root / "train/lr" / k).exists() and (out_root / "train/hr" / k).exists()),
        "val_pairs": sum(1 for k in sel_val if (out_root / "val/lr" / k).exists() and (out_root / "val/hr" / k).exists()),
        "train_titles": sorted(set(k.split("__")[0] for k in sel_train)),
        "val_titles": sorted(set(k.split("__")[0] for k in sel_val)),
        "failed_fetches": fail,
    }
    (out_root / "subset-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
