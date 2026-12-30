"""Download a balanced strided subset of a 4x paired film-scan dataset using caller-supplied folder credentials.

Splits into train/val ({hr,lr}) with deterministic striding across movies/folders.
Resumable, reuses matching files from dbz-4x-sample, and fails cleanly on Mega quota errors.
"""

from __future__ import annotations

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import shutil
import struct
import sys
import urllib.error
import urllib.request

from Crypto.Cipher import AES


def b64_to_bytes(s: str) -> bytes:
    s = s.replace("-", "+").replace("_", "/")
    s += "=" * ((4 - len(s) % 4) % 4)
    return base64.b64decode(s)


def decrypt_attr(at_b64: str, aes_key: bytes) -> dict:
    raw = b64_to_bytes(at_b64)
    cipher = AES.new(aes_key, AES.MODE_CBC, b"\x00" * 16)
    dec = cipher.decrypt(raw).rstrip(b"\x00").decode("utf-8", errors="replace")
    if dec.startswith("MEGA"):
        return json.loads(dec[4:])
    return {}


def xor_key(node_k: bytes, folder_key: bytes) -> tuple[bytes, bytes]:
    # Folder key is 16 bytes AES-ECB key for node keys
    ecb = AES.new(folder_key, AES.MODE_ECB)
    dec = ecb.decrypt(node_k)
    if len(dec) == 32:
        w = struct.unpack(">8I", dec)
        aes_key = struct.pack(">4I", w[0] ^ w[4], w[1] ^ w[5], w[2] ^ w[6], w[3] ^ w[7])
        iv = struct.pack(">2I", w[4], w[5]) + b"\x00" * 8
        return aes_key, iv
    return dec[:16], b"\x00" * 16


def mega_api(payload: list[dict], folder_handle: str | None = None) -> list:
    url = "https://g.api.mega.co.nz/cs?id=1"
    if folder_handle:
        url += f"&n={folder_handle}"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=45) as resp:
        return json.loads(resp.read())


def list_folder_pairs(folder_handle: str, folder_key_b64: str) -> list[tuple[str, dict, dict]]:
    folder_key = b64_to_bytes(folder_key_b64)
    data = mega_api([{"a": "f", "c": 1, "r": 1}], folder_handle=folder_handle)[0]
    if not isinstance(data, dict) or "f" not in data:
        raise RuntimeError(f"Mega folder API error: {data}")
    nodes = data["f"]
    dirs: dict[str, tuple[str, str]] = {}
    for n in nodes:
        if n["t"] == 1:
            k_part = n["k"].split(":")[-1]
            nk, _ = xor_key(b64_to_bytes(k_part), folder_key)
            name = decrypt_attr(n["a"], nk).get("n", n["h"])
            dirs[n["h"]] = (name, n.get("p", ""))

    def path_for(parent: str) -> str:
        parts = []
        cur = parent
        seen = set()
        while cur in dirs and cur not in seen:
            seen.add(cur)
            nm, nxt = dirs[cur]
            parts.append(nm)
            cur = nxt
        return "/".join(reversed(parts))

    lr_map: dict[str, dict] = {}
    hr_map: dict[str, dict] = {}
    for n in nodes:
        if n["t"] != 0:
            continue
        k_part = n["k"].split(":")[-1]
        k_bytes = b64_to_bytes(k_part)
        if len(k_bytes) not in (16, 32):
            continue
        nk, iv = xor_key(k_bytes, folder_key)
        name = decrypt_attr(n["a"], nk).get("n", "")
        if not name.lower().endswith((".png", ".webp", ".jpg")):
            continue
        rel_dir = path_for(n.get("p", "")).lower()
        info = {"h": n["h"], "name": name, "size": int(n["s"]), "key": nk, "iv": iv, "dir": rel_dir}
        if "lr" in rel_dir.split("/") or "lr" in rel_dir:
            lr_map[name] = info
        elif "hr" in rel_dir.split("/") or "hr" in rel_dir:
            hr_map[name] = info

    common = sorted(set(lr_map) & set(hr_map))
    return [(nm, lr_map[nm], hr_map[nm]) for nm in common]


def download_node(node: dict, dest: Path, folder_handle: str, sample_dir: Path | None = None) -> int:
    if dest.exists() and dest.stat().st_size == node["size"]:
        return 0
    if sample_dir is not None:
        cand = sample_dir / node["name"]
        if cand.exists() and cand.stat().st_size == node["size"]:
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(cand, dest)
            return 0
    res = mega_api([{"a": "g", "g": 1, "n": node["h"]}], folder_handle=folder_handle)[0]
    if not isinstance(res, dict) or "g" not in res:
        raise RuntimeError(f"Mega download URL error for {node['name']}: {res}")
    dl_url = res["g"]
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    cipher = AES.new(node["key"], AES.MODE_CTR, initial_value=node["iv"], nonce=b"")
    got = 0
    try:
        with urllib.request.urlopen(dl_url, timeout=120) as resp, tmp.open("wb") as fout:
            while True:
                buf = resp.read(1024 * 1024)
                if not buf:
                    break
                fout.write(cipher.decrypt(buf))
                got += len(buf)
    except urllib.error.HTTPError as e:
        tmp.unlink(missing_ok=True)
        if e.code == 509:
            raise RuntimeError("MEGA_QUOTA_EXCEEDED_509") from e
        raise
    if got != node["size"]:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"Size mismatch for {node['name']}: got {got}, expected {node['size']}")
    tmp.replace(dest)
    return got


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", required=True, help="Mega folder handle for the 4xDBZ_Scans paired dataset")
    parser.add_argument("--key", required=True, help="Mega folder decryption key")
    parser.add_argument("--out", type=Path, default=Path("external/dbz-4x"))
    parser.add_argument("--sample-dir", type=Path, default=None)
    parser.add_argument("--train-count", type=int, default=800)
    parser.add_argument("--val-count", type=int, default=40)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--probe", action="store_true")
    args = parser.parse_args()

    pairs = list_folder_pairs(args.folder, args.key)
    total = len(pairs)
    total_gb = sum(l["size"] + h["size"] for _, l, h in pairs) / 1e9
    print(f"Found {total} matched 4x pairs ({total_gb:.2f} GB total)")
    if not pairs:
        sys.exit(1)

    target = min(args.train_count + args.val_count, total)
    # Evenly strided indices across the sorted list (covers all movies/chapters)
    chosen_idxs = [int(i * total / target) for i in range(target)]
    chosen = [pairs[i] for i in chosen_idxs]
    chosen_gb = sum(l["size"] + h["size"] for _, l, h in chosen) / 1e9
    print(f"Selected {len(chosen)} strided pairs ({chosen_gb:.2f} GB)")

    # Every (target/val_count)-th pair goes to val (evenly distributed)
    val_step = max(1, len(chosen) // args.val_count)
    val_set = set(range(0, len(chosen), val_step))
    val_set = set(sorted(val_set)[: args.val_count])

    if args.probe:
        print(f"Probe complete: train={len(chosen) - len(val_set)}, val={len(val_set)}")
        print("First 3:", [nm for nm, _, _ in chosen[:3]])
        return

    tasks = []
    for idx, (nm, lr_n, hr_n) in enumerate(chosen):
        split = "val" if idx in val_set else "train"
        tasks.append((lr_n, args.out / split / "lr" / nm, args.sample_dir / "LR"))
        tasks.append((hr_n, args.out / split / "hr" / nm, args.sample_dir / "HR"))

    done = 0
    bytes_dl = 0
    quota_hit = False
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(download_node, n, d, args.folder, sd): (n, d) for n, d, sd in tasks}
        for fut in as_completed(futs):
            n, d = futs[fut]
            try:
                bytes_dl += fut.result()
                done += 1
                if done % 50 == 0 or done == len(tasks):
                    print(f"  [{done}/{len(tasks)}] downloaded={bytes_dl / 1e9:.2f} GB", flush=True)
            except Exception as e:
                print(f"  ERROR {n['name']}: {e}", flush=True)
                if "509" in str(e) or "QUOTA" in str(e):
                    quota_hit = True
                    for f in futs:
                        f.cancel()
                    break

    manifest = {
        "total_remote_pairs": total,
        "selected_pairs": len(chosen),
        "train_pairs": len(chosen) - len(val_set),
        "val_pairs": len(val_set),
        "files_completed": done,
        "files_total": len(tasks),
        "bytes_downloaded": bytes_dl,
        "quota_hit": quota_hit,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "subset-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"SUMMARY: {json.dumps(manifest)}")
    if quota_hit:
        sys.exit(2)


if __name__ == "__main__":
    main()
