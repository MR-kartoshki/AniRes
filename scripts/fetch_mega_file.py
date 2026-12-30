"""Download & decrypt a single encrypted remote archive using pycryptodome AES-128-CTR with Range resume."""

from __future__ import annotations

import base64
import json
import pathlib
import struct
import sys
import urllib.error
import urllib.request

from Crypto.Cipher import AES


def b64_to_bytes(s: str) -> bytes:
    s = s.replace("-", "+").replace("_", "/")
    s += "=" * ((4 - len(s) % 4) % 4)
    return base64.b64decode(s)


def decode_mega_key(key_b64: str) -> tuple[bytes, bytes]:
    raw = b64_to_bytes(key_b64)
    k = struct.unpack(">8I", raw)
    aes_key = struct.pack(">4I", k[0] ^ k[4], k[1] ^ k[5], k[2] ^ k[6], k[3] ^ k[7])
    iv = struct.pack(">2I", k[4], k[5]) + b"\x00" * 8
    return aes_key, iv


def decrypt_attr(at_b64: str, aes_key: bytes) -> dict:
    raw = b64_to_bytes(at_b64)
    cipher = AES.new(aes_key, AES.MODE_CBC, b"\x00" * 16)
    dec = cipher.decrypt(raw).rstrip(b"\x00").decode("utf-8", errors="replace")
    if dec.startswith("MEGA"):
        return json.loads(dec[4:])
    return {}


def main() -> None:
    handle = sys.argv[1]
    key_b64 = sys.argv[2]
    out_dir = pathlib.Path(sys.argv[3])
    out_dir.mkdir(parents=True, exist_ok=True)

    aes_key, iv = decode_mega_key(key_b64)
    req = urllib.request.Request(
        "https://g.api.mega.co.nz/cs?id=1",
        data=json.dumps([{"a": "g", "g": 1, "p": handle}]).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        info = json.loads(resp.read())[0]
    if not isinstance(info, dict) or "g" not in info:
        raise RuntimeError(f"Mega API error: {info}")

    attrs = decrypt_attr(info["at"], aes_key)
    fname = attrs.get("n", f"{handle}.bin")
    size = int(info["s"])
    dest = out_dir / fname
    part = dest.with_name(dest.name + ".part")
    print(f"Mega file: {fname} ({size / 1e9:.2f} GB) -> {dest}")
    if len(sys.argv) > 4 and sys.argv[4] == "--probe":
        return

    if dest.exists() and dest.stat().st_size == size:
        print("Already downloaded.")
        return

    cur_size = part.stat().st_size if part.exists() else 0
    # Align resume offset to 16-byte AES-128-CTR block boundary
    off = (cur_size // 16) * 16
    if off > 0:
        print(f"Resuming from {off / 1e9:.2f} GB (aligned block {off // 16})", flush=True)

    init_counter = int.from_bytes(iv, "big") + (off // 16)
    cipher = AES.new(aes_key, AES.MODE_CTR, nonce=b"", initial_value=init_counter)
    dl_url = info["g"]
    headers = {"Range": f"bytes={off}-"} if off > 0 else {}
    dl_req = urllib.request.Request(dl_url, headers=headers)

    got = off
    chunk_sz = 4 * 1024 * 1024
    last_pct = int(got * 100 / size) - 5 if size else -1
    try:
        with urllib.request.urlopen(dl_req, timeout=180) as resp:
            status = getattr(resp, "status", 200)
            if off > 0 and status != 206:
                print(f"Server ignored Range (status={status}); restarting from 0", flush=True)
                off = 0
                got = 0
                cipher = AES.new(aes_key, AES.MODE_CTR, nonce=b"", initial_value=int.from_bytes(iv, "big"))
            mode = "r+b" if off > 0 else "wb"
            with part.open(mode) as fout:
                if off > 0:
                    fout.seek(off)
                while True:
                    buf = resp.read(chunk_sz)
                    if not buf:
                        break
                    fout.write(cipher.decrypt(buf))
                    got += len(buf)
                    pct = int(got * 100 / size)
                    if pct >= last_pct + 2:
                        print(f"  {pct}% ({got / 1e9:.2f}/{size / 1e9:.2f} GB)", flush=True)
                        last_pct = pct
    except urllib.error.HTTPError as e:
        if e.code == 509:
            print(f"MEGA_QUOTA_EXCEEDED_509 at {got / 1e9:.2f}/{size / 1e9:.2f} GB (.part kept)", flush=True)
            sys.exit(2)
        raise

    if got != size:
        print(f"Incomplete download: {got}/{size} bytes (.part kept)", flush=True)
        sys.exit(1)
    part.replace(dest)
    print(f"DONE {dest} ({got} B)", flush=True)


if __name__ == "__main__":
    main()
