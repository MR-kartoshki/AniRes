"""Minimal spec-compliant Safetensors reader/writer.

Uses the official ``safetensors`` package when installed, and falls back to a
pure-Python implementation of the Safetensors binary format (8-byte little-endian
header length + UTF-8 JSON header + contiguous little-endian tensor bytes) so
no extra dependency is required.
"""

from __future__ import annotations

import json
from pathlib import Path
import struct

import torch

_DTYPE_TO_STR = {
    torch.float32: "F32",
    torch.float16: "F16",
    torch.bfloat16: "BF16",
}

_STR_TO_DTYPE = {
    "F32": torch.float32,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
}

_DTYPE_BYTES = {
    torch.float32: 4,
    torch.float16: 2,
    torch.bfloat16: 2,
}


def save_safetensors(
    tensors: dict[str, torch.Tensor],
    path: str | Path,
    metadata: dict[str, str] | None = None,
) -> Path:
    """Save a dict of tensors in standard Safetensors format."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = {str(k): str(v) for k, v in (metadata or {}).items()}

    try:
        from safetensors.torch import save_file
    except ImportError:
        save_file = None

    if save_file is not None:
        clean = {k: v.detach().cpu().contiguous() for k, v in tensors.items()}
        save_file(clean, str(path), metadata=meta if meta else None)
        return path

    header: dict[str, object] = {}
    if meta:
        header["__metadata__"] = meta
    chunks: list[bytes] = []
    offset = 0
    for name in sorted(tensors.keys()):
        t = tensors[name].detach().cpu().contiguous()
        if t.dtype not in _DTYPE_TO_STR:
            raise ValueError(f"Unsupported dtype for safetensors: {t.dtype} (tensor {name})")
        # Always write little-endian bytes cleanly (view bf16/fp16 as uint8).
        raw = t.view(torch.uint8).numpy().tobytes()
        expected = t.numel() * _DTYPE_BYTES[t.dtype]
        if len(raw) != expected:
            raise ValueError(f"Unexpected byte size for {name}: {len(raw)} != {expected}")
        header[name] = {
            "dtype": _DTYPE_TO_STR[t.dtype],
            "shape": list(t.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        chunks.append(raw)
        offset += len(raw)

    header_bytes = json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    # Pad header with ASCII spaces to 8-byte alignment per Safetensors best practice.
    pad = (-len(header_bytes)) % 8
    if pad:
        header_bytes += b" " * pad

    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        for chunk in chunks:
            f.write(chunk)
    tmp.replace(path)
    return path


def load_safetensors(
    path: str | Path,
    map_location: str | torch.device = "cpu",
) -> tuple[dict[str, torch.Tensor], dict[str, str]]:
    """Load tensors and string metadata from a Safetensors file."""
    path = Path(path)
    try:
        from safetensors import safe_open
    except ImportError:
        safe_open = None

    if safe_open is not None:
        tensors: dict[str, torch.Tensor] = {}
        with safe_open(str(path), framework="pt", device=str(map_location)) as f:
            meta = dict(f.metadata() or {})
            for key in f.keys():
                tensors[key] = f.get_tensor(key)
        return tensors, meta

    data = path.read_bytes()
    if len(data) < 8:
        raise ValueError(f"Invalid safetensors file (too short): {path}")
    (header_len,) = struct.unpack("<Q", data[:8])
    header_end = 8 + header_len
    if header_end > len(data):
        raise ValueError(f"Invalid safetensors header length in {path}")
    header = json.loads(data[8:header_end].decode("utf-8"))
    meta = {str(k): str(v) for k, v in (header.pop("__metadata__", {}) or {}).items()}
    tensors = {}
    payload = memoryview(data)[header_end:]
    for name, info in header.items():
        dtype = _STR_TO_DTYPE.get(info["dtype"])
        if dtype is None:
            raise ValueError(f"Unsupported safetensors dtype {info['dtype']} for {name}")
        start, end = info["data_offsets"]
        raw = bytearray(payload[start:end])
        t = torch.frombuffer(raw, dtype=torch.uint8).view(dtype).reshape(tuple(info["shape"])).clone()
        tensors[name] = t.to(device=map_location)
    return tensors, meta
