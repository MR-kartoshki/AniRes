"""Tests for spec-compliant Safetensors IO and AniRes.from_safetensors loading."""

import json
import struct

import torch

from anires.model import AniRes
from anires.safetensors_io import load_safetensors, save_safetensors


def test_safetensors_binary_header_and_roundtrip(tmp_path):
    tensors = {
        "a_f32": torch.randn(4, 3, 2, dtype=torch.float32),
        "b_f16": torch.randn(8, 8, dtype=torch.float16),
        "c_bf16": torch.randn(16, dtype=torch.bfloat16),
    }
    meta = {"architecture": "anires", "scale": "2", "license": "mit"}
    out = tmp_path / "sample.safetensors"
    save_safetensors(tensors, out, metadata=meta)

    raw = out.read_bytes()
    (header_len,) = struct.unpack("<Q", raw[:8])
    assert header_len % 8 == 0
    header = json.loads(raw[8 : 8 + header_len].decode("utf-8"))
    assert header["__metadata__"] == meta
    assert header["a_f32"]["dtype"] == "F32"
    assert header["b_f16"]["dtype"] == "F16"
    assert header["c_bf16"]["dtype"] == "BF16"

    loaded, loaded_meta = load_safetensors(out)
    assert loaded_meta == meta
    assert set(loaded.keys()) == set(tensors.keys())
    for k, ref in tensors.items():
        assert loaded[k].dtype == ref.dtype
        assert torch.equal(loaded[k], ref)


def test_from_safetensors_matches_folded_output(tmp_path):
    torch.manual_seed(42)
    base = AniRes(width=32, blocks=5, gate="tanh", scales=(2,)).eval()
    folded = base.folded()
    path = tmp_path / "anires-v1-2x.safetensors"
    save_safetensors(
        folded.state_dict(),
        path,
        metadata={"architecture": "anires", "scale": "2", "width": "32", "blocks": "5", "gate": "tanh"},
    )
    reloaded = AniRes.from_safetensors(path)
    x = torch.rand(1, 3, 48, 64)
    with torch.inference_mode():
        y_ref = folded(x, 2)
        y_new = reloaded(x, 2)
    torch.testing.assert_close(y_new, y_ref, atol=0.0, rtol=0.0)
