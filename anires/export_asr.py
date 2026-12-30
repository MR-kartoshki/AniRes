"""Export folded AnimeSR checkpoints to compact binary .asr format for the C++/CUDA engine.

Format (little-endian, 64-byte aligned header):
  char     magic[4]         = "ASR1"
  uint32_t version          = 1
  uint32_t width            (e.g. 32)
  uint32_t blocks           (e.g. 5)
  uint32_t gate_kind        (0=none, 1=linear, 2=tanh)
  uint32_t scale            (2, 3, or 4)
  uint32_t flags            (bit 0 = fp16 payload)
  uint32_t payload_bytes
  uint8_t  payload_sha256[32]

Payload layout (all float16, row-major):
  stem.weight         [width, 3, 3, 3]          (O, kH, kW, I)
  stem.bias           [width]
  for b in range(blocks):
    conv0.weight      [9, width, width]         (kpos 0..8, I, O) for WMMA implicit GEMM
    conv0.bias        [width]
    conv1.weight      [9, width, width]         (kpos 0..8, I, O)
    conv1.bias        [width]
    conv2.weight      [9, width, width]         (kpos 0..8, I, O)
    conv2.bias        [width]
    if gate_kind != 0:
      gate.weight     [width, width]            (I, O) for WMMA GEMM
      gate.bias       [width]
  head.res.weight     [9, width, 3*s*s]         (kpos 0..8, I, O)
  head.res.bias       [3*s*s]
  head.near.weight    [3*s*s, 3, 3]             (O, kH, kW) grouped=3
  head.near.bias      [3*s*s]
"""
import argparse
import hashlib
import json
from pathlib import Path
import struct

import torch

from .model import AniRes
from .safetensors_io import save_safetensors

GATE_MAP = {"none": 0, "linear": 1, "tanh": 2}


def _pack_conv3x3_kio(weight_oihw):
    # [O, I, 3, 3] -> [9, I, O] fp16 contiguous
    return weight_oihw.detach().cpu().float().permute(2, 3, 1, 0).reshape(9, weight_oihw.shape[1], weight_oihw.shape[0]).half().numpy()


def _pack_conv3x3_okhi(weight_oihw):
    # [O, I, 3, 3] -> [O, 3, 3, I] fp16 contiguous
    return weight_oihw.detach().cpu().float().permute(0, 2, 3, 1).contiguous().half().numpy()


def export_asr(checkpoint, output, scale=None, dump_ref=None):
    state = torch.load(checkpoint, weights_only=True, map_location="cpu")
    ckpt_scale = int(state["config"]["scale"])
    if scale is None:
        scale = ckpt_scale
    model = AniRes(scales=(scale,)).eval()
    if scale == ckpt_scale:
        model.load_state_dict(state["ema"])
    else:
        body = {k: v for k, v in state["ema"].items() if not k.startswith("heads.")}
        model.load_state_dict(body, strict=False)
    folded = model.folded()

    width = int(folded.stem[0].out_channels)
    blocks = len(folded.body)
    gate_kind = folded.body[0].gate_kind
    if gate_kind not in GATE_MAP:
        raise ValueError(f"Unsupported gate kind: {gate_kind}")

    chunks = []
    # Stem
    chunks.append(_pack_conv3x3_okhi(folded.stem[0].weight).tobytes())
    chunks.append(folded.stem[0].bias.detach().cpu().half().numpy().tobytes())
    # Body blocks
    for block in folded.body:
        for idx in (0, 2, 4):
            conv = block.body[idx]
            chunks.append(_pack_conv3x3_kio(conv.weight).tobytes())
            chunks.append(conv.bias.detach().cpu().half().numpy().tobytes())
        if block.gate is not None:
            gw = block.gate.weight.detach().cpu().float().squeeze(-1).squeeze(-1).T.contiguous().half().numpy()
            gb = block.gate.bias.detach().cpu().half().numpy()
            chunks.append(gw.tobytes())
            chunks.append(gb.tobytes())
    # Head
    head = folded.heads[str(scale)]
    chunks.append(_pack_conv3x3_kio(head.residual.weight).tobytes())
    chunks.append(head.residual.bias.detach().cpu().half().numpy().tobytes())
    near_w = head.near.weight.detach().cpu().squeeze(1).contiguous().half().numpy()
    near_b = head.near.bias.detach().cpu().half().numpy()
    chunks.append(near_w.tobytes())
    chunks.append(near_b.tobytes())

    payload = b"".join(chunks)
    digest = hashlib.sha256(payload).digest()
    header = struct.pack(
        "<4sIIIIIII32s",
        b"ASR1", 1, width, blocks, GATE_MAP[gate_kind], scale, 1, len(payload), digest,
    )
    assert len(header) == 64
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(header + payload)

    info = {
        "checkpoint": str(checkpoint),
        "step": int(state["step"]),
        "scale": scale,
        "width": width,
        "blocks": blocks,
        "gate_kind": gate_kind,
        "bytes": len(header) + len(payload),
        "payload_sha256": digest.hex(),
    }

    if dump_ref is not None:
        dump_ref = Path(dump_ref)
        dump_ref.mkdir(parents=True, exist_ok=True)
        # Generate deterministic synthetic reference pair matching realistic image stats
        torch.manual_seed(86)
        x = torch.rand((1, 3, 256, 320), dtype=torch.float32)
        with torch.inference_mode():
            y = folded(x, scale).half().float()
        x_f16 = x.half().numpy()
        y_f16 = y.half().numpy()
        (dump_ref / "ref_in_320x256.f16").write_bytes(x_f16.tobytes())
        (dump_ref / f"ref_out_{320*scale}x{256*scale}_x{scale}.f16").write_bytes(y_f16.tobytes())
        info["ref_dir"] = str(dump_ref)

    return info


def export_safetensors(checkpoint, output, scale=None, fp16=False):
    """Export a folded AniRes checkpoint as standard .safetensors with architecture metadata."""
    state = torch.load(checkpoint, weights_only=True, map_location="cpu")
    ckpt_scale = int(state["config"]["scale"])
    if scale is None:
        scale = ckpt_scale
    model = AniRes(scales=(scale,)).eval()
    if scale == ckpt_scale:
        model.load_state_dict(state["ema"])
    else:
        body = {k: v for k, v in state["ema"].items() if not k.startswith("heads.")}
        model.load_state_dict(body, strict=False)
    folded = model.folded()

    width = int(folded.stem[0].out_channels)
    blocks = len(folded.body)
    gate_kind = folded.body[0].gate_kind
    dtype = torch.float16 if fp16 else torch.float32
    tensors = {k: v.detach().cpu().to(dtype=dtype).contiguous() for k, v in folded.state_dict().items()}
    meta = {
        "architecture": "anires",
        "version": "1.0.0",
        "format": "folded",
        "scale": str(scale),
        "width": str(width),
        "blocks": str(blocks),
        "gate": gate_kind,
        "step": str(int(state["step"])),
        "dtype": "F16" if fp16 else "F32",
        "license": "mit",
    }
    save_safetensors(tensors, output, metadata=meta)
    return {
        "checkpoint": str(checkpoint),
        "safetensors": str(output),
        "step": int(state["step"]),
        "scale": scale,
        "width": width,
        "blocks": blocks,
        "gate_kind": gate_kind,
        "dtype": meta["dtype"],
        "bytes": Path(output).stat().st_size,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--scale", type=int, choices=(2, 3, 4), default=None)
    parser.add_argument("--dump-ref", type=Path, default=None)
    parser.add_argument("--safetensors", type=Path, default=None,
                        help="Also export folded PyTorch weights in standard .safetensors format")
    parser.add_argument("--safetensors-fp16", action="store_true",
                        help="Store .safetensors weights in FP16 instead of FP32")
    args = parser.parse_args()
    info = export_asr(args.checkpoint, args.output, args.scale, args.dump_ref)
    if args.safetensors is not None:
        info["safetensors_export"] = export_safetensors(
            args.checkpoint, args.safetensors, args.scale, fp16=args.safetensors_fp16
        )
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
