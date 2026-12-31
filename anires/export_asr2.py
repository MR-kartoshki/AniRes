"""Export folded p=2 WSR-Exp AniRes v2 models to native ASR2 FP16 format + reference tensors."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import struct

import numpy as np
import torch

from .safetensors_io import save_safetensors
from .v2_models import AniResV2, build_v2_model

GATE_IDS = {"none": 0, "linear": 1, "tanh": 2}
SKIP_IDS = {"bicubic": 0, "near": 1}


def _pack_conv3x3_kio(conv: torch.nn.Conv2d, pad_in_to: int = 0, pad_out_to: int = 0) -> tuple[np.ndarray, np.ndarray]:
    # PyTorch weight: [O, I, 3, 3] -> [9, I_pad, O_pad]
    w = conv.weight.detach().cpu().float().numpy()
    b = conv.bias.detach().cpu().float().numpy()
    out_c, in_c, _, _ = w.shape
    in_pad = max(in_c, pad_in_to)
    out_pad = max(out_c, pad_out_to)
    w_kio = np.zeros((9, in_pad, out_pad), dtype=np.float16)
    # Transpose [O, I, 3, 3] -> [9, I, O]
    w_t = w.reshape(out_c, in_c, 9).transpose(2, 1, 0)
    w_kio[:, :in_c, :out_c] = w_t.astype(np.float16)
    b_pad = np.zeros((out_pad,), dtype=np.float16)
    b_pad[:out_c] = b.astype(np.float16)
    return w_kio, b_pad


def export_asr2(
    model: AniResV2,
    out_path: Path,
    scale: int,
    *,
    dump_ref: Path | None = None,
    ref_size: tuple[int, int] = (256, 256),
) -> dict:
    folded = model.folded().eval().cpu()
    assert isinstance(folded, AniResV2), "Expected AniResV2 model"
    assert folded.p == 2, f"ASR2 exporter targets p=2, got p={folded.p}"
    assert folded.block_kind == "expand", f"ASR2 exporter targets WSR-Exp expand blocks, got {folded.block_kind}"
    assert not folded.native_yuv, "ASR2 v1 exporter targets RGB p=2"
    c = folded.width
    e = folded.inner
    b_cnt = folded.num_blocks
    assert c % 16 == 0 and e % 16 == 0, "C and E must be multiples of 16"

    chunks: list[bytes] = []
    # Stem: [12 -> C], pad input to 16
    ws, bs = _pack_conv3x3_kio(folded.stem[0], pad_in_to=16, pad_out_to=c)
    chunks.extend([ws.tobytes(), bs.tobytes()])

    # Expand blocks: conv0 (C->E), conv1 (E->C), optional gate (C->C)
    for blk in folded.body:
        w0, b0 = _pack_conv3x3_kio(blk.body[0], pad_in_to=c, pad_out_to=e)
        w1, b1 = _pack_conv3x3_kio(blk.body[2], pad_in_to=e, pad_out_to=c)
        chunks.extend([w0.tobytes(), b0.tobytes(), w1.tobytes(), b1.tobytes()])
        if blk.gate is not None:
            wg = blk.gate.weight.detach().cpu().float().squeeze(-1).squeeze(-1).numpy().T.astype(np.float16)  # [I, O]
            bg = blk.gate.bias.detach().cpu().float().numpy().astype(np.float16)
            chunks.extend([np.ascontiguousarray(wg).tobytes(), bg.tobytes()])

    # Head: C -> out_c_logical, padded to multiple of 16
    out_c_logical = 3 * (2 * scale) ** 2
    out_c_pad = ((out_c_logical + 15) // 16) * 16
    wh, bh = _pack_conv3x3_kio(folded.heads[str(scale)].proj, pad_in_to=c, pad_out_to=out_c_pad)
    chunks.extend([wh.tobytes(), bh.tobytes()])

    payload = b"".join(chunks)
    sha = hashlib.sha256(payload).digest()
    skip_kind = SKIP_IDS["near"] if folded.skips is not None else SKIP_IDS["bicubic"]
    header = struct.pack(
        "<4sIHHHHHHHHII32s",
        b"ASR2",
        2,
        folded.p,
        c,
        e,
        b_cnt,
        GATE_IDS[folded.gate_kind],
        scale,
        skip_kind,
        1,  # bit 0 = fp16 payload
        len(payload),
        0,  # reserved
        sha,
    )
    assert len(header) == 64, f"Header size {len(header)} != 64"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(header + payload)

    info = {
        "out": str(out_path),
        "bytes": len(header) + len(payload),
        "width": c,
        "expand": e,
        "blocks": b_cnt,
        "scale": scale,
        "gate": folded.gate_kind,
        "skip": "near" if folded.skips is not None else "bicubic",
        "sha256": sha.hex(),
    }

    if dump_ref is not None:
        dump_ref.mkdir(parents=True, exist_ok=True)
        w, h = ref_size
        torch.manual_seed(2026)
        x = torch.rand(1, 3, h, w, dtype=torch.float32)
        with torch.inference_mode():
            y = folded(x, scale=scale).clamp(0.0, 1.0)
        x.half().numpy().tofile(dump_ref / f"ref_in_{scale}x.f16")
        y.half().numpy().tofile(dump_ref / f"ref_out_{scale}x.f16")
        info["ref_size"] = [w, h]

    return info


def export_v2_safetensors(
    model: AniResV2,
    out_path: Path,
    scale: int,
    *,
    fp16: bool = False,
    step: int | None = None,
    arch: str | None = None,
) -> dict:
    """Export folded single-scale AniRes v2 weights to standard Safetensors format."""
    folded = model.folded().eval().cpu()
    assert isinstance(folded, AniResV2), "Expected AniResV2 model"
    target_dtype = torch.float16 if fp16 else torch.float32
    raw_sd = folded.state_dict()
    tensors: dict[str, torch.Tensor] = {}
    for k, v in raw_sd.items():
        # Keep only the selected scale head so each file is standalone and minimal
        if k.startswith("heads.") and not k.startswith(f"heads.{scale}."):
            continue
        if k.startswith("skips.") and k.startswith("skips.") and not k.startswith(f"skips.{scale}."):
            continue
        tensors[k] = v.detach().cpu().to(dtype=target_dtype).contiguous()
    skip_kind = "near" if folded.skips is not None else "bicubic"
    meta = {
        "architecture": arch or f"WSR-Exp{folded.width}/{folded.inner}-B{folded.num_blocks}",
        "version": "2.0.0",
        "format": "ASR2",
        "scale": str(scale),
        "p": str(folded.p),
        "width": str(folded.width),
        "expand": str(folded.inner),
        "blocks": str(folded.num_blocks),
        "gate": str(folded.gate_kind),
        "skip": skip_kind,
        "dtype": "fp16" if fp16 else "fp32",
        "license": "MIT",
        "author": "MR-kartoshki",
    }
    if step is not None:
        meta["step"] = str(step)
    save_safetensors(tensors, out_path, metadata=meta)
    return {
        "out": str(out_path),
        "bytes": out_path.stat().st_size,
        "tensors": len(tensors),
        "dtype": meta["dtype"],
        "scale": scale,
        "metadata": meta,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", default=None, help="Architecture name from CANDIDATE_SPECS (random init for bench)")
    parser.add_argument("--ckpt", type=Path, default=None, help="Trained train_v2 best.pt checkpoint")
    parser.add_argument("--scale", type=int, choices=(2, 3, 4), required=True)
    parser.add_argument("--out", type=Path, default=None, help="Output .asr path")
    parser.add_argument("--safetensors", type=Path, default=None, help="Output folded FP32 .safetensors path")
    parser.add_argument("--safetensors-fp16", type=Path, default=None, help="Output folded FP16 .safetensors path")
    parser.add_argument("--dump-ref", type=Path, default=None)
    parser.add_argument("--ref-size", default="256x256")
    parser.add_argument("--perturb", action="store_true", help="Perturb weights away from zero for non-trivial parity tests")
    args = parser.parse_args()

    ck_step = None
    ck_arch = args.arch
    if args.ckpt is not None:
        ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
        ck_arch = ck["arch"]
        ck_step = ck.get("step")
        model = build_v2_model(ck["arch"], scales=tuple(ck["scales"]), edge_rep=ck.get("edge_rep", False))
        model.load_state_dict(ck.get("ema", ck.get("model", ck)))
    elif args.arch is not None:
        model = build_v2_model(args.arch, scales=(args.scale,))
        if args.perturb:
            torch.manual_seed(42)
            with torch.no_grad():
                for name, p in model.named_parameters():
                    if "weight" in name:
                        p.normal_(0.0, 0.04)
                    elif "bias" in name:
                        p.normal_(0.0, 0.01)
    else:
        raise ValueError("Provide either --ckpt or --arch")

    if args.out is not None:
        rw, rh = (int(v) for v in args.ref_size.lower().split("x"))
        info = export_asr2(model, args.out, args.scale, dump_ref=args.dump_ref, ref_size=(rw, rh))
        print(info)
    if args.safetensors is not None:
        print(export_v2_safetensors(model, args.safetensors, args.scale, fp16=False, step=ck_step, arch=ck_arch))
    if args.safetensors_fp16 is not None:
        print(export_v2_safetensors(model, args.safetensors_fp16, args.scale, fp16=True, step=ck_step, arch=ck_arch))


if __name__ == "__main__":
    main()
