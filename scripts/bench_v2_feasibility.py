"""Phase 1B: RTX 3060 Ti FP16 NHWC folded feasibility matrix for AniRes v2 candidates.

Note: PyTorch cuDNN FP16 NHWC is an upper-bound reference for relative ranking and feasibility.
Calibrated projections scale against v1.0.0's hardware-verified native CUDA engine latencies.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import sys

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from anires.v2_models import CANDIDATE_SPECS, build_v2_model, count_flops_and_params

WORKLOADS = [
    (2, 1080, 1920, 15.77),  # (scale, lr_h, lr_w, v1_native_ms)
    (3, 720, 1280, 8.08),
    (4, 540, 960, 4.91),
]


def query_gpu() -> dict:
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=name,driver_version,clocks.sm,clocks.mem,power.limit,memory.total",
            "--format=csv,noheader",
        ],
        text=True,
    ).strip()
    return {"nvidia_smi": out, "torch": torch.__version__, "cudnn": torch.backends.cudnn.version()}


def bench_model(arch: str, scale: int, lr_h: int, lr_w: int, warmup: int = 20, iters: int = 60) -> dict:
    torch.cuda.empty_cache()
    model = build_v2_model(arch, scales=(scale,)).folded().cuda().half().eval()
    try:
        model = model.to(memory_format=torch.channels_last)
    except Exception:
        pass

    native_yuv = bool(getattr(model, "native_yuv", False))
    if native_yuv:
        inp = (
            torch.rand(1, 1, lr_h, lr_w, device="cuda", dtype=torch.float16).to(memory_format=torch.channels_last),
            torch.rand(1, 2, lr_h // 2, lr_w // 2, device="cuda", dtype=torch.float16).to(memory_format=torch.channels_last),
        )
    else:
        inp = torch.rand(1, 3, lr_h, lr_w, device="cuda", dtype=torch.float16).to(memory_format=torch.channels_last)

    with torch.inference_mode():
        for _ in range(warmup):
            _ = model(inp, scale=scale)
        torch.cuda.synchronize()
        starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
        ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
        for i in range(iters):
            starts[i].record()
            _ = model(inp, scale=scale)
            ends[i].record()
        torch.cuda.synchronize()

    times = np.array([s.elapsed_time(e) for s, e in zip(starts, ends)], dtype=np.float64)
    return {
        "median_ms": round(float(np.median(times)), 3),
        "p95_ms": round(float(np.percentile(times, 95)), 3),
        "fps_eager": round(float(1000.0 / np.median(times)), 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arches", nargs="+", default=None)
    parser.add_argument("--out", type=pathlib.Path, default=None)
    args = parser.parse_args()

    torch.backends.cudnn.benchmark = True
    gpu = query_gpu()
    print(f"GPU: {gpu['nvidia_smi']} | torch={gpu['torch']} cudnn={gpu['cudnn']}")
    print("Note: PyTorch cuDNN FP16 NHWC eager times are upper bounds (before custom v2 CUDA kernel fusion).")

    results: dict = {"gpu": gpu, "workloads": {}}
    order = args.arches or [
        "V1-R",
        "PU32-5",
        "PU48-5",
        "PU64-4",
        "B48/32-5",
        "B64/32-5",
        "H16/48-5",
        "P48/32-5",
        "PU4-64",
        "PU4-96",
        "DR-PU4-64/16",
        "DR-PU2-48/16",
        "WSR-Exp48/64",
        "WSR-Exp64/96",
        "WSR-Exp64/128",
        "WSR-Exp64/96-Near",
        "WSR-Exp64/96-B6",
        "PU64-6",
        "DR-Exp64/96-16",
        "WSR-Exp96/128",
        "YB48/32-5",
        "YPU4-64",
    ]
    for a in order:
        assert a in CANDIDATE_SPECS, f"Unknown arch: {a}"

    for scale, lr_h, lr_w, v1_native_ms in WORKLOADS:
        print(f"\n=== {scale}x ({lr_w}x{lr_h} -> {lr_w*scale}x{lr_h*scale}) | v1 native={v1_native_ms:.2f} ms ===")
        print(f"{'Arch':<14} {'Params':>9} {'GFLOP':>7} {'BodyGB':>7} {'RF':>4} {'EagerMs':>8} {'P95Ms':>7} {'ProjNative':>10} {'ProjFPS':>8}")
        rows = []
        v1_eager_ms = None
        for arch in order:
            cost = count_flops_and_params(build_v2_model(arch, scales=(scale,)), lr_h, lr_w, scale=scale)
            timing = bench_model(arch, scale, lr_h, lr_w)
            if arch == "V1-R":
                v1_eager_ms = timing["median_ms"]
            ratio = (v1_native_ms / v1_eager_ms) if v1_eager_ms else 1.0
            proj_ms = timing["median_ms"] * ratio
            row = {
                "arch": arch,
                **cost,
                **timing,
                "v1_speedup_ratio": round(ratio, 3),
                "proj_native_ms": round(proj_ms, 2),
                "proj_native_fps": round(1000.0 / proj_ms, 1),
            }
            rows.append(row)
            print(
                f"{arch:<14} {cost['folded_params']:>9,} {cost['gflops']:>7.2f} {cost['body_traffic_gb']:>7.3f} "
                f"{cost['rf_lr']:>4} {timing['median_ms']:>8.2f} {timing['p95_ms']:>7.2f} {proj_ms:>9.2f}m {1000.0/proj_ms:>7.1f}"
            )
        results["workloads"][f"{scale}x"] = rows

    out_path = args.out or (pathlib.Path(__file__).resolve().parents[1] / "experiments" / "phase1-feasibility.json")
    out_path.write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
