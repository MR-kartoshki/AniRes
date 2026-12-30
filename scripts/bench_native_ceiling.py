"""Phase 4: Measure REAL native neural latency & REAL uncached 4K E2E FPS on RTX 3060 Ti.

Exports scale-specific ASR2 p=2 WSR-Exp models across large capacities and benchmarks:
1. `anires bench` (120 frames, median/p95 ms, TFLOP/s, VRAM)
2. `anires upscale --no-cache` on a real 4K-target synthetic/local video clip (hevc_nvenc p4 bf=3 cq=23)
"""

from __future__ import annotations

import json
import pathlib
import subprocess
import sys
import tempfile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from anires.export_asr2 import export_asr2
from anires.v2_models import build_v2_model, count_flops_and_params

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
ANIRES_BIN = REPO_ROOT / "engine" / "build" / "anires"
OUT_JSON = REPO_ROOT / "experiments" / "phase4-native-ceiling.json"

SWEEP = {
    2: (
        (1920, 1080),
        [
            "WSR-Exp48/64",
            "WSR-Exp64/96",
            "WSR-Exp64/128",
            "WSR-Exp64/128-B6",
            "WSR-Exp64/160",
            "WSR-Exp80/160",
            "WSR-Exp96/128-Bic",
            "WSR-Exp96/160",
            "WSR-Exp96/192",
        ],
    ),
    3: (
        (1280, 720),
        [
            "WSR-Exp64/128",
            "WSR-Exp96/128-Bic",
            "WSR-Exp96/160-B6",
            "WSR-Exp96/192-B6",
            "WSR-Exp128/192-B6",
            "WSR-Exp128/256-B6",
        ],
    ),
    4: (
        (960, 540),
        [
            "WSR-Exp96/128-Bic",
            "WSR-Exp128/192-B6",
            "WSR-Exp128/256-B6",
            "WSR-Exp128/256-B8",
            "WSR-Exp128/256-B10",
        ],
    ),
}


def make_test_clip(path: pathlib.Path, w: int, h: int, frames: int = 180) -> None:
    # Unique moving testsrc2 frames -> zero exact cache hits, realistic H.264 decode
    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "lavfi", "-i", f"testsrc2=size={w}x{h}:rate=24:duration={frames/24:.3f}",
            "-frames:v", str(frames),
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
            str(path),
        ],
        check=True,
    )


def main() -> None:
    results = {}
    with tempfile.TemporaryDirectory() as td:
        tmp = pathlib.Path(td)
        for scale, ((w, h), arches) in SWEEP.items():
            clip = tmp / f"in_{scale}x.mp4"
            make_test_clip(clip, w, h, frames=180)
            out_mkv = tmp / f"out_{scale}x.mkv"
            rows = []
            print(f"\n=== {scale}x NATIVE CEILING ({w}x{h} -> 3840x2160, hevc_nvenc p4 bf=3 cq=23, no-cache) ===")
            print(f"{'Arch':<20} {'Params':>9} {'GFLOP':>7} {'MedMs':>7} {'P95Ms':>7} {'NeurFPS':>8} {'E2E_FPS':>8} {'TFLOP/s':>8}")
            for arch in arches:
                m = build_v2_model(arch, scales=(scale,))
                cost = count_flops_and_params(m, h, w, scale=scale)
                asr_path = tmp / f"{arch.replace('/', '_')}_{scale}x.asr"
                export_asr2(m, asr_path, scale=scale)

                b_out = subprocess.check_output(
                    [str(ANIRES_BIN), "bench", "--model", str(asr_path), "--size", f"{w}x{h}", "--frames", "120"],
                    text=True,
                ).strip().splitlines()[-1]
                b = json.loads(b_out)

                u_out = subprocess.check_output(
                    [
                        str(ANIRES_BIN), "upscale", "--model", str(asr_path),
                        "--no-cache", "--no-progress", "--codec", "hevc_nvenc",
                        "--preset", "p4", "--bf", "3", "--cq", "23",
                        str(clip), str(out_mkv),
                    ],
                    text=True,
                ).strip().splitlines()[-1]
                u = json.loads(u_out)

                row = {
                    "arch": arch,
                    "folded_params": cost["folded_params"],
                    "gflops": cost["gflops"],
                    "body_traffic_gb": cost["body_traffic_gb"],
                    "rf_lr": cost["rf_lr"],
                    "median_ms": b["median_ms"],
                    "p95_ms": b["p95_ms"],
                    "neural_fps": b["fps"],
                    "tflops": b["tflops"],
                    "e2e_fps": u["fps"],
                    "e2e_seconds": u["seconds"],
                    "workspace_mib": b["workspace_mib"],
                    "vram_used_mib": b["vram_used_mib"],
                }
                rows.append(row)
                print(
                    f"{arch:<20} {cost['folded_params']:>9,} {cost['gflops']:>7.1f} "
                    f"{b['median_ms']:>7.2f} {b['p95_ms']:>7.2f} {b['fps']:>8.2f} {u['fps']:>8.2f} {b['tflops']:>8.2f}"
                )
            results[f"{scale}x"] = rows

    OUT_JSON.write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nSaved {OUT_JSON}")


if __name__ == "__main__":
    main()
