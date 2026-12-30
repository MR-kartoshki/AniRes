#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
DATA_ROOT="${ANIRES_DATA_ROOT:-../private}"
ONLINE_MAN="${ANIRES_ONLINE_MANIFEST:-../runs/ct-illus-2x-opt/online-dataset.jsonl}"
COMMON=(
  --batch 32
  --crop 128
  --lr 3e-4
  --seed 86
  --edge-rep
  --crops-per-image 8
  --prefetch 12
  --fast-decode
  --tiled-codec
  --save-best
  --online-manifest "$ONLINE_MAN"
  --corpus-root "$DATA_ROOT"
  --eval-manifest "$DATA_ROOT/frozen-evaluation.jsonl"
  --ledger experiments/ledger.jsonl
)

ARCHS_2X=(
  "WSR-Exp64/96"
  "WSR-Exp64/96-Near"
  "WSR-Exp64/128"
  "WSR-Exp64/96-B6"
  "PU64-6"
  "DR-Exp64/96-16"
)

for ARCH in "${ARCHS_2X[@]}"; do
  SLUG=$(echo "$ARCH" | tr '/A-Z' '-a-z')
  RUN_DIR="experiments/runs/r2-${SLUG}-2x"
  echo ""
  echo ">>> [$(date +%H:%M:%S)] Starting Round 2 (2x): ${ARCH} (5000 steps, edge_rep=True)"
  PYTHONPATH=. python3 -u -m anires.train_v2 \
    --arch "$ARCH" --scales 2 \
    --steps 5000 --warmup-steps 300 --validate-every 2500 --log-every 1000 --workers 8 \
    --run "$RUN_DIR" "${COMMON[@]}"
done

ARCHS_4X=(
  "WSR-Exp64/96-Near"
  "WSR-Exp96/128"
)

for ARCH in "${ARCHS_4X[@]}"; do
  SLUG=$(echo "$ARCH" | tr '/A-Z' '-a-z')
  RUN_DIR="experiments/runs/r2-${SLUG}-4x"
  echo ""
  echo ">>> [$(date +%H:%M:%S)] Starting Round 2 (4x): ${ARCH} (3000 steps, edge_rep=True)"
  PYTHONPATH=. python3 -u -m anires.train_v2 \
    --arch "$ARCH" --scales 4 \
    --steps 3000 --warmup-steps 200 --validate-every 1500 --log-every 1000 --workers 8 \
    --run "$RUN_DIR" "${COMMON[@]}"
done

echo ""
echo ">>> [$(date +%H:%M:%S)] ALL ROUND 2 RUNS COMPLETE"
python3 - <<'PY'
import json, pathlib

ledger = [json.loads(l) for l in pathlib.Path("experiments/ledger.jsonl").read_text().splitlines() if l.strip()]
feas = json.loads(pathlib.Path("experiments/phase3-feasibility.json").read_text())["workloads"]
proj_2x = {r["arch"]: (r["proj_native_ms"], r["proj_native_fps"]) for r in feas["2x"]}
proj_4x = {r["arch"]: (r["proj_native_ms"], r["proj_native_fps"]) for r in feas["4x"]}

rows_2x, rows_4x = [], []
for r in ledger:
    if r["run"].startswith("r2-") and r["run"].endswith("-2x"):
        ev = r["final_eval"]["2x"]
        pms, pfps = proj_2x.get(r["arch"], (None, None))
        rows_2x.append({"run": r["run"], "arch": r["arch"], "params": r["folded_params"], "gflops": r["gflops_1080p"], "proj_ms": pms, "proj_fps": pfps, "wall_s": r["wall_s"], **{k: ev[k] for k in ("rgb_psnr", "y_psnr", "y_ssim", "edge_mae", "flat_grad_mae", "chroma_mae", "phase_shift_mae")}})
    elif r["run"].startswith("r2-") and r["run"].endswith("-4x"):
        ev = r["final_eval"]["4x"]
        pms, pfps = proj_4x.get(r["arch"], (None, None))
        rows_4x.append({"run": r["run"], "arch": r["arch"], "params": r["folded_params"], "gflops": r["gflops_1080p"], "proj_ms": pms, "proj_fps": pfps, "wall_s": r["wall_s"], **{k: ev[k] for k in ("rgb_psnr", "y_psnr", "y_ssim", "edge_mae", "flat_grad_mae", "chroma_mae", "phase_shift_mae")}})

rows_2x.sort(key=lambda x: x["rgb_psnr"], reverse=True)
rows_4x.sort(key=lambda x: x["rgb_psnr"], reverse=True)
pathlib.Path("experiments/phase3-round2-summary.json").write_text(json.dumps({"2x": rows_2x, "4x": rows_4x}, indent=2) + "\n")

print("\n=== ROUND 2 (2x, 5k steps, edge_rep=True) ===")
print(f"{'Arch':<18} {'Params':>9} {'GFLOP':>6} {'ProjMs':>6} {'PSNR':>7} {'Y-PSNR':>7} {'SSIM':>6} {'Edge':>7} {'Flat':>7} {'Chroma':>7} {'Phase':>7}")
for r in rows_2x:
    print(f"{r['arch']:<18} {r['params']:>9,} {r['gflops']:>6.1f} {r['proj_ms']:>6.2f} {r['rgb_psnr']:>7.3f} {r['y_psnr']:>7.3f} {r['y_ssim']:>6.4f} {r['edge_mae']:>7.5f} {r['flat_grad_mae']:>7.5f} {r['chroma_mae']:>7.5f} {r['phase_shift_mae']:>7.5f}")

print("\n=== ROUND 2 (4x, 3k steps, edge_rep=True) ===")
for r in rows_4x:
    print(f"{r['arch']:<18} {r['params']:>9,} {r['gflops']:>6.1f} {r['proj_ms']:>6.2f} {r['rgb_psnr']:>7.3f} {r['y_psnr']:>7.3f} {r['y_ssim']:>6.4f} {r['edge_mae']:>7.5f} {r['flat_grad_mae']:>7.5f} {r['chroma_mae']:>7.5f} {r['phase_shift_mae']:>7.5f}")
PY
