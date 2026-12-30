#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
DATA_ROOT="${ANIRES_DATA_ROOT:-../private}"
ONLINE_MAN="${ANIRES_ONLINE_MANIFEST:-../runs/ct-illus-2x-opt/online-dataset.jsonl}"
rm -rf experiments/runs/cal-v1r experiments/runs/cal-ledger.jsonl

STEPS="${STEPS:-5000}"
BATCH="${BATCH:-32}"
CROP="${CROP:-128}"
WORKERS="${WORKERS:-8}"

ARCHS=(
  "V1-R"
  "PU48-5"
  "PU64-4"
  "B48/32-5"
  "H16/48-5"
  "WSR-Exp48/64"
  "PU4-64"
  "PU4-96"
  "DR-PU4-64/16"
)

for ARCH in "${ARCHS[@]}"; do
  SLUG=$(echo "$ARCH" | tr '/A-Z' '-a-z')
  RUN_DIR="experiments/runs/r1-${SLUG}"
  echo ""
  echo ">>> [$(date +%H:%M:%S)] Starting Round 1: ${ARCH} (${STEPS} steps, crop=${CROP})"
  PYTHONPATH=. python3 -u -m anires.train_v2 \
    --arch "$ARCH" \
    --scales 2 \
    --steps "$STEPS" \
    --batch "$BATCH" \
    --crop "$CROP" \
    --lr 3e-4 \
    --warmup-steps 300 \
    --seed 86 \
    --validate-every 2500 \
    --log-every 1000 \
    --workers "$WORKERS" \
    --crops-per-image 8 \
    --prefetch 12 \
    --fast-decode \
    --tiled-codec \
    --save-best \
    --online-manifest "$ONLINE_MAN" \
    --corpus-root "$DATA_ROOT" \
    --eval-manifest "$DATA_ROOT/frozen-evaluation.jsonl" \
    --run "$RUN_DIR" \
    --ledger experiments/ledger.jsonl
done

echo ""
echo ">>> [$(date +%H:%M:%S)] ALL 9 ROUND 1 RUNS COMPLETE"
python3 - <<'PY'
import json, pathlib

ledger = [json.loads(l) for l in pathlib.Path("experiments/ledger.jsonl").read_text().splitlines() if l.strip()]
feas = json.loads(pathlib.Path("experiments/phase1-feasibility.json").read_text())["workloads"]["2x"]
proj_map = {r["arch"]: (r["proj_native_ms"], r["proj_native_fps"]) for r in feas}

rows = []
for r in ledger:
    ev = r["final_eval"]["2x"]
    pms, pfps = proj_map.get(r["arch"], (None, None))
    rows.append({
        "arch": r["arch"],
        "folded_params": r["folded_params"],
        "gflops_1080p": r["gflops_1080p"],
        "rf_lr": r["rf_lr"],
        "proj_native_ms": pms,
        "proj_native_fps": pfps,
        "wall_s": r["wall_s"],
        "crops_per_sec": r["crops_per_sec"],
        **{k: ev[k] for k in ("rgb_psnr", "y_psnr", "y_ssim", "edge_mae", "flat_grad_mae", "chroma_mae", "phase_shift_mae")},
        "by_title": ev["by_title"],
    })
rows.sort(key=lambda x: x["rgb_psnr"], reverse=True)
pathlib.Path("experiments/phase2-round1-summary.json").write_text(json.dumps(rows, indent=2) + "\n")

print(f"\n{'Arch':<14} {'Params':>9} {'GFLOP':>6} {'ProjMs':>6} {'PSNR':>7} {'Y-PSNR':>7} {'SSIM':>6} {'Edge':>7} {'Flat':>7} {'Chroma':>7} {'Phase':>7}")
for r in rows:
    print(f"{r['arch']:<14} {r['folded_params']:>9,} {r['gflops_1080p']:>6.1f} {r['proj_native_ms']:>6.2f} "
          f"{r['rgb_psnr']:>7.3f} {r['y_psnr']:>7.3f} {r['y_ssim']:>6.4f} "
          f"{r['edge_mae']:>7.5f} {r['flat_grad_mae']:>7.5f} {r['chroma_mae']:>7.5f} {r['phase_shift_mae']:>7.5f}")
PY
