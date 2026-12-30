#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
EXT_ROOT="${ANIRES_EXT_ROOT:-../external}"
DATA_ROOT="${ANIRES_DATA_ROOT:-../private}"
EVAL_MAN="${DATA_ROOT}/frozen-evaluation.jsonl"
CORPUS="${DATA_ROOT}"
ONLINE_MAN="${ANIRES_ONLINE_MANIFEST:-../runs/ct-illus-2x-opt/online-dataset.jsonl}"
SLAYERS="${EXT_ROOT}/slayers-exe1"
CELANIME="${EXT_ROOT}/celanime-v1"
DBZ4X="${EXT_ROOT}/dbz-4x"

COMMON=(
  --edge-rep
  --steps 5000
  --batch 32
  --crop 128
  --lr 3e-4
  --warmup-steps 300
  --seed 86
  --validate-every 2500
  --log-every 1000
  --workers 8
  --crops-per-image 8
  --prefetch 12
  --fast-decode
  --tiled-codec
  --save-best
  --online-manifest "$ONLINE_MAN"
  --corpus-root "$CORPUS"
  --eval-manifest "$EVAL_MAN"
  --eval-temporal
  --temporal-mode confidence
  --temporal-weight 0.02
  --temporal-start-frac 0.7
  --temporal-every 8
  --ledger experiments/ledger.jsonl
)

# 2x: 60+ FPS E2E 4K (multi-source real paired: CelAnime + Berserk + SL + AMN)
for ARCH in "WSR-Exp64/128-B4-NoGate" "WSR-Exp64/128-B4" "WSR-Exp64/128-B3" "WSR-Exp64/64-B6"; do
  TAG="$(echo "$ARCH" | tr '[:upper:]/' '[:lower:]-')"
  RUN_NAME="p5-2x-${TAG}"
  if [[ -f "experiments/runs/${RUN_NAME}/result.json" ]]; then
    echo ">>> [$(date +%H:%M:%S)] Skipping completed ${RUN_NAME}"
    continue
  fi
  echo ""
  echo ">>> [$(date +%H:%M:%S)] Phase 5 2x: ${ARCH}"
  PYTHONPATH=. python3 -u -m anires.train_v2 \
    --arch "$ARCH" --scales 2 \
    --paired-dir "$EXT_ROOT" --paired-multi --paired-ratio 0.25 \
    --eval-paired-dir "$CELANIME" \
    --temporal-dir "$SLAYERS" \
    --run "experiments/runs/${RUN_NAME}" "${COMMON[@]}"
done

# 3x: 60+ FPS E2E 4K
for ARCH in "WSR-Exp128/192-B3" "WSR-Exp128/128-B4" "WSR-Exp64/128-B8"; do
  TAG="$(echo "$ARCH" | tr '[:upper:]/' '[:lower:]-')"
  RUN_NAME="p5-3x-${TAG}"
  if [[ -f "experiments/runs/${RUN_NAME}/result.json" ]]; then
    echo ">>> [$(date +%H:%M:%S)] Skipping completed ${RUN_NAME}"
    continue
  fi
  echo ""
  echo ">>> [$(date +%H:%M:%S)] Phase 5 3x: ${ARCH}"
  PYTHONPATH=. python3 -u -m anires.train_v2 \
    --arch "$ARCH" --scales 3 \
    --run "experiments/runs/${RUN_NAME}" "${COMMON[@]}"
done

# 4x: 60+ FPS E2E 4K (with 4xDBZ_Scans genuine 4x pairs!)
for ARCH in "WSR-Exp128/256-B4" "WSR-Exp128/192-B5"; do
  TAG="$(echo "$ARCH" | tr '[:upper:]/' '[:lower:]-')"
  RUN_NAME="p5-4x-${TAG}"
  if [[ -f "experiments/runs/${RUN_NAME}/result.json" ]]; then
    echo ">>> [$(date +%H:%M:%S)] Skipping completed ${RUN_NAME}"
    continue
  fi
  echo ""
  echo ">>> [$(date +%H:%M:%S)] Phase 5 4x: ${ARCH}"
  PYTHONPATH=. python3 -u -m anires.train_v2 \
    --arch "$ARCH" --scales 4 \
    --paired-dir "$DBZ4X" --paired-ratio 0.25 \
    --eval-paired-dir "$DBZ4X" \
    --run "experiments/runs/${RUN_NAME}" "${COMMON[@]}"
done

echo ""
echo ">>> [$(date +%H:%M:%S)] Summarizing Phase 5 scale-specific tournament"
python3 - <<'PY'
import json, pathlib

groups = {
    "2x": ["p5-2x-wsr-exp64-128-b4-nogate", "p5-2x-wsr-exp64-128-b4", "p5-2x-wsr-exp64-128-b3", "p5-2x-wsr-exp64-64-b6"],
    "3x": ["p5-3x-wsr-exp128-192-b3", "p5-3x-wsr-exp128-128-b4", "p5-3x-wsr-exp64-128-b8"],
    "4x": ["p5-4x-wsr-exp128-256-b4", "p5-4x-wsr-exp128-192-b5"],
}
summary = {}
for sc, runs in groups.items():
    print(f"\n=== {sc} TOURNAMENT ===")
    print(f"{'Arch':<26} {'Params':>9} {'PSNR':>7} {'Y-PSNR':>7} {'SSIM':>7} {'Edge':>8} {'Chroma':>8} {'RealPSNR':>9} {'TempMAE':>9}")
    rows = []
    for rn in runs:
        p = pathlib.Path(f"experiments/runs/{rn}/result.json")
        if not p.exists():
            continue
        r = json.loads(p.read_text())
        fv = r["final_eval"][sc]
        rp = r.get("real_paired_eval", {})
        te = r.get("temporal_eval", {})
        rows.append({
            "run": rn, "arch": r["arch"], "folded_params": r["folded_params"],
            "gflops_1080p": r["gflops_1080p"], "wall_s": r["wall_s"],
            "frozen_val": fv, "real_paired_eval": rp, "temporal_eval": te,
        })
        rp_s = f"{rp['rgb_psnr']:>9.3f}" if rp else "        -"
        print(f"{r['arch']:<26} {r['folded_params']:>9,} {fv['rgb_psnr']:>7.3f} {fv['y_psnr']:>7.3f} "
              f"{fv['y_ssim']:>7.4f} {fv['edge_mae']:>8.5f} {fv['chroma_mae']:>8.5f} {rp_s} {te.get('static_temporal_mae',0):>9.6f}")
    summary[sc] = rows
pathlib.Path("experiments/phase5-scale-tournament.json").write_text(json.dumps(summary, indent=2) + "\n")
print("\nSaved experiments/phase5-scale-tournament.json")
PY
