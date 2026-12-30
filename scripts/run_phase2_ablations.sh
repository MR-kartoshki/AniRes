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

echo ">>> [$(date +%H:%M:%S)] Ablation 1: WSR-Exp48/64 + EdgeRepConv (2x, 5000 steps)"
PYTHONPATH=. python3 -u -m anires.train_v2 \
  --arch WSR-Exp48/64 --edge-rep --scales 2 \
  --steps 5000 --warmup-steps 300 --validate-every 2500 --log-every 1000 --workers 8 \
  --run experiments/runs/a-edgerep-wsr-exp48-64 "${COMMON[@]}"

echo ""
echo ">>> [$(date +%H:%M:%S)] Ablation 2: WSR-Exp48/64 independent 4x (3000 steps)"
PYTHONPATH=. python3 -u -m anires.train_v2 \
  --arch WSR-Exp48/64 --scales 4 \
  --steps 3000 --warmup-steps 200 --validate-every 1500 --log-every 1000 --workers 8 \
  --run experiments/runs/a-indep-4x-wsr-exp48-64 "${COMMON[@]}"

echo ""
echo ">>> [$(date +%H:%M:%S)] Ablation 3: WSR-Exp48/64 joint (2,3,4) (9000 steps = 3000/scale)"
PYTHONPATH=. python3 -u -m anires.train_v2 \
  --arch WSR-Exp48/64 --scales 2 3 4 \
  --steps 9000 --warmup-steps 600 --validate-every 3000 --log-every 1500 --workers 9 \
  --run experiments/runs/a-joint-234-wsr-exp48-64 "${COMMON[@]}"

echo ""
echo ">>> [$(date +%H:%M:%S)] ALL PHASE 2 ABLATIONS COMPLETE"
