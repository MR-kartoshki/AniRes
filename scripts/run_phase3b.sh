#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
EXT_ROOT="${ANIRES_EXT_ROOT:-../external}"
DATA_ROOT="${ANIRES_DATA_ROOT:-../private}"
CELANIME="${EXT_ROOT}/celanime-v1"
SLAYERS="${EXT_ROOT}/slayers-exe1"
EVAL_MAN="${DATA_ROOT}/frozen-evaluation.jsonl"
CORPUS="${DATA_ROOT}"
ONLINE_MAN="${ANIRES_ONLINE_MANIFEST:-../runs/ct-illus-2x-opt/online-dataset.jsonl}"

echo ">>> [$(date +%H:%M:%S)] Baseline eval of Round 2 synthetic-only WSR-Exp64/128"
PYTHONPATH=. python3 - <<PY
import json, pathlib, torch
from anires.v2_models import build_v2_model
from anires.external_data import evaluate_real_paired, evaluate_temporal_consistency

ckpt = torch.load("experiments/runs/r2-wsr-exp64-128-2x/best.pt", map_location="cpu", weights_only=False)
m = build_v2_model(ckpt["arch"], scales=tuple(ckpt["scales"]), edge_rep=ckpt["edge_rep"])
m.load_state_dict(ckpt["ema"])
m = m.cuda().eval()
dev = torch.device("cuda")
rp = evaluate_real_paired(m, pathlib.Path("$CELANIME"), 2, dev)
te = evaluate_temporal_consistency(m, pathlib.Path("$EVAL_MAN"), pathlib.Path("$CORPUS"), 2, dev)
base = {"run": "r2-wsr-exp64-128-2x", "frozen_val": ckpt["metrics"]["2x"], "real_paired_eval": rp, "temporal_eval": te}
pathlib.Path("experiments/runs/b0-baseline-eval.json").write_text(json.dumps(base, indent=2) + "\n")
print("BASELINE:", json.dumps(base, indent=2))
PY

COMMON=(
  --arch WSR-Exp64/128
  --edge-rep
  --scales 2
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
  --eval-paired-dir "$CELANIME"
  --ledger experiments/ledger.jsonl
)

echo ""
echo ">>> [$(date +%H:%M:%S)] Ablation B1: WSR-Exp64/128 + CelAnime V1 (paired_ratio=0.25)"
PYTHONPATH=. python3 -u -m anires.train_v2 \
  --paired-dir "$CELANIME" --paired-ratio 0.25 \
  --run experiments/runs/b1-celanime-wsr-exp64-128-2x "${COMMON[@]}"

echo ""
echo ">>> [$(date +%H:%M:%S)] Ablation B2: WSR-Exp64/128 + Slayers-EXE1 temporal (weight=0.05)"
PYTHONPATH=. python3 -u -m anires.train_v2 \
  --temporal-dir "$SLAYERS" --temporal-weight 0.05 \
  --run experiments/runs/b2-temporal-wsr-exp64-128-2x "${COMMON[@]}"

echo ""
echo ">>> [$(date +%H:%M:%S)] Summarizing Phase 3B"
python3 - <<'PY'
import json, pathlib
b0 = json.loads(pathlib.Path("experiments/runs/b0-baseline-eval.json").read_text())
b1 = json.loads(pathlib.Path("experiments/runs/b1-celanime-wsr-exp64-128-2x/result.json").read_text())
b2 = json.loads(pathlib.Path("experiments/runs/b2-temporal-wsr-exp64-128-2x/result.json").read_text())

summary = {
    "baseline_synthetic_only": b0,
    "b1_plus_celanime_v1": {
        "run": b1["run"], "wall_s": b1["wall_s"], "paired_ratio": b1["paired_ratio"],
        "frozen_val": b1["final_eval"]["2x"], "real_paired_eval": b1["real_paired_eval"], "temporal_eval": b1["temporal_eval"],
    },
    "b2_plus_slayers_temporal": {
        "run": b2["run"], "wall_s": b2["wall_s"], "temporal_weight": b2["temporal_weight"],
        "frozen_val": b2["final_eval"]["2x"], "real_paired_eval": b2["real_paired_eval"], "temporal_eval": b2["temporal_eval"],
    },
}
pathlib.Path("experiments/phase3b-data-ablations.json").write_text(json.dumps(summary, indent=2) + "\n")

print(f"\n{'Variant':<26} {'FrozenPSNR':>10} {'Edge':>8} {'Chroma':>8} {'RealPSNR':>9} {'RealEdge':>8} {'TempMAE':>9}")
for label, fv, rp, te in (
    ("Synth only (R2 winner)", b0["frozen_val"], b0["real_paired_eval"], b0["temporal_eval"]),
    ("+ CelAnime V1 (25%)", b1["final_eval"]["2x"], b1["real_paired_eval"], b1["temporal_eval"]),
    ("+ Slayers temporal (0.05)", b2["final_eval"]["2x"], b2["real_paired_eval"], b2["temporal_eval"]),
):
    print(f"{label:<26} {fv['rgb_psnr']:>10.3f} {fv['edge_mae']:>8.5f} {fv['chroma_mae']:>8.5f} "
          f"{rp['rgb_psnr']:>9.3f} {rp['edge_mae']:>8.5f} {te['static_temporal_mae']:>9.6f}")
PY
