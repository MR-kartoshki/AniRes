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
  --paired-dir "$CELANIME"
  --paired-ratio 0.25
  --eval-paired-dir "$CELANIME"
  --eval-temporal
  --temporal-mode confidence
  --temporal-start-frac 0.6
  --temporal-every 4
  --temporal-dir "$SLAYERS"
  --ledger experiments/ledger.jsonl
)

for LAM in 0.005 0.01 0.02; do
  TAG="${LAM/./p}"
  echo ""
  echo ">>> [$(date +%H:%M:%S)] Phase 4B confidence temporal ablation lambda_max=${LAM}"
  PYTHONPATH=. python3 -u -m anires.train_v2 \
    --temporal-weight "$LAM" \
    --run "experiments/runs/t4b-conf-${TAG}-wsr-exp64-128-2x" "${COMMON[@]}"
done

echo ""
echo ">>> [$(date +%H:%M:%S)] Summarizing Phase 4B temporal ablation"
python3 - <<'PY'
import json, pathlib

b1 = json.loads(pathlib.Path("experiments/runs/b1-celanime-wsr-exp64-128-2x/result.json").read_text())
runs = {"0.0": b1}
for lam in ("0.005", "0.01", "0.02"):
    tag = lam.replace(".", "p")
    p = pathlib.Path(f"experiments/runs/t4b-conf-{tag}-wsr-exp64-128-2x/result.json")
    runs[lam] = json.loads(p.read_text())

summary = {}
print(f"\n{'lambda_max':<12} {'FrozenPSNR':>10} {'Y-PSNR':>8} {'SSIM':>7} {'Edge':>8} {'Flat':>8} {'Chroma':>8} {'Phase':>8} {'RealPSNR':>9} {'TempMAE':>9} {'Conf':>6}")
for lam, r in runs.items():
    fv = r["final_eval"]["2x"]
    rp = r["real_paired_eval"]
    te = r["temporal_eval"]
    conf = r.get("temporal_conf_mean", 0.0)
    summary[lam] = {
        "run": r["run"],
        "wall_s": r["wall_s"],
        "temporal_mode": r.get("temporal_mode", "none"),
        "temporal_weight": r.get("temporal_weight", 0.0),
        "temporal_start_frac": r.get("temporal_start_frac", 0.0),
        "temporal_conf_mean": conf,
        "frozen_val": fv,
        "real_paired_eval": rp,
        "temporal_eval": te,
    }
    print(
        f"{lam:<12} {fv['rgb_psnr']:>10.3f} {fv['y_psnr']:>8.3f} {fv['y_ssim']:>7.4f} "
        f"{fv['edge_mae']:>8.5f} {fv['flat_grad_mae']:>8.5f} {fv['chroma_mae']:>8.5f} "
        f"{fv.get('phase_shift_mae', 0.0):>8.5f} {rp['rgb_psnr']:>9.3f} {te['static_temporal_mae']:>9.6f} {conf:>6.3f}"
    )

out = pathlib.Path("experiments/phase4b-temporal-ablation.json")
out.write_text(json.dumps(summary, indent=2) + "\n")
print(f"\nSaved {out}")
PY
