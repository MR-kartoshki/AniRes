#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TRITON_DEFAULT_FP_FUSION=1
export PYTHONUNBUFFERED=1

PY="${ANIRES_PYTHON:-python3}"
DATA_ROOT="${ANIRES_DATA_ROOT:-../private}"
EXT_ROOT="${ANIRES_EXT_ROOT:-../external}"
ONLINE_MAN="${ANIRES_ONLINE_MANIFEST:-${DATA_ROOT}/v2-online-dataset.jsonl}"
EVAL_MAN="${ANIRES_EVAL_MANIFEST:-${DATA_ROOT}/frozen-evaluation.jsonl}"
SLAYERS="${EXT_ROOT}/slayers-exe1"
CELANIME="${EXT_ROOT}/celanime-v1"
DBZ4X="${EXT_ROOT}/dbz-4x"
ANIRES_BIN="${ANIRES_BIN:-engine/build/anires}"
EXPORT_DIR="${ANIRES_EXPORT_DIR:-experiments/releases/v2}"
STAGE2_PRESET="${ANIRES_STAGE2_PRESET:-dists_lpips}"
PERCEPTUAL_EVERY="${ANIRES_PERCEPTUAL_EVERY:-4}"
TEMPORAL_EVERY="${ANIRES_TEMPORAL_EVERY:-8}"

mkdir -p "$EXPORT_DIR" experiments/runs

run_stage() {
  local run_dir="$1"
  shift
  if [[ -f "${run_dir}/result.json" ]]; then
    echo ">>> [$(date '+%F %T')] Skipping completed ${run_dir}"
    return 0
  fi
  local extra=()
  if [[ -f "${run_dir}/latest.pt" ]]; then
    echo ">>> [$(date '+%F %T')] Resuming ${run_dir} from latest.pt"
    extra+=(--resume "${run_dir}/latest.pt")
  else
    echo ">>> [$(date '+%F %T')] Starting ${run_dir}"
  fi
  "$PY" -u -m anires.train_v2 --run "$run_dir" "${extra[@]}" "$@"
}

export_and_verify() {
  local scale="$1"
  local ckpt="$2"
  local tag="$3"
  local asr_out="${EXPORT_DIR}/anires-v2-${scale}x-${tag}.asr"
  local ref_dir="${EXPORT_DIR}/ref-${scale}x-${tag}"
  if [[ -f "$asr_out" ]]; then
    echo ">>> [$(date '+%F %T')] Export already exists: ${asr_out}"
    return 0
  fi
  echo ">>> [$(date '+%F %T')] Exporting ${scale}x (${ckpt}) -> ${asr_out}"
  "$PY" -m anires.export_asr2 \
    --ckpt "$ckpt" --scale "$scale" --out "$asr_out" --dump-ref "$ref_dir" --ref-size 256x256
  if [[ -x "$ANIRES_BIN" && -f "${ref_dir}/ref_in_${scale}x.f16" ]]; then
    echo ">>> [$(date '+%F %T')] Verifying native parity for ${asr_out}"
    "$ANIRES_BIN" verify \
      --model "$asr_out" \
      --ref-in "${ref_dir}/ref_in_${scale}x.f16" \
      --ref-out "${ref_dir}/ref_out_${scale}x.f16" \
      --size 256x256 || echo "WARN: verify returned non-zero for ${asr_out}"
    rm -rf "$ref_dir"
  fi
}

run_scale() {
  local scale="$1"
  local arch="$2"
  local workers="$3"
  local super_batch="$4"
  local s1_steps="$5"
  local s2_steps="$6"
  shift 6
  local scale_args=("$@")

  local s1_dir="experiments/runs/prod-v2-${scale}x-s1-fidelity"
  local s2_dir="experiments/runs/prod-v2-${scale}x-s2-${STAGE2_PRESET}"

  local common=(
    --arch "$arch" --edge-rep --scales "$scale"
    --batch 32 --crop 128 --seed 86
    --channels-last --compile-mode default
    --online-manifest "$ONLINE_MAN"
    --corpus-root "$DATA_ROOT"
    --eval-manifest "$EVAL_MAN"
    --workers "$workers" --crops-per-image 16 --prefetch 16 --super-batch "$super_batch"
    --tiled-codec --fast-decode
    --temporal-mode confidence --temporal-weight 0.02 --temporal-every "$TEMPORAL_EVERY"
    --save-best --eval-temporal
    --ledger experiments/ledger.jsonl
    "${scale_args[@]}"
  )

  # Stage 1: Fidelity convergence with late-ramped confidence-weighted temporal loss
  run_stage "$s1_dir" \
    "${common[@]}" \
    --steps "$s1_steps" --lr 3e-4 --warmup-steps 1000 \
    --loss-preset fidelity --temporal-start-frac 0.7 \
    --validate-every 10000 --log-every 1000 --save-every 10000

  # Stage 2: Sparse perceptual + frequency + confidence-weighted temporal fine-tuning
  local s1_ckpt="${s1_dir}/best.pt"
  [[ -f "$s1_ckpt" ]] || s1_ckpt="${s1_dir}/latest.pt"
  run_stage "$s2_dir" \
    "${common[@]}" \
    --init-from "$s1_ckpt" \
    --steps "$s2_steps" --lr 1e-4 --warmup-steps 500 \
    --loss-preset "$STAGE2_PRESET" \
    --perceptual-start-frac 0.0 --perceptual-ramp-steps 1000 \
    --perceptual-every "$PERCEPTUAL_EVERY" \
    --temporal-start-frac 0.0 \
    --validate-every 5000 --log-every 1000 --save-every 5000

  local s2_ckpt="${s2_dir}/latest.pt"
  [[ -f "$s2_ckpt" ]] || s2_ckpt="${s2_dir}/best.pt"
  export_and_verify "$scale" "$s2_ckpt" "$STAGE2_PRESET"
}

echo "=== AniRes v2 Production Pipeline (2x -> 3x -> 4x) | stage2=${STAGE2_PRESET} perc_every=${PERCEPTUAL_EVERY} temp_every=${TEMPORAL_EVERY} ==="

# 2x: WSR-Exp64/128-B4-NoGate (625k, 67.46 FPS E2E 4K)
run_scale 2 "WSR-Exp64/128-B4-NoGate" 12 128 120000 30000 \
  --paired-dir "$EXT_ROOT" --paired-multi --paired-ratio 0.25 \
  --eval-paired-dir "$CELANIME" \
  --temporal-dir "$SLAYERS"

# 3x: WSR-Exp128/192-B3 (1.52M, 61.73 FPS E2E 4K)
run_scale 3 "WSR-Exp128/192-B3" 10 64 100000 25000

# 4x: WSR-Exp128/256-B4 (2.66M, 62.70 FPS E2E 4K)
run_scale 4 "WSR-Exp128/256-B4" 8 64 100000 25000 \
  --paired-dir "$DBZ4X" --paired-ratio 0.25 \
  --eval-paired-dir "$DBZ4X"

echo "=== [$(date '+%F %T')] ALL SCALES COMPLETE ==="
