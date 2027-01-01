#!/usr/bin/bash
set -euo pipefail
export LC_NUMERIC=C

# Reproducible multi-generation NVIDIA RTX benchmark, autotune, and parity suite for AniRes.
# Zero Python, PyTorch, or TensorRT runtime dependencies.

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd -- "$SCRIPT_DIR/../.." && pwd)
BIN=${ANIRES_BIN:-$REPO_ROOT/engine/build/anires}
MODELS_DIR=${ANIRES_MODELS_DIR:-$REPO_ROOT/models}
REF_DIR=${ANIRES_REF_DIR:-$REPO_ROOT/engine/ref}

OUT_DIR="./rtx-bench-results"
FRAMES=120
VIDEO=""
SKIP_TUNE=0

while (( $# )); do
    case $1 in
        --bin) BIN=$2; shift 2 ;;
        --models-dir) MODELS_DIR=$2; shift 2 ;;
        --ref-dir) REF_DIR=$2; shift 2 ;;
        --out-dir) OUT_DIR=$2; shift 2 ;;
        --frames) FRAMES=$2; shift 2 ;;
        --video) VIDEO=$2; shift 2 ;;
        --skip-tune) SKIP_TUNE=1; shift ;;
        -h|--help)
            cat <<'EOF'
Usage: bench_rtx_suite.sh [--bin PATH] [--models-dir DIR] [--ref-dir DIR] [--out-dir DIR] [--frames N] [--video CLIP.mp4] [--skip-tune]

Expects model weights under --models-dir (default: ./models):
  anires-v1-2x.asr, anires-v1-3x.asr, anires-v1-4x.asr
Optional parity reference tensors under --ref-dir:
  ref_in_320x256.f16, ref_out_640x512_x2.f16
EOF
            exit 0
            ;;
        *) printf 'Unknown option: %s\n' "$1" >&2; exit 2 ;;
    esac
done

M2="$MODELS_DIR/anires-v1-2x.asr"
M3="$MODELS_DIR/anires-v1-3x.asr"
M4="$MODELS_DIR/anires-v1-4x.asr"
RIN="$REF_DIR/ref_in_320x256.f16"
ROUT="$REF_DIR/ref_out_640x512_x2.f16"

if [[ ! -x $BIN ]]; then
    printf 'Engine binary not found or not executable: %s\n' "$BIN" >&2
    exit 1
fi
if [[ ! -r $M2 ]]; then
    printf '2x model not found: %s (pass --models-dir DIR)\n' "$M2" >&2
    exit 1
fi

mkdir -p "$OUT_DIR"
STAMP=$(date +%Y%m%d-%H%M%S)
JSONL="$OUT_DIR/rtx-bench-$STAMP.jsonl"
MD="$OUT_DIR/rtx-bench-$STAMP.md"
TUNE_CACHE="$OUT_DIR/autotune.json"
: > "$JSONL"

json_str() { sed -n "s/.*\"${2}\":\"\([^\"]*\)\".*/\1/p" <<< "$1" | head -n1; }
json_num() { sed -n "s/.*\"${2}\":\([0-9.-]*\).*/\1/p" <<< "$1" | head -n1; }
json_bool() { sed -n "s/.*\"${2}\":\(true\|false\).*/\1/p" <<< "$1" | head -n1; }

echo "=== 1. Hardware info ==="
INFO=$("$BIN" info)
echo "$INFO"
printf '{"phase":"info","data":%s}\n' "$INFO" >> "$JSONL"

GPU_NAME=$(json_str "$INFO" name)
GPU_ARCH=$(json_str "$INFO" arch)
GPU_CC=$(json_str "$INFO" cc)
GPU_SMS=$(json_num "$INFO" sm_count)
GPU_L2=$(json_num "$INFO" l2_bytes)
DEF_KERN=$(json_str "$INFO" default_kernel)
DEF_BAND=$(json_num "$INFO" recommended_band_height)
HAS_TC=$(json_bool "$INFO" has_tensor_cores)
HAS_MMA=$(json_bool "$INFO" has_mma_m16n8k16)
HAS_TMA=$(json_bool "$INFO" has_tma_stmatrix)
HAS_FP8=$(json_bool "$INFO" has_fp8_qmma)
HAS_AV1_ENC=$(json_bool "$INFO" has_nvenc_av1)
HAS_HEVC_BF=$(json_bool "$INFO" has_nvenc_hevc_bframes)

{
    printf '# AniRes RTX Benchmark Report (%s)\n\n' "$STAMP"
    printf -- '- **GPU**: %s (`%s`, CC `%s`, `%s` SMs, L2 `%s` B)\n' "$GPU_NAME" "$GPU_ARCH" "$GPU_CC" "$GPU_SMS" "$GPU_L2"
    printf -- '- **Default kernel**: `%s` | **Recommended band height**: `%s`\n' "$DEF_KERN" "$DEF_BAND"
    printf -- '- **Features**: `tensor_cores=%s` `mma_m16n8k16=%s` `tma_stmatrix=%s` `fp8_qmma=%s` `nvenc_av1=%s` `nvenc_hevc_bf=%s`\n' \
        "$HAS_TC" "$HAS_MMA" "$HAS_TMA" "$HAS_FP8" "$HAS_AV1_ENC" "$HAS_HEVC_BF"
    printf -- '- **Frames per run**: `%s`\n\n' "$FRAMES"
} > "$MD"

if [[ -r $RIN && -r $ROUT ]]; then
    echo "=== 2. Numerical parity checks ==="
    {
        printf '## Parity Verification (`320x256 -> 640x512`)\n\n'
        printf '| Kernel | Precision | Macro-tile | Band H | Max Diff | Mean Diff | PSNR (dB) |\n'
        printf '| --- | --- | ---: | ---: | ---: | ---: | ---: |\n'
    } >> "$MD"

    verify_one() {
        local k=$1 prec=$2 mt=$3 bh=$4 line
        line=$("$BIN" verify --model "$M2" --ref-in "$RIN" --ref-out "$ROUT" \
            --size 320x256 --macro-tile "$mt" --band-height "$bh" --kernel "$k" --precision "$prec" --swizzle 0)
        echo "  $line"
        printf '{"phase":"verify","data":%s}\n' "$line" >> "$JSONL"
        printf '| `%s` | `%s` | %s | %s | %s | %s | %s |\n' \
            "$(json_str "$line" kernel)" "$prec" "$mt" "$bh" \
            "$(json_num "$line" max_diff)" "$(json_num "$line" mean_diff)" "$(json_num "$line" psnr_db)" >> "$MD"
    }

    verify_one auto fp16 0 0
    verify_one turing fp16 0 0
    verify_one wmma-v5 fp16 0 0
    if [[ $HAS_MMA == "true" ]]; then
        verify_one mma-v7 fp16 0 0
        verify_one mma-v8-16x16 fp16 0 0
    fi
    if [[ $HAS_TMA == "true" ]]; then verify_one bw-tma-v9 fp16 0 0; fi
    verify_one auto fp16 128 0
    verify_one auto fp16 0 128
    if [[ $HAS_FP8 == "true" ]]; then verify_one fp8-qmma fp8 0 0; fi
    printf '\n' >> "$MD"
else
    echo "=== 2. Parity checks skipped (reference tensors not found in $REF_DIR) ==="
fi

if (( ! SKIP_TUNE )); then
    echo "=== 3. On-device autotune (isolated cache: $TUNE_CACHE) ==="
    rm -f "$TUNE_CACHE"
    tline=$("$BIN" tune --model "$M2" --size 1920x1080 --force --tune-cache "$TUNE_CACHE" 2>&1 | tail -n1)
    echo "  $tline"
    printf '{"phase":"tune","data":%s}\n' "$tline" >> "$JSONL"
    {
        printf '## On-Device Autotune Winner (`2x 1920x1080 fp16`)\n\n```json\n%s\n```\n\n' "$tline"
    } >> "$MD"
fi

echo "=== 4. Inference-only benchmarks ==="
{
    printf '## Inference-Only Benchmarks\n\n'
    printf '| Scale | Size | Kernel | Prec | Swizzle | Band H | Macro-tile | Median (ms) | P95 (ms) | FPS | TFLOPS |\n'
    printf '| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n'
} >> "$MD"

run_bench() {
    local label=$1 model=$2 sz=$3 kern=$4 prec=$5 sw=$6 bh=$7 mt=$8
    [[ -r $model ]] || return 0
    local extra=()
    if [[ $kern == "auto" && $sw == "auto" && $bh == "auto" && -r $TUNE_CACHE ]]; then
        extra+=(--tune-cache "$TUNE_CACHE")
    fi
    local line
    line=$("$BIN" bench --model "$model" --size "$sz" --frames "$FRAMES" \
        --kernel "$kern" --precision "$prec" --swizzle "$sw" --band-height "$bh" --macro-tile "$mt" "${extra[@]}")
    echo "  [$label] $line"
    printf '{"phase":"bench","label":"%s","data":%s}\n' "$label" "$line" >> "$JSONL"
    printf '| %s | `%s` | `%s` | `%s` | %s | %s | %s | %s | %s | **%s** | %s |\n' \
        "$label" "$sz" "$(json_str "$line" kernel)" "$(json_str "$line" precision)" \
        "$(json_num "$line" swizzle_log2)" "$(json_num "$line" band_height)" "$mt" \
        "$(json_num "$line" median_ms)" "$(json_num "$line" p95_ms)" \
        "$(json_num "$line" fps)" "$(json_num "$line" tflops)" >> "$MD"
}

run_bench "2x-tuned" "$M2" "1920x1080" auto fp16 auto auto 0
for k in turing wmma-v5; do run_bench "2x" "$M2" "1920x1080" "$k" fp16 0 0 0; done
if [[ $HAS_MMA == "true" ]]; then
    run_bench "2x" "$M2" "1920x1080" mma-v7 fp16 0 0 0
    run_bench "2x" "$M2" "1920x1080" mma-v8-16x16 fp16 0 0 0
fi
if [[ $HAS_TMA == "true" ]]; then run_bench "2x" "$M2" "1920x1080" bw-tma-v9 fp16 0 0 0; fi
if [[ $HAS_FP8 == "true" ]]; then run_bench "2x-fp8" "$M2" "1920x1080" fp8-qmma fp8 0 0 0; fi
run_bench "2x-sw3" "$M2" "1920x1080" "$DEF_KERN" fp16 3 0 0
run_bench "2x-sw4" "$M2" "1920x1080" "$DEF_KERN" fp16 4 0 0
run_bench "2x-band128" "$M2" "1920x1080" "$DEF_KERN" fp16 0 128 0
run_bench "2x-mt512" "$M2" "1920x1080" "$DEF_KERN" fp16 0 0 512

for k in "$DEF_KERN" turing; do
    run_bench "3x" "$M3" "1280x720" "$k" fp16 0 0 0
    run_bench "4x" "$M4" "960x540" "$k" fp16 0 0 0
done
if [[ $HAS_MMA == "true" ]]; then
    run_bench "3x" "$M3" "1280x720" mma-v8-16x16 fp16 0 0 0
    run_bench "4x" "$M4" "960x540" mma-v8-16x16 fp16 0 0 0
fi
if [[ $HAS_FP8 == "true" ]]; then
    run_bench "3x-fp8" "$M3" "1280x720" fp8-qmma fp8 0 0 0
    run_bench "4x-fp8" "$M4" "960x540" fp8-qmma fp8 0 0 0
fi
printf '\n' >> "$MD"

if [[ -n $VIDEO && -r $VIDEO ]]; then
    echo "=== 5. End-to-end video benchmarks ($VIDEO) ==="
    {
        printf '## End-to-End Video Benchmarks\n\n'
        printf '| Codec | Preset | BF | Prec | Frames | Seconds | FPS | Output |\n'
        printf '| --- | --- | ---: | --- | ---: | ---: | ---: | --- |\n'
    } >> "$MD"
    TMP_VID=$(mktemp -d -- "$OUT_DIR/.tmp-vid.XXXXXX")
    trap 'rm -rf -- "$TMP_VID"' EXIT

    run_vid() {
        local codec=$1 preset=$2 bf=$3 prec=$4 ext=$5 line
        local out="$TMP_VID/out-${codec}-${preset}-bf${bf}-${prec}.${ext}"
        line=$("$BIN" upscale --model "$M2" --codec "$codec" --preset "$preset" --bf "$bf" \
            --precision "$prec" --no-cache --no-progress "$VIDEO" "$out")
        echo "  [$codec $preset bf=$bf $prec] $line"
        printf '{"phase":"video","codec":"%s","preset":"%s","bf":%s,"precision":"%s","data":%s}\n' \
            "$codec" "$preset" "$bf" "$prec" "$line" >> "$JSONL"
        printf '| `%s` | `%s` | %s | `%s` | %s | %s | **%s** | `%s` |\n' \
            "$codec" "$preset" "$bf" "$prec" "$(json_num "$line" frames)" "$(json_num "$line" seconds)" \
            "$(json_num "$line" fps)" "$(json_str "$line" out)" >> "$MD"
    }

    if [[ $HAS_HEVC_BF == "true" ]]; then
        run_vid hevc_nvenc p4 3 fp16 mp4
    fi
    run_vid hevc_nvenc p3 0 fp16 mp4
    if [[ $HAS_AV1_ENC == "true" ]]; then run_vid av1_nvenc p4 3 fp16 mkv; fi
    printf '\n' >> "$MD"
fi

echo "=== Saved results ==="
echo "  JSONL: $JSONL"
echo "  Markdown: $MD"
