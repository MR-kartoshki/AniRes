# anires-engine

Standalone C++20/CUDA inference and video upscaling engine for AniRes. Zero Python, PyTorch, or TensorRT runtime dependencies.

## Features

- **Multi-generation Tensor Core kernels**:
  - `mma-v7` (default for Ampere): double-buffered `cp.async.ca` L1-cached weights, `cp.async.cg` streaming activations, `ldmatrix.x4` + `mma.sync.aligned.m16n8k16.f16`, coalesced 16-byte `uint4` epilogue (`22.7 KB` SMEM/CTA, 4 CTAs/SM, 0 spills).
  - `mma-v8-16x16` (default for Ada Lovelace): `16x16` large-tile MMA cutting weight loads 2x and halo overhead to `1.266x` (`42.4 KB` SMEM/CTA, 0 spills).
  - `bw-tma-v9` (default for Blackwell): single-thread TMA bulk async weight copies (`UBLKCP.S.G`), hardware `mbarrier` parity (`SYNCS.*`), and `stmatrix.x4` (`STSM.16.M88.4`) accumulator stores (`22.8 KB` SMEM/CTA, 0 spills).
  - `turing` (default for Turing `sm_75`): low-SMEM `__ldg` L1 weights (`22.7 KB` SMEM/CTA, 2 CTAs/SM on 64 KB SMEM/SM, 0 spills).
  - `fp8-qmma` (opt-in `--precision fp8` on Ada `sm_89` and Consumer Blackwell `sm_120+`): single-K-step `QMMA.16832.F16.E4M3.E4M3` (`39.40 dB` vs FP16 in simulation; never enabled silently).
  - `wmma-v5`: baseline `nvcuda::wmma` kernel retained for comparison and fallback.
- **Persistent on-device autotuner (`anires tune`)**: two-phase CUDA-event sweep across kernels, L2 swizzle `{0, 3, 4}`, horizontal L2 band heights, and L2 persistence. Stored atomically in `${ANIRES_TUNE_CACHE:-$XDG_CACHE_HOME/anires/autotune-v1.json}`.
- **Boundary-clamped tiling & horizontal L2 banding**: `--macro-tile M` and `--band-height H` clamp strictly inside `[0, W) x [0, H)` so `ReLU(bias)` never leaks into zero-padded borders (`68.38 dB` exact parity with full-frame).
- **Zero-copy FFmpeg C API video pipeline**: NVDEC (`AV_PIX_FMT_CUDA`, NV12 & 10-bit P010LE) -> AniRes -> NVENC (`hevc_nvenc`, `h264_nvenc`, `av1_nvenc` on Ada/Blackwell with explicit capability check). Preserves audio, subtitles, attachments, chapters, metadata, PTS, and VFR/CFR timing. Clean `libswscale` software-decode fallback when NVDEC is unavailable.
- **Exact frame caching (`--exact-cache`)**: vectorized 16-byte equality check skips inference on duplicate/held cel frames.

## Build

```bash
cmake -S engine -B engine/build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build engine/build -j
./engine/build/test_anires_engine
```

Flags:
- `-DCMAKE_CUDA_ARCHITECTURES="75;80;86;89;100;120"` (default; emits cubins + PTX forward compatibility).
- `-DANIRES_PORTABLE_CPU=ON` (omit `-march=native`).

## CLI Commands

```bash
# Hardware info & auto-selected defaults
./engine/build/anires info

# Autotune for a specific GPU/model/resolution
./engine/build/anires tune --model models/anires-v1-2x.asr --size 1920x1080

# Upscale video (preserves audio, subtitles, chapters, metadata)
./engine/build/anires upscale --model models/anires-v1-2x.asr input.mkv output.mkv

# Low-latency streaming (stdin/stdout MPEG-TS)
cat input.mkv | ./engine/build/anires upscale --model models/anires-v1-2x.asr --realtime --format mpegts - - > out.ts

# Inference-only benchmark (CUDA Events)
./engine/build/anires bench --model models/anires-v1-2x.asr --size 1920x1080 --frames 120 --kernel auto

# Numerical parity check against reference tensors
./engine/build/anires verify --model models/anires-v1-2x.asr \
  --ref-in engine/ref/ref_in_320x256.f16 \
  --ref-out engine/ref/ref_out_640x512_x2.f16 \
  --size 320x256 --kernel auto

# Reproducible external benchmark suite
./engine/scripts/bench_rtx_suite.sh --models-dir ./models --frames 120 --video sample.mp4

# HTTP remote GPU worker (for Jellyfin or remote pipelines)
./engine/build/anires serve --model models/anires-v1-2x.asr --bind 0.0.0.0 --port 8765
```

### `upscale-4k` Environment Overrides

`ANIRES_BIN`, `ANIRES_MODELS_DIR`, `ANIRES_MODEL`, `ANIRES_MODEL_2X`, `ANIRES_MODEL_3X`, `ANIRES_MODEL_4X`, `ANIRES_CODEC` (`hevc_nvenc`), `ANIRES_PRESET` (`p4`), `ANIRES_CQ` (`23`), `ANIRES_BF` (`3`), `ANIRES_KERNEL` (`auto`), `ANIRES_SWIZZLE` (`auto`), `ANIRES_BAND_HEIGHT` (`auto`), `ANIRES_PRECISION` (`fp16`), `ANIRES_MACRO_TILE` (`0`).

### Worker API

- `GET /health`: returns JSON with `status`, `backend`, `gpu_name`, `gpu_arch`, `cc`, `scale`, `workspace_mib`, `vram_free_mib`, and `vram_total_mib`.
- `POST /v1/upscale`: accepts a video stream body and responds with `video/mp2t` (`X-AniRes-Frames`, `X-AniRes-FPS` headers).

## Validation Status

- **Hardware-verified**: NVIDIA GeForce RTX 3060 Ti (`sm_86`, CUDA 13.5, driver 620.85.02).
- **Compile, `ptxas`, and SASS verified only (no physical silicon tested)**: Turing (`sm_75`), Ampere A100 (`sm_80`), Ada Lovelace (`sm_89`, including `av1_nvenc`), and Blackwell (`sm_100`/`sm_120`).
