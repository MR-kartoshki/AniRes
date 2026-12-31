# AniRes

> [!NOTE]
> **AniRes v2.0.0**: Now live across **`2x`, `3x`, and `4x`** with **`~60-69 FPS` sustained end-to-end 4K** on an RTX 3060 Ti (`ASR2` `p=2` `WSR-Exp`, `40 - 46 TFLOP/s` SM80+ native CUDA kernels, curated real-paired mixes, confidence-weighted ramped temporal consistency, and sparse `DISTS+LPIPS` Stage 2 fine-tuning). Full development record in **[docs/V2_PROGRESS.md](docs/V2_PROGRESS.md)** and **[docs/V2_DESIGN.md](docs/V2_DESIGN.md)**. Weights: **[MR-kartoshki/AniRes-v2](https://huggingface.co/MR-kartoshki/AniRes-v2)** (previous stable **[v1.0.0](https://github.com/MR-kartoshki/AniRes/releases/tag/v1.0.0)** / **[MR-kartoshki/AniRes-v1](https://huggingface.co/MR-kartoshki/AniRes-v1)** preserved).

## AniRes v2 Production Benchmarks (`RTX 3060 Ti`, `sm_86`)

All three scales exported to both native `ASR2` FP16 `.asr` (`62.50 - 65.97 dB` parity vs PyTorch FP32) and folded `.safetensors` (`0.00e+00` bit-for-bit FP32 parity). Full JSONs: [v2-sustained-e2e-benchmarks.json](experiments/v2-sustained-e2e-benchmarks.json) and [v2-final-benchmarks.json](experiments/v2-final-benchmarks.json).

### 1. Sustained Real-Anime Uncached E2E 4K Throughput (Measured, `120 - 125s`)

Measured on two 2+ minute real-anime H.264 clips (`Clip A`: `125s / 3,750f`, `Clip B`: `120s / 3,600f`; `hevc_nvenc p4 bf=3 cq=23`, `--no-cache`). Initialization and encoder flush (`0.25 - 0.30s`) are separated from steady-state loop FPS.

| Scale | Model | Clip A Steady / Wall FPS | Clip B Steady / Wall FPS | Init + Flush | Clocks / Power / Temp |
| --- | --- | ---: | ---: | ---: | --- |
| **`2x`** | **`AniRes v2 2x`** (`625k`) | **`69.03`** / `68.71` (`54.33s`) | **`67.55`** / `67.21` (`53.30s`) | `0.25 - 0.27s` | `1739 - 1760 MHz`, `210 W`, `64 - 69 C` |
| `2x` | `AniRes v1 2x` (`148k`) | `59.83` / `59.55` (`62.67s`) | - | `0.30s` | `1637 MHz`, `207 W`, `70 C` |
| **`3x`** | **`AniRes v2 3x`** (`1.52M`) | **`60.09`** / `59.83` (`62.41s`) | **`59.90`** / `59.64` (`60.10s`) | `0.26 - 0.27s` | `1753 - 1762 MHz`, `210 W`, `71 C` |
| **`4x`** | **`AniRes v2 4x`** (`2.66M`) | **`63.76`** / `63.47` (`58.82s`) | **`63.30`** / `63.01` (`56.87s`) | `0.26s` | `1765 - 1771 MHz`, `210 W`, `72 C` |

*200-frame synthetic neural ceiling (`anires bench`, `P2`, `210 W`): `2x` `14.32 ms` (`69.82 FPS`, `46.38 TFLOP/s`), `3x` `16.22 ms` (`61.64 FPS`, `43.02 TFLOP/s`), `4x` `15.42 ms` (`64.86 FPS`, `44.71 TFLOP/s`). Short 180-frame `testsrc2` runs including cold init/flush measured lower (`58.91 / 54.94 / 56.39 FPS`) because `~0.26s` startup accounts for ~9% of a 3-second run.*

### 2. Quantitative Quality & Perceptual Benchmarks (`2x`, `3x`, `4x`)

#### `2x` (`1080p -> 4K`, `WSR-Exp64/128-B4-NoGate`, `625k`)

| Model | CRF22 PSNR / LPIPSv / DISTS | CRF28 PSNR / LPIPSv / DISTS | CelAnime PSNR / LPIPSv / DISTS | Berserk PSNR / LPIPSv / DISTS | TempMAE |
| --- | --- | --- | --- | --- | ---: |
| `AnimeJaNai V3.1 Perf` (`74.47 FPS` E2E*) | `33.906 / 0.2743 / 0.1514` | `31.691 / 0.3320 / 0.1964` | `31.360 / 0.2368 / 0.1430` | `31.404 / 0.3317 / 0.1683` | `0.007313` |
| `AnimeJaNai V3.1 Bal` (`36.93 FPS` E2E*) | `34.000 /` **`0.2700 / 0.1475`** | `31.808 / 0.3286 /` **`0.1908`** | `31.441 / 0.2350 / 0.1430` | `31.459 /` **`0.3279 / 0.1654`** | `0.007294` |
| `AniRes v1 2x` | `35.049 / 0.2939 / 0.1800` | **`32.455`** `/ 0.3339 / 0.2122` | `31.475 / 0.1647 / 0.1085` | `31.077 / 0.3668 / 0.2134` | `0.006506` |
| `AniRes v2 2x` S1 (`fidelity`) | **`35.153`** `/ 0.2943 / 0.1742` | `32.318 / 0.3290 / 0.2158` | **`32.321 / 0.1488 / 0.1042`** | **`31.823`** `/ 0.3614 / 0.2073` | **`0.006465`** |
| **`AniRes v2 2x` S2 (`dists_lpips`)** | `35.080 / 0.2731 / 0.1523` | `32.282 /` **`0.3145`** `/ 0.1991` | `32.313 / 0.1662 / 0.1054` | `31.811 / 0.3298 / 0.1746` | `0.006594` |

*\*AnimeJaNai V3.1 E2E speeds are from the earlier 180-frame `libaji_cuda.so` benchmark (`competitor-animejanai.json`), not the 2-minute clips above.*

**Small-sample blind feedback** (informal, 2 reviewers, 10 randomized `slow.pics` pairs each comparing `AniRes v2 2x` S2 vs `AnimeJaNai V3.1 Balanced`): Reviewer 1 picked **`6-1` (`3` ties/mixed)**, Reviewer 2 picked **`8-2`** (`14-3` combined on decided pairs). Reviewers noted occasional slight sharpening overshoot on tiny high-contrast text and stronger 35mm grain preference for `Balanced` on one Berserk clip.

#### `3x` (`720p -> 4K`, `WSR-Exp128/192-B3`, `1.52M`)

| Model | CRF22 PSNR / Y-SSIM / LPIPSv / DISTS | CRF28 PSNR / LPIPSv / DISTS | TempMAE |
| --- | --- | --- | ---: |
| `Bicubic` | `31.867 / 0.8910 / 0.3488 / 0.2130` | `29.440 / 0.3962 / 0.2599` | - |
| `AniRes v1 3x` (`77.24 FPS` 180f E2E) | `32.870 / 0.9009 / 0.3380 / 0.2178` | `30.036 / 0.3737 / 0.2589` | **`0.007303`** |
| **`AniRes v2 3x` S2 (`dists_lpips`)** | **`33.080 / 0.9009 / 0.3130 / 0.1830`** | **`30.304 / 0.3520 / 0.2272`** | `0.007374` |

#### `4x` (`540p -> 4K`, `WSR-Exp128/256-B4`, `2.66M`)

| Model | CRF22 PSNR / Y-SSIM / LPIPSv / DISTS | CRF28 PSNR / LPIPSv / DISTS | `4xDBZ_Scans` PSNR / LPIPSv / DISTS | TempMAE |
| --- | --- | --- | --- | ---: |
| `Bicubic` | `30.759 / 0.8602 / 0.3801 / 0.2553` | `28.124 / 0.4246 / 0.2974` | `28.597 / 0.3820 / 0.2299` | - |
| `AniRes v1 4x` (`80.12 FPS` 180f E2E) | `31.651 / 0.8726 / 0.3597 / 0.2506` | `28.637 / 0.3932 / 0.2823` | `27.490 / 0.3883 / 0.2286` | **`0.007958`** |
| **`AniRes v2 4x` S2 (`dists_lpips`)** | **`31.798`** `/ 0.8723 /` **`0.3371 / 0.2189`** | **`28.841 / 0.3739 / 0.2541`** | **`30.788 / 0.3005 / 0.1482`** | `0.007985` |

---

*The sections below document the published v1.0.0 baseline retained on `main`.*

Fast, hardware-specialized anime super-resolution (2x, 3x, 4x) powered by a compact foldable `RepConv` network and a standalone C++20/CUDA inference engine with zero Python, PyTorch, or TensorRT runtime dependencies.

## Highlights

- **Compact, high-fidelity architecture**: 32-channel, 5-block residual backbone with differentiable foldable `RepConv` branches, `tanh` residual gating, and scale-specific `PixelShuffle` heads (`~297–319 KB` FP16 `.asr` or `~598–641 KB` FP32 `.safetensors`).
- **Dual model formats**: native `ASR1` (`.asr`) for the standalone C++20/CUDA engine and standard `.safetensors` for PyTorch / ecosystem interoperability.
- **Standalone C++20/CUDA engine (`anires`)**: zero-copy FFmpeg NVDEC -> CUDA Tensor Core -> NVENC pipeline (`hevc_nvenc`, `h264_nvenc`, and `av1_nvenc` on Ada/Blackwell), exact duplicate-frame caching, live progress/ETA, audio/subtitle/chapter/metadata passthrough, and HTTP worker mode (`anires serve`).
- **Multi-generation RTX kernels**: tailored paths for Turing (`sm_75`), Ampere (`sm_80`/`sm_86`), Ada Lovelace (`sm_89`), and Blackwell (`sm_100`/`sm_120`), plus a persistent two-phase on-device autotuner (`anires tune`).

## Visual Comparisons

Generated from **Sol Levante** (Netflix & Production I.G, [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/), frame `00895`). Source 4K frame is downscaled to `1080p`/`720p`/`540p`, compressed with H.264 CRF 22 (BT.709), then upscaled back to 4K (`384x384` native 4K crop). Notice how AniRes restores crisp, ringing-free anime lineart at all scales. Crop PSNR is shown honestly alongside each panel (note that removing subtle source film grain lowers crop PSNR slightly while sharpening edges).

### 2x (`1080p -> 2160p`)

![AniRes v1 2x comparison](docs/assets/comparison-2x.png)

### 3x (`720p -> 2160p`)

![AniRes v1 3x comparison](docs/assets/comparison-3x.png)

### 4x (`540p -> 2160p`)

![AniRes v1 4x comparison](docs/assets/comparison-4x.png)

## Quality Benchmarks

Evaluated on deterministic held-out anime suites (65 full-frame 3-frame frozen temporal sequences and 708 to 727 textured validation patches; flat/solid-white patches excluded). See [docs/TRAINING_DATA.md](docs/TRAINING_DATA.md) for full corpus, curation, and evaluation details.

### 2x (`1080p -> 2160p`)

| Model | Full-frame RGB PSNR | Full-frame Y-SSIM | Static Temp MAE | Val Patches RGB PSNR |
| --- | ---: | ---: | ---: | ---: |
| Nearest | `33.06 dB` | `0.9064` | `0.00447` | `31.16 dB` |
| Bicubic | `34.63 dB` | `0.9129` | `0.00446` | `32.36 dB` |
| RealESR-AnimeVideo-v3 | `32.50 dB` | `0.9089` | `0.00499` | `31.35 dB` |
| **AniRes v1 2x** (step `178k`) | **`35.79 dB`** | **`0.9191`** | **`0.00437`** | **`33.53 dB`** |

### 3x (`720p -> 2160p`)

| Model | Full-frame RGB PSNR | Full-frame Y-SSIM | Static Temp MAE | Val Patches RGB PSNR |
| --- | ---: | ---: | ---: | ---: |
| Nearest | `30.11 dB` | `0.8720` | `0.00564` | `28.77 dB` |
| Bicubic | `31.29 dB` | `0.8827` | `0.00561` | `29.87 dB` |
| **AniRes v1 3x** (step `168k`) | **`32.64 dB`** | **`0.8939`** | **`0.00531`** | **`31.30 dB`** |

### 4x (`540p -> 2160p`)

| Model | Full-frame RGB PSNR | Full-frame Y-SSIM | Static Temp MAE | Val Patches RGB PSNR |
| --- | ---: | ---: | ---: | ---: |
| Nearest | `29.41 dB` | `0.8632` | `0.00505` | `27.05 dB` |
| Bicubic | `30.62 dB` | `0.8787` | `0.00506` | `28.03 dB` |
| RealESRGAN-plus-anime-x4 | `28.20 dB` | `0.8516` | `0.00532` | `27.09 dB` |
| **AniRes v1 4x** (step `188k`) | **`31.96 dB`** | **`0.8930`** | **`0.00487`** | **`29.57 dB`** |

## Hardware-Verified Performance (RTX 3060 Ti, `sm_86`)

Steady boost clocks (`1890 MHz` SM, `7201 MHz` mem), FP16 Tensor Cores, `68.03 - 68.38 dB` numerical parity vs PyTorch folded reference:

| Scale | Input -> Output | Neural Inference | End-to-End (`hevc_nvenc p4 bf=3 cq=23`) | Notes |
| --- | --- | ---: | ---: | --- |
| **2x** | `1920x1080 -> 3840x2160` | **`15.77 - 16.33 ms` (`61.2 - 63.4 FPS`)** | **`58.44 - 59.40 FPS`** | Inference-bound |
| **3x** | `1280x720 -> 3840x2160` | **`8.08 - 8.11 ms` (`123.4 - 123.7 FPS`)** | **`~86.6 FPS`** | NVENC `p4 bf=3` cap (`88.1 FPS`) |
| **4x** | `960x540 -> 3840x2160` | **`4.91 - 5.07 ms` (`197.3 - 203.6 FPS`)** | **`~91.4 FPS`** | `p3 bf=0` hits `~157.9 FPS` |

## GPU Compatibility Matrix

| Generation | Compute Cap | Embedded Targets | Default Kernel | Key Optimizations | AV1 NVENC | Status |
| --- | --- | --- | --- | --- | --- | --- |
| Turing (RTX 20xx) | `7.5` | `sm_75` + PTX | `turing` | Low-SMEM `__ldg` weights (`22.7 KB`, 2 CTAs/SM) | No | Compile, `ptxas`, SASS verified (no silicon tested) |
| Ampere (RTX 30xx / A100) | `8.0`, `8.6` | `sm_80`, `sm_86` + PTX | `mma-v7` | `cp.async.ca` L1 weights, `ldmatrix.x4` + `mma.m16n8k16`, coalesced `uint4` epilogue, L2 persistence | No | **Hardware-verified on RTX 3060 Ti (`sm_86`)** |
| Ada Lovelace (RTX 40xx) | `8.9` | `sm_89` + PTX | `mma-v8-16x16` | `16x16` tile MMA, horizontal L2 banding, opt-in FP8 `QMMA` | Yes | Compile, `ptxas`, SASS verified (no silicon tested) |
| Blackwell (RTX 50xx / B-series) | `10.0`, `12.0` | `sm_100`, `sm_120` + PTX | `bw-tma-v9` | TMA bulk async (`UBLKCP.S.G`), `mbarrier` (`SYNCS.*`), `stmatrix.x4` (`STSM`), L2 banding, opt-in FP8 `QMMA` (`sm_120`) | Yes | Compile, `ptxas`, SASS verified (no silicon tested) |

FP16 is always the default. Opt-in FP8 (`--precision fp8` on `sm_89` and `sm_120+`) measured `39.40 dB` PSNR vs FP16 (`max_diff = 0.080`) in simulation and is never enabled silently.

## Repository Layout

- `anires/`: PyTorch model (`AniRes`), pure-Python/official `safetensors` IO, training pipeline, online degradation, SM86 CUDA/Triton training ops, evaluation, and `.asr`/`.safetensors` exporter.
- `engine/`: Standalone C++20/CUDA inference engine, CMake build, unit tests, `upscale-4k` wrapper, and reproducible `bench_rtx_suite.sh`.
- `docs/`: [TRAINING_DATA.md](docs/TRAINING_DATA.md) and CC-BY-4.0 visual comparison assets.
- `tests/`: Python unit tests (CPU-safe with graceful skips when CUDA/Triton are absent).

## Installation & Quickstart

### 1. Build the C++20/CUDA Engine

Requires CMake >= 3.24, Ninja, a C++20 compiler, CUDA Toolkit >= 12.8 (for Blackwell targets; CUDA 11.4+ for Turing/Ampere), and FFmpeg development headers (`libavformat`, `libavcodec`, `libavutil`, `libswscale`).

```bash
cmake -S engine -B engine/build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build engine/build -j
./engine/build/test_anires_engine
```

Options: `-DCMAKE_CUDA_ARCHITECTURES=86` (faster single-arch build), `-DANIRES_PORTABLE_CPU=ON` (omit `-march=native`).

### 2. Download Weights (Hugging Face / GitHub Releases)

Pretrained weights (`anires-v1-{2,3,4}x.asr` and `.safetensors`) are hosted on [Hugging Face (`MR-kartoshki/AniRes-v1`)](https://huggingface.co/MR-kartoshki/AniRes-v1) and mirrored on the [v1.0.0 GitHub Release](https://github.com/MR-kartoshki/AniRes/releases/tag/v1.0.0).

Place downloaded files in `./models/` or `~/.local/share/anires/models/` (or set `ANIRES_MODELS_DIR`), then verify:

```bash
# Option A: Hugging Face CLI
hf download MR-kartoshki/AniRes-v1 --local-dir ./models \
  --include "anires-v1-*" --include "SHA256SUMS.txt"

# Option B: Direct download from GitHub Releases
mkdir -p ./models && cd ./models
for f in anires-v1-2x.asr anires-v1-3x.asr anires-v1-4x.asr \
         anires-v1-2x.safetensors anires-v1-3x.safetensors anires-v1-4x.safetensors \
         SHA256SUMS.txt; do
  curl -fsSLO "https://github.com/MR-kartoshki/AniRes/releases/download/v1.0.0/$f"
done

sha256sum -c SHA256SUMS.txt
```

### 3. Upscale Video with the Native Engine

```bash
# Inspect detected GPU and auto-selected backend
./engine/build/anires info

# Autotune kernels, swizzle, and L2 settings for your GPU
./engine/build/anires tune --model models/anires-v1-2x.asr --size 1920x1080

# Auto-select 2x / 3x / 4x for 4K output (preserves audio, subs, chapters, metadata)
./engine/scripts/upscale-4k input.mkv

# Max-speed 4x encoding (higher bitrate, p3 bf=0)
ANIRES_PRESET=p3 ANIRES_BF=0 ./engine/scripts/upscale-4k input_540p.mp4

# Reproducible external RTX benchmark suite
./engine/scripts/bench_rtx_suite.sh --models-dir ./models --frames 120 --video sample.mp4
```

### 4. Use `.safetensors` Weights in PyTorch

```bash
pip install -e ".[dev]"   # add .[safetensors] to use the official Rust-backed reader
```

```python
import torch
from anires import AniRes

model = AniRes.from_safetensors("models/anires-v1-2x.safetensors", map_location="cuda")
x = torch.rand(1, 3, 540, 960, device="cuda")  # RGB in [0, 1]
with torch.inference_mode():
    y = model(x, scale=2).clamp(0, 1)
```

### 5. Export & Training

```bash
# Export a trained checkpoint to both .asr and .safetensors
anires-export runs/my-run/best.pt models/anires-custom-2x.asr \
  --safetensors models/anires-custom-2x.safetensors --scale 2 --dump-ref engine/ref

# Train on your own JSONL manifest (see docs/TRAINING_DATA.md)
anires-train --run runs/anires-2x --scale 2 --steps 200000 --batch 32 --crop 96 \
  --amp-dtype bf16 --diff-rep --cuda-kernels --cuda-graph --fast-online \
  --online-manifest path/to/manifest.jsonl --corpus-root path/to/frames
```

Optional SM86+ CUDA training library build:

```bash
nvcc -O3 -shared -Xcompiler -fPIC -arch=sm_86 \
  anires/cuda_train.cu -o anires/libanires_train.so
```

See [engine/README.md](engine/README.md) for all engine flags and the HTTP remote GPU worker API (`anires serve`).

## License & Attribution

Released by **MR-kartoshki** under the [MIT License](LICENSE). See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for dependency licenses and CC-BY-4.0 attribution for the *Sol Levante* visual comparisons.
