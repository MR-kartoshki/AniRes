# AniRes v2

Fast, hardware-specialized anime super-resolution (`2x`, `3x`, `4x`) powered by scale-specific `p=2` polyphase inverted-expansion (`WSR-Exp`) networks and a standalone C++20/CUDA inference engine with zero Python, PyTorch, or TensorRT runtime dependencies.

Delivers **`~60-69 FPS` sustained end-to-end 4K** (`hevc_nvenc p4 bf=3 cq=23`, uncached) on an NVIDIA RTX 3060 Ti (`sm_86`).

- **Weights**: [huggingface.co/MR-kartoshki/AniRes-v2](https://huggingface.co/MR-kartoshki/AniRes-v2)
- **Release**: [v2.0.0](https://github.com/MR-kartoshki/AniRes/releases/tag/v2.0.0)
- **Development log & design**: [docs/V2_PROGRESS.md](docs/V2_PROGRESS.md) | [docs/V2_DESIGN.md](docs/V2_DESIGN.md)
- **Legacy v1.0.0**: [releases/tag/v1.0.0](https://github.com/MR-kartoshki/AniRes/releases/tag/v1.0.0) | [MR-kartoshki/AniRes-v1](https://huggingface.co/MR-kartoshki/AniRes-v1)

## Highlights

- **Scale-specific `WSR-Exp` (`ASR2`) architectures**: `p=2` polyphase half-grid contraction, foldable `EdgeRepConv` branches (zero deployed parameter overhead), fixed aligned bicubic skip (`a = -0.75`), and per-scale capacities tuned to saturate RTX 3060 Ti Tensor Cores (`40 - 46 TFLOP/s` sustained):
  - **`2x` (`1080p -> 2160p`)**: `WSR-Exp64/128-B4-NoGate` (`625k` folded params, `1.2 MB` `.asr` FP16 / `2.4 MB` `.safetensors` FP32)
  - **`3x` (`720p -> 2160p`)**: `WSR-Exp128/192-B3` (`1.52M` folded params, `3.0 MB` `.asr` FP16 / `5.8 MB` `.safetensors` FP32)
  - **`4x` (`540p -> 2160p`)**: `WSR-Exp128/256-B4` (`2.66M` folded params, `5.1 MB` `.asr` FP16 / `10.2 MB` `.safetensors` FP32)
- **2-stage training objective**: Stage 1 fidelity convergence (`L1 + gradient` + late-ramped confidence-weighted robust Charbonnier temporal loss), Stage 2 sparse perceptual supervision (`DISTS + LPIPS` every 4 steps, fidelity + FFT frequency every step, temporal every 8 steps).
- **Standalone C++20/CUDA engine (`anires`)**: zero-copy FFmpeg NVDEC -> CUDA Tensor Core -> NVENC pipeline (`hevc_nvenc`, `h264_nvenc`, and `av1_nvenc` on Ada/Blackwell), exact duplicate-frame caching, audio/subtitle/chapter/metadata passthrough, live progress/ETA, and HTTP worker mode (`anires serve`).
- **Dual model formats**: native `ASR2` (`.asr`, FP16, `62.50 - 65.97 dB` parity vs PyTorch FP32) and standard folded `.safetensors` (FP32 bit-for-bit `0.00e+00` parity, plus FP16).

## Visual Comparisons

Generated from **Sol Levante** (Netflix & Production I.G, [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/), frame `00895`). Source 4K frame is downscaled to `1080p`/`720p`/`540p`, compressed with H.264 CRF 22 (BT.709), then upscaled back to 4K (`384x384` native 4K crop).

### `2x` Direct Competitor Comparison (`AnimeJaNai V3.1 Balanced` vs `AniRes v2 2x`)

*On this high-detail branch crop, `AniRes v2` recovers visibly sharper branches while running **`1.83x` faster** (`67.6-69.0` vs `36.9 FPS`). Crop PSNR is shown honestly (removing subtle 4K grain lowers single-crop PSNR slightly; across the full 24-crop CRF 22 suite `AniRes v2` leads by `+1.08 dB`).*

![AniRes v2 vs AnimeJaNai V3.1 Balanced 2x comparison](docs/assets/v2-vs-animejanai-2x.png)

### `2x` (`1080p -> 2160p`)

![AniRes v2 2x comparison](docs/assets/v2-comparison-2x.png)

### `3x` (`720p -> 2160p`)

![AniRes v2 3x comparison](docs/assets/v2-comparison-3x.png)

### `4x` (`540p -> 2160p`)

![AniRes v2 4x comparison](docs/assets/v2-comparison-4x.png)

## Sustained Real-Anime E2E 4K Throughput (RTX 3060 Ti, `sm_86`)

Measured on two 2+ minute real-anime H.264 clips (`Clip A`: `125s / 3,750f`, `Clip B`: `120s / 3,600f`; `hevc_nvenc p4 bf=3 cq=23`, `--no-cache`). Initialization and encoder flush (`0.25 - 0.27s`) are separated from steady-state loop FPS. Full JSON: [experiments/v2-sustained-e2e-benchmarks.json](experiments/v2-sustained-e2e-benchmarks.json).

| Scale | Architecture | Clip A Steady / Wall FPS | Clip B Steady / Wall FPS | Init + Flush | Clocks / Power / Temp |
| --- | --- | ---: | ---: | ---: | --- |
| **`2x`** | `WSR-Exp64/128-B4-NoGate` (`625k`) | **`69.03`** / `68.71` (`54.33s`) | **`67.55`** / `67.21` (`53.30s`) | `0.25 - 0.27s` | `1739 - 1760 MHz`, `210 W`, `64 - 69 C` |
| **`3x`** | `WSR-Exp128/192-B3` (`1.52M`) | **`60.09`** / `59.83` (`62.41s`) | **`59.90`** / `59.64` (`60.10s`) | `0.26 - 0.27s` | `1753 - 1762 MHz`, `210 W`, `71 C` |
| **`4x`** | `WSR-Exp128/256-B4` (`2.66M`) | **`63.76`** / `63.47` (`58.82s`) | **`63.30`** / `63.01` (`56.87s`) | `0.26s` | `1765 - 1771 MHz`, `210 W`, `72 C` |

*Preliminary / short-clip benchmarks: warm 200-frame synthetic neural ceiling (`anires bench`, `P2`, `~210 W`): `2x` `14.32 ms` (`69.82 FPS`, `46.38 TFLOP/s`), `3x` `16.22 ms` (`61.64 FPS`, `43.02 TFLOP/s`), `4x` `15.42 ms` (`64.86 FPS`, `44.71 TFLOP/s`). Short 180-frame `testsrc2` E2E runs including cold init/flush measured `58.91 / 54.94 / 56.39 FPS` because `~0.26s` startup accounts for ~9% of a 3-second run.*

## Quality & Perceptual Benchmarks

Evaluated with official-weight **LPIPS-VGG** and **DISTS** (lower is better), controlled H.264 CRF 22 (`24` crops) and CRF 28 (`12` crops), genuine low-resolution paired validation sets (`CelAnime V1` `200`, `Berserk` held-out `100`, `4xDBZ_Scans` `40`), and static temporal MAE (`11` controlled sequences). Full JSON: [experiments/v2-final-benchmarks.json](experiments/v2-final-benchmarks.json).

### `2x` (`1080p -> 4K`)

| Model | CRF22 PSNR / LPIPSv / DISTS | CRF28 PSNR / LPIPSv / DISTS | CelAnime PSNR / LPIPSv / DISTS | Berserk PSNR / LPIPSv / DISTS | TempMAE |
| --- | --- | --- | --- | --- | ---: |
| `Bicubic` | `33.935 / 0.2877 / 0.1629` | `31.594 / 0.3430 / 0.2034` | `30.512 / 0.2375 / 0.1671` | `30.995 / 0.3462 / 0.1806` | - |
| `AnimeJaNai V3.1 Perf` (`74.47 FPS` 180f*) | `33.906 / 0.2743 / 0.1514` | `31.691 / 0.3320 / 0.1964` | `31.360 / 0.2368 / 0.1430` | `31.404 / 0.3317 / 0.1683` | `0.007313` |
| `AnimeJaNai V3.1 Bal` (`36.93 FPS` 180f*) | `34.000 /` **`0.2700 / 0.1475`** | `31.808 / 0.3286 /` **`0.1908`** | `31.441 / 0.2350 / 0.1430` | `31.459 /` **`0.3279 / 0.1654`** | `0.007294` |
| `AniRes v2 2x` S1 (`fidelity`) | **`35.153`** `/ 0.2943 / 0.1742` | **`32.318`** `/ 0.3290 / 0.2158` | **`32.321 / 0.1488 / 0.1042`** | **`31.823`** `/ 0.3614 / 0.2073` | **`0.006465`** |
| **`AniRes v2 2x` S2 (`dists_lpips`)** | `35.080 / 0.2731 / 0.1523` | `32.282 /` **`0.3145`** `/ 0.1991` | `32.313 / 0.1662 / 0.1054` | `31.811 / 0.3298 / 0.1746` | `0.006594` |

*\*AnimeJaNai V3.1 E2E speeds are from the earlier 180-frame `libaji_cuda.so` benchmark ([experiments/competitor-animejanai.json](experiments/competitor-animejanai.json)).*

### Comparison vs AnimeJaNai V3.1 (`2x`, RTX 3060 Ti)

| Metric | `AniRes v2 2x` S2 vs `AnimeJaNai V3.1 Balanced` | `AniRes v2 2x` S2 vs `AnimeJaNai V3.1 Performance` |
| --- | --- | --- |
| **E2E 4K Speed** | **`1.83x` faster** (`67.55 - 69.03` steady vs `36.93 FPS` 180f*) | `67.55 - 69.03` steady vs `74.47 FPS` 180f* |
| **CRF 22 PSNR / TempMAE** | **`+1.08 dB`**, **`-9.6%` flicker** (`0.006594` vs `0.007294`) | **`+1.17 dB`**, **`-9.8%` flicker** (`0.006594` vs `0.007313`) |
| **CRF 22 LPIPS-VGG / DISTS** | `0.2731` vs `0.2700` / `0.1523` vs `0.1475` | **`0.2731` vs `0.2743`** / `0.1523` vs `0.1514` |
| **CRF 28 (heavy comp)** | **`+0.47 dB`**, **`-0.0141` LPIPS-VGG** (`0.3145` vs `0.3286`) | **`+0.59 dB`**, **`-0.0175` LPIPS-VGG** (`0.3145` vs `0.3320`) |
| **CelAnime V1 (200 pairs)** | **`+0.87 dB`**, **`-0.0688` LPIPS-VGG**, **`-0.0376` DISTS** | **`+0.95 dB`**, **`-0.0706` LPIPS-VGG**, **`-0.0376` DISTS** |
| **Berserk (100 grainy pairs)** | **`+0.35 dB`**, `LPIPSv 0.3298` vs `0.3279` | **`+0.41 dB`**, **`-0.0019` LPIPS-VGG** |
| **Edge / Chroma MAE (CRF 22)** | **`0.03185` vs `0.03391`**, **`0.01104` vs `0.01204`** | **`0.03185` vs `0.03395`**, **`0.01104` vs `0.01223`** |

**Small-sample blind feedback** (4 reviewers, 10 randomized `slow.pics` pairs each comparing `AniRes v2 2x` S2 vs `AnimeJaNai V3.1 Balanced`): **`26-11`** (`3` ties/mixed, **`70.3%`** win rate on decided pairs). Individual scores: `6-1` (3 ties), `8-2`, `9-1`, `3-7`. Known tells: slight sharpening overshoot on tiny high-contrast text, and softer grain retention on heavy 35mm film grain / dark CRF 28 regions.

### `3x` (`720p -> 4K`)

| Model | CRF22 PSNR / Y-SSIM / LPIPSv / DISTS | CRF28 PSNR / LPIPSv / DISTS | TempMAE |
| --- | --- | --- | ---: |
| `Bicubic` | `31.867 / 0.8910 / 0.3488 / 0.2130` | `29.440 / 0.3962 / 0.2599` | - |
| `AniRes v2 3x` S1 (`fidelity`) | **`33.159 / 0.9040`** `/ 0.3345 / 0.2081` | **`30.370`** `/ 0.3662 / 0.2489` | **`0.007240`** |
| **`AniRes v2 3x` S2 (`dists_lpips`)** | `33.080 / 0.9009 /` **`0.3130 / 0.1830`** | `30.304 /` **`0.3520 / 0.2272`** | `0.007374` |

### `4x` (`540p -> 4K`)

| Model | CRF22 PSNR / Y-SSIM / LPIPSv / DISTS | CRF28 PSNR / LPIPSv / DISTS | `4xDBZ_Scans` PSNR / LPIPSv / DISTS | TempMAE |
| --- | --- | --- | --- | ---: |
| `Bicubic` | `30.759 / 0.8602 / 0.3801 / 0.2553` | `28.124 / 0.4246 / 0.2974` | `28.597 / 0.3820 / 0.2299` | - |
| `AniRes v2 4x` S1 (`fidelity`) | **`31.887 / 0.8754`** `/ 0.3583 / 0.2461` | **`28.916`** `/ 0.3899 / 0.2800` | **`30.829`** `/ 0.3630 / 0.2376` | **`0.007842`** |
| **`AniRes v2 4x` S2 (`dists_lpips`)** | `31.798 / 0.8723 /` **`0.3371 / 0.2189`** | `28.841 /` **`0.3739 / 0.2541`** | `30.788 /` **`0.3005 / 0.1482`** | `0.007985` |

## GPU Compatibility Matrix

| Generation | Compute Cap | Embedded Targets | Kernel Dispatch | Status |
| --- | --- | --- | --- | --- |
| Turing (RTX 20xx) | `7.5` | `sm_75` + PTX | `wmma` fallback | Compile, `ptxas`, SASS verified (no silicon tested) |
| Ampere (RTX 30xx / A100) | `8.0`, `8.6` | `sm_80`, `sm_86` + PTX | SM80+ `cp.async.ca` + `ldmatrix.x4` + `mma.m16n8k16` | **Hardware-verified on RTX 3060 Ti (`sm_86`)** |
| Ada Lovelace (RTX 40xx) | `8.9` | `sm_89` + PTX | SM80+ `mma` (`av1_nvenc` supported) | Compile, `ptxas`, SASS verified (no silicon tested) |
| Blackwell (RTX 50xx / B-series) | `10.0`, `12.0` | `sm_100`, `sm_120` + PTX | SM80+ `mma` (`av1_nvenc` supported) | Compile, `ptxas`, SASS verified (no silicon tested) |

## Repository Layout

- `anires/`: `AniResV2` PyTorch models, `EdgeRepConv`, `safetensors` IO, perceptual/frequency losses and metrics, online degradation, production training pipeline, and `export_asr2.py`.
- `engine/`: Standalone C++20/CUDA `ASR2` inference engine (`anires`), CMake build, unit tests, and `upscale-4k` wrapper.
- `scripts/`: Audit, manifest, ablation, benchmark, and resumable production training scripts (`run_v2_production.sh`).
- `experiments/`: Reproducible JSON benchmark, ablation, and dataset-audit artifacts.
- `docs/`: [V2_PROGRESS.md](docs/V2_PROGRESS.md), [V2_DESIGN.md](docs/V2_DESIGN.md), and [TRAINING_DATA.md](docs/TRAINING_DATA.md).
- `tests/`: Unit tests (CPU-safe with graceful skips when CUDA/Triton are absent).

## Installation & Quickstart

### 1. Build the C++20/CUDA Engine

Requires CMake >= 3.24, Ninja, a C++20 compiler, CUDA Toolkit >= 12.8 (for Blackwell targets; CUDA 11.4+ for Turing/Ampere), and FFmpeg development headers (`libavformat`, `libavcodec`, `libavutil`, `libswscale`).

```bash
cmake -S engine -B engine/build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build engine/build -j
./engine/build/test_anires_engine
```

### 2. Download & Verify Weights

```bash
hf download MR-kartoshki/AniRes-v2 --local-dir ./models \
  --include "anires-v2-*" --include "SHA256SUMS.txt"
cd ./models && sha256sum -c SHA256SUMS.txt
```

### 3. Upscale Video (Native Engine)

```bash
./engine/build/anires upscale --model models/anires-v2-2x.asr input.mkv output.mkv
```

### 4. Load in PyTorch (`.safetensors`)

```python
import torch
from anires.safetensors_io import load_safetensors
from anires.v2_models import build_v2_model

sd, meta = load_safetensors("models/anires-v2-2x.safetensors")
scale = int(meta["scale"])
model = build_v2_model(meta["architecture"], scales=(scale,), edge_rep=False).folded().eval().cuda()
model.load_state_dict(sd, strict=True)

x = torch.rand(1, 3, 540, 960, device="cuda")  # RGB in [0, 1]
with torch.inference_mode():
    y = model(x, scale=scale).clamp(0, 1)
```

## License

MIT License. Authored by **MR-kartoshki**. No third-party copyrighted training data is redistributed.
