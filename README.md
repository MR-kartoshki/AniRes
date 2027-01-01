# AniRes v2.1

Scale-specific `p=2` polyphase inverted-expansion (`WSR-Exp`) anime super-resolution (`2x`, `3x`, `4x`) with a standalone C++20/CUDA inference engine (`anires`) and zero Python, PyTorch, or TensorRT runtime dependencies.

`v2.1.0` keeps the exact `v2.0.0` architectures, parameter counts, and inference cost while improving modern anime fidelity, perceptual quality, clean-flat noise suppression, block-boundary error, and classic film-grain restoration.

- **Weights**: [huggingface.co/MR-kartoshki/AniRes-v2.1](https://huggingface.co/MR-kartoshki/AniRes-v2.1)
- **Release**: [v2.1.0](https://github.com/MR-kartoshki/AniRes/releases/tag/v2.1.0)
- **Changelog**: [CHANGELOG.md](CHANGELOG.md)
- **Previous releases**: [v2.0.0](https://github.com/MR-kartoshki/AniRes/releases/tag/v2.0.0) ([HF](https://huggingface.co/MR-kartoshki/AniRes-v2)) | [v1.0.0](https://github.com/MR-kartoshki/AniRes/releases/tag/v1.0.0) ([HF](https://huggingface.co/MR-kartoshki/AniRes-v1))

## What Changed in v2.1.0

Weights are frozen model soups blending `v2.0.0` and `v2.1` refinement checkpoints (`2x`: 50/50, `3x`: 50/50, `4x`: 75/25 `v2.0`/`v2.1`).

- **`2x` (`WSR-Exp64/128-B4-NoGate`, `625k` params)**: `+0.11 dB` RGB PSNR / `-0.0029` DISTS on `CRF 22`, `+0.15 dB` RGB PSNR / `-0.0089` LPIPS-VGG / `-0.0071` DISTS on `fresh20`, `-0.0114` LPIPS-VGG / `-0.0117` DISTS and `+0.0193` grain ratio on `Berserk`.
- **`3x` (`WSR-Exp128/192-B3`, `1.52M` params)**: `+0.10 dB` RGB PSNR / `-0.0028` DISTS on `CRF 22`, `+0.15 dB` RGB PSNR / `-0.0152` LPIPS-VGG / `-0.0093` DISTS on `fresh20`, `-0.0042` LPIPS-VGG on dark `CRF 28`.
- **`4x` (`WSR-Exp128/256-B4`, `2.66M` params)**: `+0.05 dB` RGB PSNR / `-0.0014` DISTS on `CRF 22`, `+0.04 dB` RGB PSNR / `-0.0051` LPIPS-VGG / `-0.0036` DISTS on `fresh20`, `-0.0029` LPIPS-VGG / `-0.0033` DISTS on `4xDBZ_Scans`.
- Lower clean-flat noise and block-boundary error across `CRF 22` and dark `CRF 28` at all three scales.
- Static temporal consistency preserved within `0.00003` MAE.

## Visual Comparisons

Generated from **Sol Levante** (Netflix and Production I.G, [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/)). Each 4K reference is downscaled to `1080p`, `720p`, or `540p`, encoded with H.264 CRF 22 (BT.709), then upscaled back to 4K (`480x480` native 4K crops). Panels compare **`AnimeJaNai V3.1 Balanced | AniRes v2.0 | AniRes v2.1 | Reference 4K`**. Because `AnimeJaNai V3.1 Balanced` is a native `2x` model, `3x` uses chained `2x -> 2x` (`720p -> 1440p -> 2880p`) downscaled to `2160p`, and `4x` uses chained `2x -> 2x` (`540p -> 1080p -> 2160p`).

### `2x` (`1080p -> 2160p`)

![AniRes v2.1 2x character eye comparison](docs/assets/v21-2x-scene1-character.png)

![AniRes v2.1 2x warrior comparison](docs/assets/v21-2x-scene2-warrior.png)

![AniRes v2.1 2x golem comparison](docs/assets/v21-2x-scene3-golem.png)

### `3x` (`720p -> 2160p`)

![AniRes v2.1 3x character eye comparison](docs/assets/v21-3x-scene1-character.png)

![AniRes v2.1 3x warrior comparison](docs/assets/v21-3x-scene2-warrior.png)

![AniRes v2.1 3x golem comparison](docs/assets/v21-3x-scene3-golem.png)

### `4x` (`540p -> 2160p`)

![AniRes v2.1 4x character eye comparison](docs/assets/v21-4x-scene1-character.png)

![AniRes v2.1 4x warrior comparison](docs/assets/v21-4x-scene2-warrior.png)

![AniRes v2.1 4x golem comparison](docs/assets/v21-4x-scene3-golem.png)

## Held-Out Quality Benchmarks (`v2.1` vs `v2.0`)

Measured with official LPIPS-VGG and DISTS (lower is better). Raw JSONs: [eval-v3c-final-test-2x.json](experiments/eval-v3c-final-test-2x.json), [eval-v3c-final-test-3x.json](experiments/eval-v3c-final-test-3x.json), [eval-v3c-final-test-4x.json](experiments/eval-v3c-final-test-4x.json), [eval-v3c-fresh20-final.json](experiments/eval-v3c-fresh20-final.json).

### `2x`

| Subset | Model | RGB PSNR | Y-SSIM | LPIPS-VGG | DISTS | Grain Ratio | Clean Flat Noise | Block Err |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `CRF 22` (`n=24`) | `v2.0` | `34.549` | `0.9312` | `0.2736` | `0.1529` | `0.7953` | `0.001876` | `0.007260` |
| `CRF 22` (`n=24`) | **`v2.1`** | **`34.661`** | **`0.9320`** | **`0.2720`** | **`0.1500`** | `0.7830` | **`0.001714`** | **`0.007232`** |
| `Dark CRF 28` (`n=8`) | `v2.0` | `33.387` | `0.8844` | `0.3716` | `0.2326` | `0.6585` | `0.001774` | `0.006987` |
| `Dark CRF 28` (`n=8`) | **`v2.1`** | **`33.438`** | **`0.8848`** | **`0.3707`** | **`0.2301`** | `0.6423` | **`0.001550`** | **`0.006974`** |
| `fresh20` (`n=20`) | `v2.0` | `37.540` | `0.9575` | `0.2202` | `0.1190` | `0.9017` | `0.002420` | `0.005106` |
| `fresh20` (`n=20`) | **`v2.1`** | **`37.691`** | **`0.9584`** | **`0.2113`** | **`0.1120`** | `0.8863` | **`0.002304`** | **`0.005039`** |
| `Berserk` (`n=100`) | `v2.0` | **`30.696`** | **`0.8908`** | `0.3306` | `0.1672` | `0.5877` | **`0.002324`** | `0.009144` |
| `Berserk` (`n=100`) | **`v2.1`** | `30.675` | `0.8893` | **`0.3192`** | **`0.1555`** | **`0.6070`** | `0.002328` | **`0.009101`** |
| `CelAnime` (`n=228`) | `v2.0` | **`30.271`** | **`0.9350`** | **`0.1879`** | **`0.1231`** | **`0.9227`** | `0.002655` | **`0.008609`** |
| `CelAnime` (`n=228`) | **`v2.1`** | `30.237` | `0.9345` | `0.1881` | `0.1238` | `0.9212` | **`0.002628`** | `0.008648` |

Static temporal MAE (`n=10`): `v2.0` `0.005953` vs `v2.1` `0.005951`.

### `3x`

| Subset | Model | RGB PSNR | Y-SSIM | LPIPS-VGG | DISTS | Grain Ratio | Clean Flat Noise | Block Err |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `CRF 22` (`n=24`) | `v2.0` | `32.648` | `0.8973` | `0.3161` | `0.1833` | `0.7658` | `0.002367` | `0.008331` |
| `CRF 22` (`n=24`) | **`v2.1`** | **`32.748`** | **`0.8984`** | **`0.3139`** | **`0.1806`** | `0.7556` | **`0.002157`** | **`0.008246`** |
| `Dark CRF 28` (`n=8`) | `v2.0` | **`31.715`** | `0.8464` | `0.3877` | `0.2496` | `0.6331` | `0.002252` | `0.007784` |
| `Dark CRF 28` (`n=8`) | **`v2.1`** | `31.712` | **`0.8469`** | **`0.3835`** | **`0.2477`** | `0.6206` | **`0.001965`** | **`0.007744`** |
| `fresh20` (`n=20`) | `v2.0` | `35.471` | `0.9343` | `0.2827` | `0.1537` | `0.8975` | `0.002878` | `0.005807` |
| `fresh20` (`n=20`) | **`v2.1`** | **`35.622`** | **`0.9355`** | **`0.2675`** | **`0.1444`** | `0.8872` | **`0.002709`** | **`0.005674`** |

Static temporal MAE (`n=10`): `v2.0` `0.006881` vs `v2.1` `0.006915`.

### `4x`

| Subset | Model | RGB PSNR | Y-SSIM | LPIPS-VGG | DISTS | Grain Ratio | Clean Flat Noise | Block Err |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `CRF 22` (`n=24`) | `v2.0` | `31.413` | `0.8652` | `0.3395` | `0.2175` | `0.7169` | `0.002351` | `0.009709` |
| `CRF 22` (`n=24`) | **`v2.1`** | **`31.461`** | **`0.8658`** | **`0.3385`** | **`0.2161`** | `0.7122` | **`0.002285`** | **`0.009680`** |
| `Dark CRF 28` (`n=8`) | `v2.0` | `30.616` | `0.8229` | `0.3966` | `0.2654` | `0.6038` | `0.002519` | `0.009407` |
| `Dark CRF 28` (`n=8`) | **`v2.1`** | **`30.628`** | **`0.8231`** | **`0.3949`** | **`0.2647`** | `0.5984` | **`0.002461`** | **`0.009390`** |
| `fresh20` (`n=20`) | `v2.0` | `34.071` | `0.9154` | `0.3086` | `0.1715` | `0.8362` | `0.002911` | **`0.006258`** |
| `fresh20` (`n=20`) | **`v2.1`** | **`34.115`** | **`0.9157`** | **`0.3035`** | **`0.1679`** | `0.8336` | **`0.002880`** | `0.006262` |
| `4xDBZ_Scans` (`n=11`) | `v2.0` | `29.563` | **`0.8496`** | `0.3429` | `0.1634` | `0.6004` | `0.002765` | `0.007242` |
| `4xDBZ_Scans` (`n=11`) | **`v2.1`** | **`29.573`** | `0.8489` | **`0.3399`** | **`0.1601`** | **`0.6086`** | **`0.002712`** | **`0.007208`** |

Static temporal MAE (`n=10`): `v2.0` `0.007602` vs `v2.1` `0.007635`.

## Sustained Uncached 4K E2E Throughput (RTX 3060 Ti, `sm_86`)

Measured on a 125-second real-anime clip (`3,750` frames, `hevc_nvenc p4 bf=3 cq=23`, `--no-cache`). `720p` and `540p` inputs were downscaled with `h264_nvenc`. Raw JSON: [v21-sustained-e2e-benchmarks.json](experiments/v21-sustained-e2e-benchmarks.json).

| Scale | Architecture | Input -> Output | Steady / Wall FPS | Init + Flush | Clocks / Power / Temp | Neural Ceiling (`200f`) |
| --- | --- | --- | ---: | ---: | --- | ---: |
| **`2x`** | `WSR-Exp64/128-B4-NoGate` (`625k`) | `1920x1080 -> 3840x2160` | **`66.30`** / `65.89` | `0.36s` | `1768 MHz`, `210.5 W`, `65.7 C` | `65.85 FPS` (`15.19 ms`, `43.74 TFLOP/s`) |
| **`3x`** | `WSR-Exp128/192-B3` (`1.52M`) | `1280x720 -> 3840x2160` | **`58.49`** / `58.16` | `0.35s` | `1778 MHz`, `210.0 W`, `69.5 C` | `56.93 FPS` (`17.56 ms`, `39.73 TFLOP/s`) |
| **`4x`** | `WSR-Exp128/256-B4` (`2.66M`) | `960x540 -> 3840x2160` | **`62.08`** / `61.68` | `0.38s` | `1787 MHz`, `210.6 W`, `71.0 C` | `61.80 FPS` (`16.18 ms`, `42.61 TFLOP/s`) |

Because architectures and parameter counts are unchanged from `v2.0.0`, inference cost is identical. (Small variance vs `v2.0.0`'s `69.03 / 60.09 / 63.76 FPS` reflects background desktop VRAM load of `~1.5 GiB` during this run.)

## Export Parity

| Scale | Native `ASR2` FP16 (`anires verify`) | Folded FP32 `.safetensors` | Folded FP16 `.safetensors` |
| --- | --- | --- | --- |
| **`2x`** | `66.72 dB` (`max_diff 0.003174`) | `0.00e+00` (bit-exact) | `83.83 dB` (`max_diff 4.14e-04`) |
| **`3x`** | `61.72 dB` (`max_diff 0.006836`) | `0.00e+00` (bit-exact) | `79.22 dB` (`max_diff 7.27e-04`) |
| **`4x`** | `65.20 dB` (`max_diff 0.004761`) | `0.00e+00` (bit-exact) | `81.94 dB` (`max_diff 5.64e-04`) |

## Installation & Usage

### Build the Native Engine

```bash
cmake -S engine -B engine/build -DCMAKE_BUILD_TYPE=Release
cmake --build engine/build -j
```

### Download & Verify Weights

```bash
hf download MR-kartoshki/AniRes-v2.1 --local-dir ./models \
  --include "anires-v2.1-*" --include "SHA256SUMS.txt"
cd ./models && sha256sum -c SHA256SUMS.txt
```

### Upscale Video (`.asr`)

```bash
engine/build/anires upscale --model models/anires-v2.1-2x.asr input.mkv output.mkv
```

Or use the batch wrapper (`engine/scripts/upscale-4k`), which selects `anires-v2.1-{2,3,4}x.asr` by scale ratio:

```bash
ANIRES_MODELS_DIR=./models engine/scripts/upscale-4k input.mkv
```

### PyTorch Inference (`.safetensors`)

```python
import torch
from anires.safetensors_io import load_safetensors
from anires.v2_models import build_v2_model

sd, meta = load_safetensors("models/anires-v2.1-2x.safetensors")
scale = int(meta["scale"])
model = build_v2_model(meta["architecture"], scales=(scale,), edge_rep=False).folded().eval().cuda()
model.load_state_dict(sd, strict=True)

x = torch.rand(1, 3, 540, 960, device="cuda")  # RGB in [0, 1]
with torch.inference_mode():
    y = model(x, scale=scale).clamp(0, 1)
```

## License

MIT License. See [LICENSE](LICENSE).
