# Changelog

All notable changes to AniRes are documented in this file.

## [2.1.0] - 2027-01-01

### Changed
- Updated `2x`, `3x`, and `4x` production weights via model soups of `v2.0.0` and `v2.1` refinement checkpoints (`2x`: 50/50, `3x`: 50/50, `4x`: 75/25 `v2.0`/`v2.1`).
- Unchanged `WSR-Exp` (`ASR2`) architectures, parameter counts, and inference cost across all three scales.
- Updated `engine/scripts/upscale-4k` default model filenames to `anires-v2.1-{2,3,4}x.asr`.

### Improved
- Modern anime held-out fidelity and perceptual quality (`eval-v3c-final-test-{2,3,4}x.json`, `eval-v3c-fresh20-final.json`):
  - `2x`: `+0.11 dB` RGB PSNR / `-0.0029` DISTS on `CRF 22`, `+0.15 dB` RGB PSNR / `-0.0089` LPIPS-VGG / `-0.0071` DISTS on `fresh20`, `-0.0114` LPIPS-VGG / `-0.0117` DISTS and higher grain retention on `Berserk` (`+0.0193` grain ratio).
  - `3x`: `+0.10 dB` RGB PSNR / `-0.0028` DISTS on `CRF 22`, `+0.15 dB` RGB PSNR / `-0.0152` LPIPS-VGG / `-0.0093` DISTS on `fresh20`, `-0.0042` LPIPS-VGG on dark `CRF 28`.
  - `4x`: `+0.05 dB` RGB PSNR / `-0.0014` DISTS on `CRF 22`, `+0.04 dB` RGB PSNR / `-0.0051` LPIPS-VGG / `-0.0036` DISTS on `fresh20`, `-0.0029` LPIPS-VGG / `-0.0033` DISTS on `4xDBZ_Scans`.
- Lower clean-flat noise and block-boundary error across `CRF 22` and dark `CRF 28` at all three scales.

### Engine
- Preserved `v2.0.0` Tensor Core throughput on Ampere (`sm_86`) and exported verified native `.asr` (FP16) and folded `.safetensors` (FP32 bit-exact, FP16).

## [2.0.0] - 2026-12-31

### Added
- Scale-specific `p=2` polyphase inverted-expansion (`WSR-Exp` / `ASR2`) architectures (`2x`, `3x`, `4x`) with foldable `EdgeRepConv` branches and aligned bicubic skip.
- Standalone C++20/CUDA `ASR2` engine with zero-copy NVDEC -> Tensor Core -> NVENC pipeline and HTTP worker mode (`anires serve`).
- Two-stage training objective with confidence-weighted temporal consistency and sparse `DISTS + LPIPS` supervision.
- Folded FP32 and FP16 `.safetensors` export alongside native `.asr` weights.

## [1.0.0] - 2026-12-30

### Added
- Initial public release of AniRes (`ASR1`) for `2x`, `3x`, and `4x` anime super-resolution with native C++20/CUDA engine.
