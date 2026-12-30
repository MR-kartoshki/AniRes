# Third-Party Notices

AniRes links against or interoperates with the following third-party software. Users redistributing binaries should review the respective license terms.

## C++20 / CUDA Inference Engine

- **NVIDIA CUDA Toolkit (`cudart`, `cuda_driver`)**: Copyright NVIDIA Corporation. Licensed under the NVIDIA CUDA Toolkit End User License Agreement.
- **NVIDIA Video Codec SDK (via FFmpeg NVDEC/NVENC)**: Copyright NVIDIA Corporation. Used dynamically through system FFmpeg libraries.
- **FFmpeg (`libavformat`, `libavcodec`, `libavutil`, `libswscale`)**: Copyright the FFmpeg developers. Licensed under LGPL v2.1+ (or GPL v2+ depending on how your system FFmpeg package was compiled). Linked dynamically; no FFmpeg source code or binaries are bundled in this repository.

## Python Training & Export Package

- **PyTorch**: BSD-3-Clause License (Meta Platforms, Inc. and contributors).
- **safetensors** (optional; pure-Python spec-compliant fallback built in): Apache-2.0 License (Hugging Face).
- **Triton** (optional): MIT License (OpenAI and contributors).
- **NumPy**: BSD-3-Clause License.
- **Pillow**: MIT-CMU License.
- **pytest / ruff** (development only): MIT License.

## Visual Comparison Media

- **`docs/assets/comparison-{2,3,4}x.png`**: Derived from **Sol Levante** (frame `00895`, 4K master), produced by Netflix and Production I.G, licensed under the **Creative Commons Attribution 4.0 International Public License (CC-BY-4.0)** (`https://creativecommons.org/licenses/by/4.0/`). Modified by downscaling (2x/3x/4x), H.264 CRF 22 encoding, upscaling with bicubic/AniRes v1, cropping (`384x384`), and adding comparison labels.

## External Baselines Referenced in Benchmarks

- **Real-ESRGAN / RealESR-AnimeVideo-v3**: BSD-3-Clause License (Xintao Wang et al.). Referenced solely for external quality comparison; no weights or code are bundled.
