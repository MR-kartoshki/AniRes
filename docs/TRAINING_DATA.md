# Training Data & Evaluation Methodology

AniRes v1 does **not** redistribute any copyrighted training images or video frames. This document describes the corpus structure, curation pipeline, degradation synthesis, split isolation, and evaluation methodology used to train the released v1 weights.

## 1. Corpus Composition

AniRes v1 (2x, 3x, and 4x) was trained on two combined high-resolution sources with randomized online degradation:

| Component | Count | Split Strategy | Purpose |
| --- | ---: | --- | --- |
| Curated anime frames | `12,250` distinct HR frames (`2,000` temporal sequences) | Title-isolated | Real cel-shaded lineart, grain, gradients, and motion/hold behavior |
| Curated 2D illustrations | `72,412` unique curated images (`33,970` distinct artists) | Artist-disjoint | Broad line-weight, color palette, shading, and texture diversity |

Illustration curation statistics (recorded prior to training):
- Scanned records: `89,506` (`5,973` missing, `29` non-image, `2` decode errors, `2` dimension mismatches)
- Accepted pre-dedup: `83,500`
- Exact/near duplicates removed: `11,088`
- Unique curated records: `72,412` (`63,446` train / `4,461` val / `4,505` test)
- Resolution range: `2.00 MP` min, `5.76 MP` median, `142.59 MP` max
- Artist cap applied during curation to prevent any single artist from dominating the corpus (highest artist count: `77` images)

## 2. Online Degradation Pipeline

Rather than training on a fixed static dataset of degraded pairs, AniRes synthesizes fresh LR/HR training pairs on the fly during training (`anires/pairs.py`, `anires/online_data.py`, `anires/gpu_degrade.py`):

- **Randomized downscaling**: mixes standard resampling kernels (`area`, `bilinear`, `bicubic`, `lanczos`) with randomized scale factors matching target scale (`2x`, `3x`, `4x`).
- **Pre-compression & spatial artifacts**: randomized light blur, sharpening, and sensor/compression noise to mimic real broadcast and web encodes.
- **Codec roundtrip simulation**: batched intra-only FFmpeg encodes across `libx264`, `libx265`, and `libsvtav1` (`yuv420p` and 10-bit `yuv420p10le`) across randomized CRF ranges.
- **Random crops & augmentations**: aligned HR/LR crops extracted dynamically from source frames.

## 3. Evaluation Isolation & Flat-Patch Filtering

- **Isolated evaluation titles**: evaluation sequences (including *Sol Levante*, CC-BY-4.0) are held out completely from training and validation optimization.
- **Two deterministic release suites**:
  - **Full-frame temporal suite**: `65` full-frame 3-frame frozen sequences measuring `rgb_psnr`, `y_psnr`, `y_ssim`, `edge_mae`, `flat_gradient_mae`, `chroma_mae`, and `static_temporal_mae`.
  - **Textured validation patches**: `740` candidate patches per scale, filtering out solid-white/flat patches whose `17 * scale` interior pixel standard deviation is `< 0.255` (`0–255` scale). This prevents artificial `120 dB` exact-zero MSE spikes from skewing checkpoint selection (`708` evaluated at 2x, `727` at 3x, `726` at 4x).

## 4. Training Schedule Summary

- Optimizer: AdamW (BF16 mixed precision, differentiable foldable `RepConv` with `tanh` residual gating, custom SM86 WMMA CUDA training kernels + CUDA Graph step capture).
- Total steps per scale: `200,000` steps.
- Released EMA checkpoint steps selected via corrected textured-patch validation:
  - **2x** (`anires-v1-2x`): step `178,000`
  - **3x** (`anires-v1-3x`): step `168,000`
  - **4x** (`anires-v1-4x`): step `188,000`

## 5. Training on Your Own Data

`anires-train` accepts one or more JSONL manifests (`--online-manifest`) relative to `--corpus-root`. Each line is a JSON object:

```json
{"title": "show-or-artist-id", "split": "train", "width": 1920, "height": 1080, "files": ["rel/path/frame_001.png"]}
```

- `split` must be one of `"train"`, `"val"`, or `"test"`. Keep titles/artists strictly disjoint across splits.
- Multiple entries in `"files"` represent consecutive temporal frames if temporal training is enabled.

## 6. Copyright & Redistribution Policy

No third-party copyrighted frames, illustrations, or dataset manifests are included in this repository or the Hugging Face weights release. The visual comparison strips in `docs/assets/` are generated strictly from **Sol Levante** (Netflix and Production I.G), licensed under **Creative Commons Attribution 4.0 (CC-BY-4.0)**.
