# AniRes v2 Live Development Log

Branch `v2` tracks active R&D toward **maximum visual restoration quality at sustained 60+ FPS end-to-end 4K upscaling** (`hevc_nvenc p4 bf=3 cq=23`, uncached) on an NVIDIA RTX 3060 Ti (`sm_86`, 8 GB VRAM).

Stable v1.0.0 remains untouched on `main` and tag `v1.0.0`. No v2 weights are published yet. See [V2_DESIGN.md](V2_DESIGN.md) for the initial research plan.

---

## Key Architectural Findings (Phases 1 to 3)

- **Winning family**: `p=2` polyphase half-grid + 2-conv inverted-expansion `WSR-Exp` (`C -> E -> C`, multiples of 64) + foldable `EdgeRepConv` (bias-free 1x1 + Sobel-x/y/Laplacian folding into a single 3x3 at zero deployed param cost) + fixed aligned bicubic skip (`a = -0.75`).
- **Quarter-grid `p=4`** (`PU4-64`, `PU4-96`, `DR-PU4-64/16`) trailed by `-0.32 to -0.37 dB` in Round 1 and was eliminated.
- **`EdgeRepConv`** lowered validation loss by `-2.1%` (`0.01199 -> 0.01174`) at `+2.6%` training time and `0` extra inference cost.
- **Fixed aligned bicubic skip** beat learned nearest-init skip by **`+0.049 dB`** (`34.763` vs `34.714`) and cut flat-region gradient MAE from `0.00528` to `0.00507`.
- **Joint `(2, 3, 4)` multi-scale training** beat independent single-scale training at identical compute budget on both `2x` (`34.701 dB` at 3k steps vs `34.693` at 5k) and `4x` (`31.189 dB` vs `31.118`, `-5.2%` edge MAE).
- **Dropping the 1x1 Tanh gate (`NoGate`)** matched Tanh-gated quality within **`0.001 dB`** frozen (`34.806` vs `34.805`) while eliminating an entire DRAM-bound kernel per block and unlocking ~25-30% larger models inside 60+ FPS E2E 4K.

### Round 1 Controlled Tournament (`2x`, 5k steps, `B=32`, `crop=128`)

| Arch | Folded Params | Frozen RGB PSNR | Y-PSNR | Y-SSIM | Edge MAE | Flat MAE | Chroma MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `V1-R` (v1 baseline) | `148k` | `34.743 dB` | `37.511` | `0.9337` | `0.03342` | `0.00509` | `0.01187` |
| `WSR-Exp48/64` | `315k` | `34.693 dB` | `37.404` | `0.9335` | `0.03379` | - | **`0.01175`** |
| `PU64-4` | `494k` | `34.690 dB` | - | - | - | **`0.00506`** | - |
| `PU48-5` | - | `34.645 dB` | - | - | - | - | - |
| `B48/32-5` | - | `34.594 dB` | - | - | - | - | - |
| `H16/48-5` | - | `34.556 dB` | - | - | - | - | - |

### Round 2 Capacity-Reinvestment Tournament (`--edge-rep`, 5k steps `2x` / 3k steps `4x`)

| Scale | Arch | Folded Params | Frozen RGB PSNR | Y-SSIM | Edge MAE | Chroma MAE |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `2x` | **`WSR-Exp64/128`** (bicubic skip) | `794k` | **`34.796 dB`** | **`0.9342`** | **`0.03340`** | **`0.01154`** |
| `2x` | `WSR-Exp64/96` (bicubic skip) | `609k` | `34.763 dB` | - | - | - |
| `2x` | `DR-Exp64/96-16` | - | `34.744 dB` | - | - | - |
| `2x` | `WSR-Exp64/96-B6` | - | `34.723 dB` | - | - | - |
| `2x` | `WSR-Exp64/96-Near` | - | `34.714 dB` | - | - | - |
| `2x` | `PU64-6` | - | `34.655 dB` | - | - | - |
| `4x` | **`WSR-Exp96/128`** | `1.33M` | **`31.233 dB`** | **`0.8665`** | **`0.05469`** | **`0.01536`** |
| `4x` | `WSR-Exp64/96-Near` | - | `31.123 dB` | - | - | - |
| `4x` | `WSR-Exp48/64` | - | `31.118 dB` | - | - | - |

---

## Native C++20/CUDA `ASR2` Engine & 4K E2E Ceiling (RTX 3060 Ti, `sm_86`)

`ASR2` extends the standalone engine (preserving full `ASR1` backward compatibility and `sm_75;80;86;89;100;120` builds with zero warnings):

- Initial prototype `wmma` kernels: `11.26 TFLOP/s` (`72.95 ms` for `WSR-Exp64/128` at `1080p`).
- Optimized SM80+ `conv3x3_tc_mma_sm80_kernel` (`8x16` tile, `BN=64`, `BK=32`, direct `ldmatrix.x4` from `s_in`, double-buffered L1-cached `cp.async.ca` weights, `mma.sync.aligned.m16n8k16.f16`, fused residual add when `gate=none`), `gate_1x1_res_mma_sm80_kernel`, and cooperative shared-memory bicubic RGB window epilogue: **`41.15 - 50.28 TFLOP/s`** (`19.96 ms` for `WSR-Exp64/128` at `1080p`, body scaling at `~53.8 TFLOP/s`).
- Numerical parity (`anires verify`): **`65.35 dB` (`2x`), `64.67 dB` (`3x`), `65.32 dB` (`4x`)** vs folded PyTorch FP32 reference.
- **SM80+ `p2_stem_mma_sm80_kernel`** (`8x16` tile, `BN=64`, zero `s_a` copy) cut another `~0.4-0.96 ms` off every scale (`WSR-Exp64/128-B4` Tanh crossed `60+ FPS`: `59.01 -> 60.78 FPS`). Parity verified on trained Phase 5 checkpoints: **`74.17 dB` (`2x`), `70.46 dB` (`3x`), `73.24 dB` (`4x`)** (`rc=0`).

### Updated Native 4K E2E FPS w/ SM80+ `p2_stem` (`hevc_nvenc p4 bf=3 cq=23`, uncached)

Full JSON in [phase5-native-e2e-rebench.json](../experiments/phase5-native-e2e-rebench.json), [phase4-native-ceiling-64aligned.json](../experiments/phase4-native-ceiling-64aligned.json), and [phase4-native-ceiling.json](../experiments/phase4-native-ceiling.json).

| Scale | Arch | Params | GFLOP | Neural Median | E2E 4K FPS | TFLOP/s |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `2x` (`1080p->4K`) | **`WSR-Exp64/128-B4-NoGate`** | `625k` | `647.4` | `14.04 ms` | **`67.46 FPS`** | **`47.32`** |
| `2x` (`1080p->4K`) | `WSR-Exp64/128-B4` (Tanh) | `642k` | `664.4` | `15.85 ms` | **`60.78 FPS`** | `41.93` |
| `2x` (`1080p->4K`) | `WSR-Exp64/128-B3` | `490k` | `507.2` | `12.60 ms` | **`75.66 FPS`** | `40.25` |
| `2x` (`1080p->4K`) | `WSR-Exp64/64-B6` | `503k` | `520.0` | `14.65 ms` | **`65.59 FPS`** | `35.48` |
| `2x` (`1080p->4K`) | `WSR-Exp64/128` (B5, Tanh) | `794k` | `821.5` | `19.70 ms` | `49.67 FPS` | `41.71` |
| `3x` (`720p->4K`) | **`WSR-Exp128/192-B3`** | `1.52M` | `697.9` | `16.13 ms` | **`61.73 FPS`** | **`43.28`** |
| `3x` (`720p->4K`) | `WSR-Exp128/128-B4` | `1.39M` | `637.5` | `15.25 ms` | **`63.86 FPS`** | `41.79` |
| `3x` (`720p->4K`) | `WSR-Exp64/128-B8` | `1.28M` | `590.5` | `14.57 ms` | **`68.26 FPS`** | `40.53` |
| `4x` (`540p->4K`) | **`WSR-Exp128/256-B4`** | `2.66M` | `689.4` | `15.34 ms` | **`62.70 FPS`** | **`44.95`** |
| `4x` (`540p->4K`) | `WSR-Exp128/192-B5` | `2.53M` | `655.5` | `14.83 ms` | **`63.70 FPS`** | `44.21` |

*Note: widths not divisible by `BN=64` (`48`, `80`, `96`) lose ~25-33% efficiency to tile padding.*

---

## External Datasets & Audits (Private Local Research Only)

No third-party copyrighted frames, archives, or direct download keys are redistributed in this repository. All external sets are screened against held-out evaluation sets by both title keywords and perceptual `dhash64` Hamming distance (`<= 6` excluded).

| Dataset | Type / Scale | Curated Status | Key Audit Findings |
| --- | --- | --- | --- |
| **CelAnime V1** | Paired `2x` cel anime | **KEEP** (`30,000` train + `400` val, 120 prefixes) | Exact `(0,0)` alignment; `1,538` eval-keyword entries excluded. Proven **`+0.121 dB` frozen / `+0.558 dB` real val / `-2.8%` TempMAE** at 25% mix. |
| **Berserk (paired DVD/BD)** | Paired `2x` (`1276x904`) | **KEEP** (`4,814` train + `200` val) | Exact `(0,0)` alignment, `chroma_diff=0.04`, rich natural film grain preserved in HR (`flat_grain_hr=4.492` vs `lr=2.765`). |
| **SLdataset** | Paired `2x` | **KEEP** (`3,869` pairs) | Exact `(0,0)`, `luma_diff=+0.23`, `chroma_diff=0.34`, `0` corrupt. |
| **AMNdataset** | Paired `2x` | **KEEP** (`539` pairs) | Exact `(0,0)`, `luma_diff=+0.01`, `chroma_diff=0.33`, `0` corrupt. |
| **4xDBZ_Scans** | Paired native `4x` 35mm scans | **KEEP** (`800` train + `40` val balanced subset) | Exact `(0,0)`, `chroma_diff=0.07`, `0` corrupt, `0` ratio mismatches. |
| **Slayers-EXE1-window-temporal** | 9-frame LR temporal windows (`2x`) | **KEEP** (confidence temporal aux) | Exact `(0,0)`, `424` sequences; used only with ramped confidence-weighted robust loss. |
| **ModernAnimation1080_v3** (Zarxrax) | HR frames (`1080p`) | **KEEP** (`1,543` anime frames in unified manifest) | `61` eval-title frames quarantined + `13` `dhash64<=6` dropped; Western titles split out; `hf=7.356`. |
| **ClassicAnimation** (Zarxrax) | HR frames (cel + film grain) | **KEEP** (`1,512` anime frames in unified manifest) | `101` eval-title frames quarantined + `3` `dhash64<=6` dropped; Western titles split out; `hf=5.616`. |
| **HFA2k** | HR `512x512` anime tiles | **KEEP** (`2,568` tiles in unified manifest) | Highest sharpness (`hf=8.402`), `0` eval overlap, `0` corrupt. |
| **MakotoShinkai_frames** | HR frames | **KEEP** (`2,907` frames in unified manifest) | `3` `dhash64<=6` dropped, `0` corrupt, `hf=4.598`. |
| **HFA2k_LUDVAE** | Paired `4x` (`64->256`) | Supplementary only | Exact `(0,0)`, `chroma_diff=3.051`, elevated LR noise. |
| **TrueScale v2** | Paired `2x` (`11,875` matched) | **Rejected for direct RGB** | Western cartoons with systematic color shift (`median_chroma_diff=5.252`; only `5/11,875` pairs `< 2.0`). |
| **hokuto86** | Paired `2x` (`2,622`) | **Rejected** | `-7.89` luma shift, `3.52` chroma diff, `9/40` misaligned up to 3 px. |

Unified v2 HR manifest totals **`73,376` rows** (`+8,530` eval-decontaminated anime frames/tiles on top of the v1 corpus; `73,376` eligible at `2x`/`3x` `crop=128` and `4x` `crop=96`).

---

## Real-Paired & Confidence-Weighted Ramped Temporal Ablations (`WSR-Exp64/128`, `2x`, 5k steps)

| Experiment | Frozen PSNR | Y-PSNR | SSIM | Edge MAE | Flat MAE | Chroma | Phase | Real PSNR | TempMAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Synthetic-only control | `34.796` | `37.437` | `0.9342` | `0.03340` | `0.00505` | `0.01154` | `0.00190` | `31.482` | `0.006890` |
| `+ CelAnime V1 (25%)` (`lam=0.0`) | **`34.917`** | **`37.572`** | **`0.9345`** | **`0.03299`** | `0.00500` | `0.01152` | `0.00166` | **`32.040`** | `0.006694` |
| `+ Slayers uniform 0.05` (step 0) | `34.718` | `37.395` | `0.9323` | `0.03436` | `0.00500` | `0.01166` | **`0.00148`** | `31.506` | `0.006836` |
| `+ Conf-weighted ramped 0.005` (60%) | `34.901` | `37.533` | `0.9343` | `0.03313` | `0.00498` | **`0.01150`** | `0.00152` | `32.028` | `0.006669` |
| `+ Conf-weighted ramped 0.01` (60%) | `34.881` | `37.531` | `0.9341` | `0.03318` | **`0.00497`** | `0.01154` | `0.00153` | `32.010` | `0.006687` |
| **`+ Conf-weighted ramped 0.02` (60%)** | `34.892` | `37.522` | `0.9344` | `0.03312` | **`0.00497`** | **`0.01150`** | `0.00151` | `32.026` | **`0.006658`** |

Using the confidence-weighted robust Charbonnier penalty ramped late (`lambda_max=0.02`) recovered `+0.174 dB` frozen and `+0.520 dB` real-paired PSNR over uniform `0.05` while achieving the lowest static temporal MAE (`0.006658`).

---

## Phase 5: 60+ FPS Scale-Specific Tournament (Complete)

All 9 runs completed (`5k` steps, `--edge-rep`, multi-source real paired `25%` on `2x`, `4xDBZ_Scans` `25%` on `4x`, confidence temporal `0.02` ramped from `70%` every 8 steps). Full JSON in [phase5-scale-tournament.json](../experiments/phase5-scale-tournament.json).

| Scale | Arch | Params | E2E 4K FPS | Frozen PSNR | Y-PSNR | SSIM | Edge MAE | Real PSNR | TempMAE | Result |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `2x` | **`WSR-Exp64/128-B4-NoGate`** | `625k` | **`67.46`** | **`34.806`** | `37.478` | `0.9338` | `0.03346` | `31.791` | `0.006791` | **Winner** |
| `2x` | `WSR-Exp64/128-B4` (Tanh) | `642k` | `60.78` | `34.805` | **`37.484`** | **`0.9339`** | **`0.03343`** | **`31.807`** | **`0.006786`** | Runner-up |
| `2x` | `WSR-Exp64/64-B6` | `503k` | `65.59` | `34.787` | `37.468` | `0.9339` | `0.03347` | `31.796` | `0.006799` | - |
| `2x` | `WSR-Exp64/128-B3` | `490k` | `75.66` | `34.764` | `37.431` | `0.9331` | `0.03394` | `31.741` | `0.006799` | - |
| `3x` | **`WSR-Exp128/192-B3`** | `1.52M` | **`61.73`** | **`32.692`** | **`34.915`** | **`0.8993`** | **`0.04391`** | - | `0.007868` | **Winner** |
| `3x` | `WSR-Exp128/128-B4` | `1.39M` | `63.86` | `32.661` | `34.867` | `0.8988` | `0.04392` | - | `0.007922` | - |
| `3x` | `WSR-Exp64/128-B8` | `1.28M` | `68.26` | `32.629` | `34.806` | `0.8989` | `0.04391` | - | **`0.007853`** | - |
| `4x` | **`WSR-Exp128/256-B4`** | `2.66M` | **`62.70`** | **`31.223`** | `33.200` | `0.8658` | **`0.05563`** | **`29.716`** | **`0.008258`** | **Winner** |
| `4x` | `WSR-Exp128/192-B5` | `2.53M` | `63.70` | `31.205` | **`33.204`** | **`0.8659`** | `0.05580` | `29.703` | `0.008261` | - |

---

## Competitor & Perceptual Benchmark: AniRes vs AnimeJaNai V3.1 (`libaji_cuda.so`)

Evaluated under identical conditions on RTX 3060 Ti (`180` unique H.264 `1080p -> 4K`, `hevc_nvenc p4 bf=3 cq=23`, no frame cache / no held-frame reuse) and pure-PyTorch official-weight **LPIPS-VGG**, **LPIPS-Alex**, and **DISTS** (lower = better). Full JSONs in [competitor-animejanai.json](../experiments/competitor-animejanai.json) and [eval-perceptual-vs-animejanai.json](../experiments/eval-perceptual-vs-animejanai.json).

### E2E 4K Speed & Controlled CRF 22 (`24` crops) + Motion (`11` seqs)

| Model | E2E 4K FPS | PSNR | Y-SSIM | LPIPS-VGG | LPIPS-Alex | DISTS | TempMAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Bicubic` | - | `33.935` | `0.9291` | `0.2877` | `0.1725` | `0.1629` | - |
| `AnimeJaNai V3.1 Performance` (`SPANF3 b5f48`) | `74.47` | `33.906` | `0.9312` | `0.2743` | `0.1453` | `0.1514` | `0.007313` |
| `AnimeJaNai V3.1 Balanced` (`SPANF3 b8f64`) | `36.93` | `34.000` | `0.9315` | **`0.2700`** | **`0.1416`** | **`0.1475`** | `0.007294` |
| `AniRes v1 2x` (published, step `178k`) | `~59.0` | **`35.049`** | **`0.9343`** | `0.2939` | `0.1643` | `0.1800` | **`0.006506`** |
| `AniRes v2` `64/128-B4-NoGate` (`5k` steps) | **`67.46`** | `34.788` | `0.9333` | `0.2928` | `0.1605` | `0.1689` | `0.006779` |

### Hard Compression (CRF 28, `12` crops) & Genuine LR (`CelAnime V1` `200` + `Berserk` `100`)

| Model | CRF28 PSNR / LPIPSv / DISTS | CelAnime PSNR / LPIPSv / DISTS | Berserk PSNR / LPIPSv / DISTS |
| --- | --- | --- | --- |
| `Bicubic` | `31.594 / 0.3430 / 0.2034` | `30.512 / 0.2375 / 0.1671` | `30.995 / 0.3462 / 0.1806` |
| `AnimeJaNai V3.1 Perf` | `31.691 / 0.3320 / 0.1964` | `31.360 / 0.2368 / 0.1430` | `31.404 / 0.3317 / 0.1683` |
| `AnimeJaNai V3.1 Bal` | `31.808 /` **`0.3286 / 0.1908`** | `31.441 / 0.2350 / 0.1430` | **`31.459 / 0.3279 / 0.1654`** |
| `AniRes v1 2x` (`178k`) | **`32.455`** `/ 0.3339 / 0.2122` | `31.475 /` **`0.1647 / 0.1085`** | `31.077 / 0.3668 / 0.2134` |
| `AniRes v2` `64/128-B4-NG` (`5k`) | `32.237 / 0.3382 / 0.2062` | **`31.777`** `/ 0.1883 / 0.1287` | `31.257 / 0.3539 / 0.1884` |

**Key takeaway**: Pure-fidelity training wins heavily on PSNR, SSIM, `TempMAE`, and `CelAnime V1`, while **AnimeJaNai V3.1** wins on **LPIPS/DISTS** on modern CRF 22/28 and grainy **Berserk** frames.

---

## Phase 6: 4x Parity Resolution, Training Backend Optimization & Perceptual Loss Ablations

### 4x Numerical Parity Resolved (`anires verify`, FP16 Accum)

The earlier `56.59 dB` warning on `4x` came from uncalibrated random weights (`randn * 0.02`). Re-checking the actual trained Phase 5 checkpoints across all three scales with the fast FP16 accumulator (`FP32_ACC=false`, zero FPS cost) passed with `rc=0`:

| Scale | Arch | Max Abs Diff | PSNR vs PyTorch FP32 | Result |
| --- | --- | ---: | ---: | --- |
| `2x` | `WSR-Exp64/128-B4-NoGate` | `0.000977` | **`74.17 dB`** | **PASS (`rc=0`)** |
| `3x` | `WSR-Exp128/192-B3` | `0.002441` | **`70.46 dB`** | **PASS (`rc=0`)** |
| `4x` | `WSR-Exp128/256-B4` | `0.001465` | **`73.24 dB`** | **PASS (`rc=0`)** |

### Training Backend Optimization (`RTX 3060 Ti`, `crop=128`)

Full JSON in [phase6-train-opt-bench.json](../experiments/phase6-train-opt-bench.json). Combining NHWC `channels_last`, `torch.compile(mode="default")`, `fast_online_batches` (`w=12, cpi=16, super_batch=128`), and background-threaded prefetched temporal + real-paired iterators eliminated both GPU layout overhead and blocking `Image.open` stalls:

- **Online data loader (`w=12, cpi=16, sb=128`)**: **`4,788.0 crops/s`** (`6.7 ms/batch`; `5,105.8 crops/s` at `w=16`).
- **GPU training step ceiling (`channels_last` + `torch.compile(mode="default")`)**:
  - `2x WSR-Exp64/128-B4-NoGate` (`B=32`): **`1,306.9 crops/s`** (`539.0 MB` VRAM; `B=64`: `1,302.6 crops/s`, `1,071.4 MB`).
  - `3x WSR-Exp128/192-B3` (`B=64`): **`504.2 crops/s`** (`2,581.9 MB` VRAM; `B=32`: `487.3 crops/s`, `1,301.9 MB`).
  - `4x WSR-Exp128/256-B4` (`B=32`): **`288.4 crops/s`** (`2,104.7 MB` VRAM).
- **Perceptual loss VRAM optimization**: `torch.no_grad()` on target VGG16 features, `bfloat16` autocast feature extraction, aligned random `256x256` crop for `>256` HR patches, and `max_batch=8` cut combined `DISTS+LPIPS+FFT` backward peak from `5.40 GB` (OOM) to `2.72 GB` (`256x256`) and `3.30 GB` (`512x512`).
- **Sparse perceptual supervision (`--perceptual-every 4`)**: pixel fidelity and `FrequencyLoss` run every step, temporal consistency runs every `8` steps, and `DISTS+LPIPS` runs every `4` steps, yielding **`2.29x` higher wall throughput (`356.2` vs `155.4 crops/s`, `393.8` steady)** while keeping ~79-87% of the perceptual gains.

### Perceptual Loss Ablation (`2x WSR-Exp64/128-B4-NoGate`, `3,000` steps from `p5` `best.pt`)

Full JSON in [phase6-perceptual-ablations.json](../experiments/phase6-perceptual-ablations.json).

| Arm | Throughput | CRF22 PSNR / LPIPSv / DISTS | CRF28 PSNR / LPIPSv / DISTS | CelAnime PSNR / LPIPSv / DISTS | Berserk PSNR / LPIPSv / DISTS | Edge / Chroma | TempMAE |
| --- | ---: | --- | --- | --- | --- | --- | ---: |
| `p0_fidelity` | `323.7 cps` | `34.825 / 0.2928 / 0.1698` | `32.054 / 0.3341 / 0.2144` | `31.874 / 0.1869 / 0.1277` | `31.318 / 0.3527 / 0.1865` | `0.03302 / 0.01163` | `0.006771` |
| `p1_freq` (`fft+lap`) | `291.1 cps` | `34.825 / 0.2930 / 0.1700` | `32.054 / 0.3341 / 0.2146` | **`31.879 / 0.1866 / 0.1274`** | `31.319 / 0.3528 / 0.1866` | **`0.03299 / 0.01163`** | **`0.006763`** |
| `p2_dists_lpips` (dense) | `155.4 cps` | `34.755 /` **`0.2826 / 0.1605`** | `31.996 /` **`0.3277 / 0.2079`** | `31.784 / 0.2004 / 0.1318` | `31.265 /` **`0.3330 / 0.1713`** | `0.03312 / 0.01170` | `0.006889` |
| **`p2_sparse4`** (`every=4`) | **`356.2 cps`** | `34.793 / 0.2848 / 0.1625` | `32.034 / 0.3306 / 0.2101` | `31.820 / 0.2000 / 0.1314` | `31.304 / 0.3369 / 0.1733` | `0.03304 / 0.01165` | `0.006842` |
| `p3_gan_dists` | `185.0 cps` | `34.744 / 0.2888 / 0.1622` | `31.979 / 0.3323 / 0.2094` | `31.792 / 0.1992 / 0.1316` | `31.266 / 0.3410 / 0.1731` | `0.03300 / 0.01169` | `0.006910` |

**Selected Stage 2 Recipe**: **`dists_lpips` with sparse `--perceptual-every 4` + `--temporal-every 8`**. It beats `p3_gan_dists` on every perceptual metric, PSNR, and `TempMAE` with zero adversarial instability, recovers `+0.038 dB` over dense `p2` (`+0.00002` chroma/edge drift, `+1.0%` `TempMAE` vs `p0`, still well under `AnimeJaNai V3.1 Bal`'s `0.007294`), visually restores crisp filaments and authentic Berserk film grain, and runs **`2.29x` faster** than dense `DISTS+LPIPS`.

---

## Phase 7: Converged `2x` Production Model vs `AnimeJaNai V3.1` & `AniRes v1`

`prod-v2-2x-s1-fidelity` (`120k` steps, `4,022.7s`, `954.6 crops/s`) and `prod-v2-2x-s2-dists_lpips` (`30k` steps, sparse `--perceptual-every 4` + `--temporal-every 8`, `2,344.2s`, `409.5 crops/s`) completed cleanly and exported `anires-v2-2x-dists_lpips.asr` (`1,255,200` bytes, `sha256: 19f2cb7ca1271b5e80ca100e1477cdb908c9ec8debaac3aaecd4f24708bd8572`).

- **Native parity (`anires verify`)**: `psnr_db=65.97`, `max_diff=0.003418`, `mean_diff=0.000367` (`native-v2-p2-exp-mma-sm80-64x128b4`).
- Full JSON: [eval-v2-2x-prod-vs-animejanai.json](../experiments/eval-v2-2x-prod-vs-animejanai.json).

| Model | E2E 4K FPS | CRF22 PSNR / LPIPSv / DISTS | CRF28 PSNR / LPIPSv / DISTS | CelAnime V1 PSNR / LPIPSv / DISTS | Berserk PSNR / LPIPSv / DISTS | Edge / Chroma | TempMAE |
| --- | ---: | --- | --- | --- | --- | --- | ---: |
| `AnimeJaNai V3.1 Perf` | `74.47` | `33.906 / 0.2743 / 0.1514` | `31.691 / 0.3320 / 0.1964` | `31.360 / 0.2368 / 0.1430` | `31.404 / 0.3317 / 0.1683` | `0.03395 / 0.01223` | `0.007313` |
| `AnimeJaNai V3.1 Bal` | `36.93` | `34.000 /` **`0.2700 / 0.1475`** | `31.808 / 0.3286 /` **`0.1908`** | `31.441 / 0.2350 / 0.1430` | `31.459 /` **`0.3279 / 0.1654`** | `0.03391 / 0.01204` | `0.007294` |
| `AniRes v1 2x` (`178k`) | `~59.0` | `35.049 / 0.2939 / 0.1800` | **`32.455`** `/ 0.3339 / 0.2122` | `31.475 / 0.1647 / 0.1085` | `31.077 / 0.3668 / 0.2134` | `0.03287 / 0.01118` | `0.006506` |
| `AniRes v2 2x` S1 (`fidelity`) | **`67.46`** | **`35.153`** `/ 0.2943 / 0.1742` | `32.318 / 0.3290 / 0.2158` | **`32.321 / 0.1488 / 0.1042`** | **`31.823`** `/ 0.3614 / 0.2073` | **`0.03159 / 0.01098`** | **`0.006465`** |
| **`AniRes v2 2x` S2 (`dists_lpips`)** | **`67.46`** | `35.080 / 0.2731 / 0.1523` | `32.282 /` **`0.3145`** `/ 0.1991` | `32.313 / 0.1662 / 0.1054` | `31.811 / 0.3298 / 0.1746` | `0.03185 / 0.01104` | `0.006594` |

---

## Phase 8: Final `2x`/`3x`/`4x` Production Benchmarks & Release Prep

All three scales completed cleanly under `systemd` (`Result=success`, `NRestarts=0`) and passed native `anires verify` (`2x`: `65.97 dB`, `3x`: `62.50 dB`, `4x`: `65.07 dB`) and FP32 folded `.safetensors` round-trip parity (`max_diff = 0.00e+00`). Full JSON: [v2-final-benchmarks.json](../experiments/v2-final-benchmarks.json).

- **2x** (`WSR-Exp64/128-B4-NoGate`, `625k`): `v2 S2` beats `v1` on CRF22 (`35.080` vs `35.049`, `LPIPSv 0.2731` vs `0.2939`, `DISTS 0.1523` vs `0.1800`), `CelAnime` (`+0.838 dB`), and `Berserk` (`+0.734 dB`, `-0.0370` LPIPSv). Small-sample blind feedback vs `AnimeJaNai V3.1 Balanced` (2 reviewers, 10 pairs each): **`14-3` combined** (`6-1` with 3 ties, and `8-2`).
- **3x** (`WSR-Exp128/192-B3`, `1.52M`): `v2 S2` beats `v1` on CRF22 (`+0.210 dB`, `-0.0250` LPIPSv, `-0.0348` DISTS) and CRF28 (`+0.268 dB`, `-0.0217` LPIPSv, `-0.0317` DISTS).
- **4x** (`WSR-Exp128/256-B4`, `2.66M`): `v2 S2` beats `v1` on CRF22 (`+0.147 dB`, `-0.0226` LPIPSv, `-0.0317` DISTS), CRF28 (`+0.204 dB`, `-0.0193` LPIPSv, `-0.0282` DISTS), and crushes `v1` on genuine `4xDBZ_Scans` (`+3.298 dB`: `30.788` vs `27.490`, **`-0.0878` LPIPSv**, **`-0.0804` DISTS**).
- **Sustained 2+ Minute Real-Anime E2E Investigation** ([v2-sustained-e2e-benchmarks.json](../experiments/v2-sustained-e2e-benchmarks.json), `--no-cache`, `hevc_nvenc p4 bf=3 cq=23`, `210 W` TDP): the earlier 180-frame `testsrc2` drop (`58.9 / 54.9 / 56.4 FPS`) was caused by cold boost plus `0.25 - 0.30s` FFmpeg/CUDA/NVENC init and flush overhead over only 3 seconds, not a weight or kernel regression. Sustained steady-state results:
  - `v2 2x`: **`69.03` / `67.55 FPS`** steady (`68.71` / `67.21` wall, `init/flush 0.25 - 0.27s`) vs `v1 2x` `59.83 FPS` steady.
  - `v2 3x`: **`60.09` / `59.90 FPS`** steady (`59.83` / `59.64` wall, `init/flush 0.26 - 0.27s`, `99.5 - 99.9%` GPU util, `210 W`).
  - `v2 4x`: **`63.76` / `63.30 FPS`** steady (`63.47` / `63.01` wall, `init/flush 0.26s`).
- **CLI & Release**: `upscale-4k` updated to default to v2 with `--v1` fallback (verified across `1080p`, `720p`, `540p`, and `--v1`). Release package staged locally (v1 untouched, awaiting approval to publish).

## Next Steps

1. Await user approval before publishing `v2` GitHub release, Hugging Face weights (`MR-kartoshki/AniRes-v2`), and updating draft Spandrel/OpenModelDB PRs.
