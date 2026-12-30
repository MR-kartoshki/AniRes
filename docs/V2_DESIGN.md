# AniRes v2: architecture and hardware co-design specification

**Planning revision 2.0 | 30 December 2026 | Post-v1-release research foundation; implementation authorized separately**

## 0. Executive decision

AniRes v2 should be selected through a small, deliberately diverse architecture tournament, not through an assumption that a particular published network is best. The core opportunity is to spend fewer operations on each original-resolution pixel and more on useful context, while exploiting the direct video-surface pipeline and independent CUDA backend that distinguish AniRes from general SR runtimes.

**Primary objective:** maximize restoration quality subject to sustained uncached 60+ FPS end-to-end 4K video on RTX 3060 Ti, for 1080p 2×, 720p 3× and 540p 4×. The candidates below are starting points, not fixed capacity limits or mandatory experiments. Increase width, depth, context and detail capacity until the measured quality-latency frontier is established. Select independently for each scale where beneficial.

**Required competing candidates:**
- PU48-5: dense half-grid 48-channel control, likely stronger than aggressively bottlenecked candidates if capacity is critical.
- PU32-5 and B48/24-5: speed-biased controls; compare matched arithmetic against partial-spatial mixing.
- B64/32-5 and PU64-4: wider quality-biased controls.
- PU4-64 / YPU4-64: high-capacity quarter-grid candidate. Risky but too promising to discard on theory alone. Retain a phase-preserving shallow path as a possible mitigation.
- P48/32-5: partial-spatial convolution with dense pointwise mixing, conditional on a genuinely fast fused kernel.
- H16/48-5: shallow full-resolution features before contraction. Tests whether delicate linework needs local processing before spatial rearrangement.
- V1-R: exact v1 topology, retrained control and training-only improvements. Essential to separate architecture gains from training gains.

**Recommended sequence:** (1) baseline & workload characterization; (2) mathematical/protocol agreement; (3) small native kernel benchmark feasibility matrix; (4) matched short training topology tournament; (5) head, phase and color-domain ablations; (6) optimize 2–3 survivors at native kernel level; (7) teacher, losses, data and temporal training; (8) full 2×/3×/4× training; (9) QAT/precision and portability; (10) frozen release tests.

**Target:** highest validated restoration quality within the throughput constraint, with no hidden temporal, chroma or detail regressions. Faster models are welcome, but do not sacrifice quality merely to maximize FPS.

**Evidence status:** this revision incorporates the user's reported published v1 results and later architectural discussions. Calculations are analytical, not measured v2 latency. No new GPU experiments or independent live repository verification were performed for this revision. Validate source-level assumptions against the published v1 tag.

## 1. V1 reference and success contract

### Measured/reported baseline

| Item | V1 result |
|---|---:|
| Backbone | 32 channels, 5 blocks, 3 foldable spatial convolutions/block |
| Gate | 1×1 projection of residual followed by scaled tanh |
| Reconstruction | LR RGB skip + dense 3×3 residual head, PixelShuffle |
| 2× parameters | 164,324 training; 148,484 folded |
| 2× .asr | 297,032 bytes (reported final export) |
| Theoretical receptive field | 35×35 LR pixels |
| 1080p→4K native neural latency | 15.77 ms / 63.39 FPS (MMA-v7 tuning); release checkout 16.33 ms / 61.23 FPS |
| End-to-end video | 2× 57.53 FPS release regression; 59.40 FPS best reported 450-frame clip |
| 720p→4K 3× | 8.11 ms / 123.35 FPS release inference; 82.72 FPS E2E regression |
| 540p→4K 4× | 4.91 ms / 203.58 FPS release inference; 86.53 FPS E2E regression |
| Training status | All three scales completed 200k steps each; selected checkpoints 178k/168k/188k |
| Live 2× training | ~1,900 LR crops/s, batch 32, crop 96, BF16 |
| Held-frozen full-frame evaluation | 65 sequences, 195 frames; RGB PSNR 35.791 dB, Y PSNR 37.830 dB, Y-SSIM .9191 |
| RealESR-AnimeVideo-v3 on that same suite | RGB 32.499 dB, Y 34.007 dB, Y-SSIM .9089 |
| Bicubic on same suite | RGB 34.634 dB |
| V1 textured patches | 708 patches, RGB 33.526 dB; flat-gradient error not uniformly better than AnimeVideo-v3 |

The published native stack uses tiled Tensor Core WMMA/MMA convolution, MMA-v7/v8, architecture-specific Turing and Blackwell TMA paths, persistent autotuning and exact boundary-clamped banding, fused block end, NV12/P010-compatible surface processing, asynchronous decode/inference/encode, exact frame cache, and no PyTorch/TensorRT inference dependency. Training uses PyTorch orchestration with differentiable reparameterization, native fused CUDA forward + backward, graph replay, and real software codec degradation. These strengths should remain; Python removal from training was already experimentally rejected as a meaningful speedup.

Freeze this baseline, the published scale-specific models, the existing engine binary/config, model hashes and benchmark fixture hashes. V2 work belongs in a separate experimental lineage. Do not select architectures on the existing held-out test titles repeatedly; they become historical regression references once used for selection. Create fresh untouched release test titles.

### Define the product goals in measured units

| Scale | Released neural latency | Initial neural budget | Nominal capacity multiplier at unchanged efficiency |
|---|---:|---:|---:|
| 2× 1080p | 16.33 ms | 14 ms | 0.86× |
| 3× 720p | 8.11 ms | 14 ms | 1.73× |
| 4× 540p | 4.91 ms | 14 ms | 2.85× |

The 14 ms budget is a starting heuristic, not a hard requirement. A pipelined 60 FPS workload has a 16.67 ms frame interval; concurrent contention, queueing and encoding determine the actual permissible inference time. The reported GA104 HEVC p4/bf3/CQ23 standalone ceiling is ~88 FPS on one fixture (old p5/bf3 ~63 FPS); p3/bf0 reached ~159 FPS with different bitrate/quality tradeoffs. Hold encoding settings fixed for comparison. Do not equate FPS with per-frame latency or change encoder quality to manufacture a pass. At a hypothetical 3× improvement in effective cost per useful unit of computation, the nominal capacity multipliers become 2.57×, 5.18× and 8.55×; these are illustrative, not parameter or quality predictions.

Test native 4K workloads at all scales, odd sizes, 10-bit and real episode-length workloads. Select the highest-quality feasible point, not the fastest candidate.

## 2. A rigorous cost model

### 2.1 Definitions

Let LR image have H×W pixels, N=H·W. Let p be spatial contraction (1, 2, or 4), A=N/p² the backbone spatial area (pad/crop real odd dimensions explicitly). Let C be outer channels, K inner channels, B blocks, s output scale. For a convolution with kernel k×k, input I and output O:

- weights = k²IO; biases = O.
- direct arithmetic = 2A k²IO FLOP, counting multiply-add as 2.
- ideal materialized activation read+write = 2A(I+O) bytes in FP16, ignoring repeated halo loads, weights, residuals and cache effects.
- A 3×3 layer expands the theoretical input support by 2p LR pixels per spatial axis; a 1×1 layer adds zero.
- For p×p input rearrangement followed by L spatial 3×3 layers, LR receptive support = p(1+2L). This is maximum theoretical support, not effective receptive field.

For the dense body, B blocks of 3 convolutions cost 2A·27BC². For the asymmetric block C→K→K→C, cost 2A·9B(2CK+K²), plus gate. The coefficient ratio relative to dense is (2CK+K²)/(3C²). At C=48, K=32, that is 0.5926: 40.74% less body convolution arithmetic. The outer width is retained. The tradeoff is that each nonlinear residual branch compresses through K and can lose useful information.

Per block gate C→C costs 2AC². All estimates including this gate are useful for choosing topology. Activation, tanh, biases, skip interpolation, color conversion, clamping, padding, quantization and cache control must be measured separately. Do not convert arithmetic reductions straight into claims of FPS.

### 2.2 V1 exact arithmetic cross-check

At 1920×1080 with N=2,073,600, v1 weights (excluding biases) are:
- stem: 9·3·32 = 864;
- body: 15·9·32² = 138,240;
- gate: 5·32² = 5,120;
- 2× RGB head: 9·32·12 = 3,456;
- learned depthwise RGB skip: 9·12 = 108.
- total 147,788 weights, 696 biases, 148,484 folded parameters.

Total dense/direct conv arithmetic including the gate and skip: **612.91 GFLOP/frame**. This is a more complete denominator than the ~0.59 TFLOP rough estimate in the earlier report. Dividing by the historical 20.04 ms yields **30.58 TFLOP/s direct-equivalent throughput**, consistent with Neon's historical reported 30.56. The newer 15.77 ms run corresponds to ~38.87 direct-equivalent TFLOP/s using this denominator. This is an application efficiency measure, not a hardware peak or literal instruction counter.

One materialized 32-channel FP16 v1 map at 1080p is 132.71 MB (decimal). Fifteen body read/write passes alone represent 3.981 GB of idealized activation movement per frame. Actual DRAM traffic can be lower because of reuse/fusion or higher due to halos, extra operations, and layout. The figure is logical tensor traffic, not a strict DRAM lower bound. At 50 FPS, ~199 GB/s of these logical reads/writes. Memory matters.

### 2.3 SM86 first-order roofline

Use a sensitivity model, not an asserted hardware measurement. For the original GDDR6 RTX 3060 Ti variant, assume 448 GB/s nominal bandwidth (256-bit × 14 Gbit/s), and ~64.8 dense FP16 Tensor TFLOP/s at nominal clocks as a planning peak; actual board revision, memory type and measured clocks can differ. The exact sustained ceiling must be calibrated with device query and measured copy/GEMM/conv microbenchmarks at operating power and temperature. Do not use advertised sparse peak as dense throughput.

For kernel i, T_i ≥ max(F_i/P_i, D_i/B_i), where F is operations, D actual DRAM bytes, and P/B applicable throughput. This ignores latency, synchronization, non-matrix instructions and pipeline overlap, so sum the estimates by dependent kernels plus actual overhead, not blindly max globally. For a pipelined decode/infer/encode system, steady-state T ≥ max(stage times) if resources do not contend; shared VRAM bandwidth, queues and encoder stalls can increase it. End-to-end latency includes queue depth, not just throughput.

| Neural target | Budget | Arithmetic at 30.58 T/s | Arithmetic at 40 T/s | Arithmetic at 64.8 T/s |
|---|---:|---:|---:|---:|
| 60 FPS | 16.67 ms | 510 GF | 667 GF | 1,080 GF |
| 80 FPS | 12.50 ms | 382 GF | 500 GF | 810 GF |
| 100 FPS | 10.00 ms | 306 GF | 400 GF | 648 GF |
| 120 FPS | 8.33 ms | 255 GF | 333 GF | 540 GF |

The full budget numbers are upper screening envelopes before separate fixed overhead; if 2 ms is unavailable for matrix operations, e.g. 100 FPS at 30.58 T/s permits ~245 GF. The 30.58 figure includes v1 overhead, so treating it as pure fixed kernel efficiency plus overhead may double-count. Use the table only to test sensitivity, then measure separate components. A 216 GF model might have enough arithmetic room, but an inefficient kernel can still miss 100 FPS.

For a large feature map, ballistic arithmetic intensity of a single materialized C→C 3×3 in FP16 is 4.5C FLOP/byte under ideal one read+write (144 at C32, 216 at C48). C→K is 9CK/(C+K) FLOP/byte (172.8 for 48→32). Compare to ~145 dense peak FLOP/byte at 64.8/448; actual sustainable balance differs. Depthwise 3×3 offers only ~4.5 FLOP/byte before overhead, a warning that nominal FLOP reduction may lead to bandwidth limitation. Measure roofline counters including DRAM read/write, L2 hit rate, SM occupancy, Tensor pipe active, shared-memory bank conflicts, instruction stalls and registers.

## 3. Candidate architectures (precise designs, not marketing names)

### 3.1 Common reference topology

All candidates below have a defined deployable graph rather than reliance on an unspecified operator. Baseline PU model:
1. p×p polyphase spatial rearrangement of RGB (3p² channels).
2. 3×3 stem to C, ReLU.
3. B residual blocks. Dense: 3×3 C→C, ReLU, 3×3 C→C, ReLU, 3×3 C→C. Bottleneck: C→K→K→C with same activations. Default v1 gate, projection of residual into C followed by 0.5·tanh; output (x+r)·(1+g).
4. 3×3 head C→3(ps)²; deterministic PixelShuffle(ps); add fixed aligned RGB skip, clamp. Use a simple bicubic skip for controlled topology experiments. A learned per-phase skip is an independent ablation; it adds small arithmetic and parameters. Fixed skip costs omitted from calculated tables. This is a candidate choice, not a claim bicubic is optimal.
5. Native YUV candidate instead consumes p² luma phases and 2(p/2)² native chroma phases, for even p, and emits (ps)² luma phases plus 2(ps/2)² chroma phases. The three planes get separate deterministic aligned skips. Use scalar bias per output channel.

Training uses foldable linear branches and reparameterization wherever dimension-compatible. Bottleneck C→K and K→C cannot use an arbitrary identity matrix; only dimension-compatible internal convolutions can include a true identity. For others, use dense + 1×1 or a defined projection (trainable or fixed) with correct zero/identity branch initialization. Initial block residual must be zero (including unequal-width last projection), gate zero-initialized. Initialize head residual near zero so start is the known aligned interpolation. Keep exact training vs deployment parity.

### 3.2 Calculated architecture table

All numbers are 2× 1920×1080→3840×2160. Includes dense stem, body, gate and reconstruction weights and biases; excludes fixed interpolation skip and its execution. V1 includes its actual learned skip. Body traffic counts raw logical FP16 reads+writes, excludes residual and gates. H16 is defined below; P48 has partial layers and additional channel-copy/alias considerations. No claims about real latency.

| Candidate | p | C/K | B | Folded params | GFLOP/frame | Body traffic GB | LR RF side |
|---|---:|---|---:|---:|---:|---:|---:|
| V1 measured reference | 1 | 32/32 | 5 | 148,484 | 612.91 | 3.981 | 35 |
| PU24-5 RGB | 2 | 24/24 | 5 | 94,152 | 97.04 | .746 | 70 |
| PU32-5 RGB | 2 | 32/32 | 5 | 161,360 | 166.55 | .995 | 70 |
| PU32-7 RGB | 2 | 32/32 | 7 | 218,960 | 226.01 | 1.393 | 94 |
| PU48-4 RGB | 2 | 48/48 | 4 | 284,832 | 294.42 | 1.194 | 58 |
| PU48-5 RGB | 2 | 48/48 | 5 | 349,536 | 361.30 | 1.493 | 70 |
| B48/24-5 RGB | 2 | 48/24 | 5 | 167,856 | 173.19 | .995 | 70 |
| B48/32-5 RGB | 2 | 48/32 | 5 | 222,656 | 229.92 | 1.161 | 70 |
| **YB48/32-5** | 2 | 48/32 | 5 | **209,672** | **216.48** | **1.161** | **70** |
| YB48/32-5, 1×1 head | 2 | 48/32 | 5 | 200,456 | 206.93 | 1.161 | 66 |
| B48/32-6 RGB | 2 | 48/32 | 6 | 261,984 | 270.53 | 1.393 | 82 |
| B64/32-5 RGB | 2 | 64/32 | 5 | 286,512 | 295.94 | 1.327 | 70 |
| PU64-4 RGB | 2 | 64/64 | 4 | 494,448 | 511.47 | 1.593 | 58 |
| H16/48-5 RGB | 2 | 48/48 | 5 | 347,872 | 360.91 | 1.493 + stem | 68 |
| P48/32-5 RGB | 2 | 48/32 | 5 | 142,016 | 146.31 | ~1.161 | 50 |
| YP48/32-5 | 2 | 48/32 | 5 | 129,032 | 132.88 | ~1.161 | 50 |
| PU4-64 RGB | 4 | 64/64 | 5 | 713,216 | 184.47 | .498 | 140 |
| YPU4-64 | 4 | 64/64 | 5 | 644,000 | 166.55 | .498 | 140 |
| YPU4-96 | 4 | 96/96 | 5 | 1,396,032 | 361.30 | .746 | 140 |

For illustration, YB48/32-5 requires ~35.3% of v1 direct conv arithmetic and ~29.2% of v1 body logical traffic, while holding 1.41× folded parameters. PU4-64 RGB requires 30.1% of arithmetic, 12.5% body traffic and 4.80× parameters. PU48-5 is ~59% of v1 arithmetic, not ~0.59 of latency by assumption. The extra parameters are small relative to full-frame maps. Some prior rough research estimates omit gates or use approximate widths; this table supersedes those estimates for these explicitly defined topologies.

At the historical v1 effective rate, arithmetic-equivalent time for PU48-5 = 11.81 ms; B48/32 RGB = 7.52 ms; native-YUV B48/32 = 7.08 ms; YPU4-64 = 5.45 ms. These are **not latency predictions**. The kernel implementation, operations that do not scale, alignment, memory behavior and smaller spatial tile work distribution can erase some advantage. They justify testing each, especially the surprisingly cheap quarter-grid branch.

### 3.3 Exact stem reformulation: don't materialize PixelUnshuffle

Define U_p(x)[q,c,a,b] = x[c,p·q_y+a,p·q_x+b], a,b∈[0,p). A 3×3 convolution on U_p has coefficients W[o,c,a,b,dy,dx]. Its output is the sum W·x[c,p(q_y+dy)+a,p(q_x+dx)+b]. Re-index weights into an effective 3p×3p kernel with stride p. For p=2, equivalent 6×6 stride-2, with padding 2 on both sides for even-sized input when using zero padding in the coarse conv. For p=4, 12×12 stride-4/padding 4. Exact for the specified padding/alignment; avoid blindly using a library's automatic SAME rule. In finite precision, operation ordering may differ; test parity.

Implement later as index arithmetic in the first low-resolution tile loader, not necessarily as a generic 6×6/12×12 CUDA convolution. Native decoded chroma is already spatially subsampled; color conversion and phase gathering can become part of the stem's data loading, with weights prepacked for the actual matrix tiles. A dense 3×3 after rearrangement and its equivalent strided kernel span the same mathematical family. Do not spend two full training runs testing these as learned architectural alternatives. Test implementation latency and border parity instead.

Alternative basis transforms (Haar, fixed DCT on p×p groups, any invertible constant mixing) followed immediately by dense linear stem are reparameterizations of the same family. If u'=Tu and first weight M, then M u'=MTu. No inference expressivity increase from a full-rank fixed transform alone. Potential differences: initialization, training conditioning, edge-oriented regularization and different subband bottlenecks. Keep Haar only as a training parameterization or when nonlinear/subband-specific processing changes the architecture. Fold the basis into the stem for deployment unless doing separate frequency paths. Learned raw stride-2 convolution with smaller receptive support (e.g. 2×2 or 4×4) is a genuinely different cheaper design; its projection may not preserve all useful raw pixels.

### 3.4 Native video domain: 6 samples, not 12 transformed RGB values

For p=2, the group can be [Y00,Y01,Y10,Y11,Cb,Cr] at LR half-grid. It is an information-preserving reassignment **for native 4:2:0 samples** with known chroma location, not for arbitrary RGB 4:4:4 artwork. For p=4, 16 Y + 4 Cb + 4 Cr = 24 samples. The stem can read the Y and UV pitches directly; eliminate intermediate RGB construction. Native output phases for p=2 and scale s:
- Y: (2s)² = 4s² channels, emitted on full-resolution output.
- Cb and Cr: s² each, emitted at half output spatial dimensions.
- Total 6s² vs 12s² for RGB 3×(2s)². At 2×, Y16 + U4 + V4 = 24. At 3×, 36+9+9=54. At 4×, 64+16+16=96.

If the final consumer is NV12/P010, direct planar prediction avoids predicting redundant RGB values at each output pixel and then discarding most chroma samples. This halves logical head channel count, not entire inference cost. At 2× B48/32 it saves ~13.44 GF including stem change. Alignment may pad 24 outputs to 32 on some MMA kernels; custom N-tail handling and fusing Y/UV stores may yield better effective packing. At 3× 54 may pad 64; compare split heads vs a unified 64-channel physical packing. Avoid treating padded zeros as learned parameters in the model format.

Train target YUV with controlled conversion matrix and correct chroma filter/siting from HR data. Keep full precision normalized luma/chroma loss and clamp only when appropriate. Range (limited/full), matrix (BT.601/709/2020), transfer (sRGB/gamma/PQ/HLG), primaries, bit depth, crop origin and siting are not interchangeable. Never infer HDR support solely from P010. Use explicit metadata, normalize to a canonical training domain or condition on metadata; preserve/output correct metadata. Matrix conversions are linear only within a specified color/transfer representation. Fix per-plane color-neutral bias initialization. For odd widths/heights, pad then crop and ensure correct chroma samples and display dimensions. A source may be 4:4:4/SW decode/RGB; preserve a genuine RGB/444 path or separately train adapters without silently subsampling a user image.

Compare all models after identical final RGB↔YUV and encoding where applicable, plus unencoded RGB/YCbCr fidelity, chroma edges (thin saturated linework), banding and phase error. V1 already emits 420 for video, so native YUV might perform better or worse than v1 at the same final video format; both possible. A direct 420-only model does not replace the 444 illustration model.

### 3.5 Other high-value topologies

**Quarter-grid (PU4)**: contraction p=4 packs 48 RGB or 24 native-YUV channels; C=64 with five blocks. Has very wide receptive support (140 LR pixels) and tiny body traffic. Quality risk is stronger phase specialization: a single 1px ink line can affect a particular phase only, and the head must reconstruct many phases (RGB 192 at 2×, 432 at 3×, 768 at 4×). Even a large parameter count is little weight memory relative to feature maps. Test phase-shift consistency, checkerboards, odd crops, and the cost of the unusually wide head. Protect local detail with a shallow full-resolution or half-grid branch only if needed. p=8 and above are deferred, not mathematically impossible; phase count, wide head, low spatial density, halo and optimization complexity grow. A cheap p=4 win would justify the p=8 probe, not before.

**H16/48**: full-grid 3×3 RGB→16, ReLU, PU2 giving 64 channels, 1×1 projection→48, same dense five-block half-grid body and direct head. LR RF 68 under this exact layout; cost similar to PU48. The pointwise projection prevents an extra high-width full-grid 3×3. Test whether richer local extraction before contraction improves lines without major time loss. A full-resolution 32ch multi-layer stage would consume much of the original v1 budget; defer if a shallow stem/skip solves it.

**P48/32**: split 48-channel tensor into active 32 and bypass 16, use two 3×3 convolutions on active channels, ReLU after each; concatenate logically with bypass; one 1×1 projection of all 48 produces r, then v1 gate and residual. No separate split/concat allocation in fused path. Dense pointwise mixing allows all channels to communicate across blocks. Cheap arithmetic, RF 50, more layer stages than a one-conv block, risk that spatial mixing capacity is too weak. Quantify actual memory on fused vs separate prototype, because bypass aliasing and repeated loads can dominate. FasterNet's partial-convolution results motivate this approach but are not evidence of SR quality or CUDA latency here [R6].

**Two-rate residual detail path**: low-grid backbone predicts mostly broad restoration/context; full-resolution path with only 8–16 channels (one or two 3×3 plus phase head) predicts line-local residuals. Use an additive output decomposition, single skip, and jointly train, preferably with frequency/edge auxiliary loss so paths do not become redundant. A full-grid 3→16 3×3 + 16→16 3×3 + 16→12 1×1 x2 residual costs 2N(432+2304+192) ≈12.14 GFLOP, before any interaction and fusion. This is a reasonable small insurance budget against phase artifacts, not a full second network. A full-res FP16 16ch feature map is 66.36 MB; fuse its two stages and output addition where practical. Test dual-rate as a first-class quality candidate; retain only if quality gains justify measured latency.

**Width/depth and activation search**: 16/24/32/48/64/96 widths, K in 16/24/32/48; depth 3–7 blocks. 24/40 not forbidden but may need tails; multiples of 16 are natural first choices for MMA. Don't test all Cartesian products. At identical direct arithmetic, compare depth vs width vs p. Test two spatial layers per block with extra blocks, pointwise bottlenecks, mixed dilation 1/2 for receptive field (watch gridding and tile halo), and a simple non-gated residual control. Keep parameter-free SPAN-style modulation as an ablation, not mandatory. A gate can improve optimization and local adaptivity; removal saves only C² out of ~27C² per dense block. Tanh approximation/change must be validated because it changes the learned function. No sigmoid or attention assumption without time/quality evidence.

**Reconstruction variants**: direct 3×3 phase head is the faithful control. 1×1 phase head after deep trunk trims spatial expansion by 2p and eliminates eight of nine head multiplications. For YB48/32 2× it saves 9.56 GF, just 4.4% total. Factorized 3×3 C→D, 1×1 D→O costs 9CD+DO rather than 9CO. Its break-even D < 9CO/(9C+O); low rank may hurt high-frequency fidelity. Use only if direct head actually matters or has alignment problems. A phase-basis (fixed orthogonal transform followed by coefficients) with full rank is equivalent linear algebra, not capacity gain. Low rank or structured analytic interpolation + learned subband residual is genuinely different and merits a test. Direct s× heads avoid the 720p double-2× cascade, which forces the expensive backbone to process 4× more pixels on the second pass. Do not introduce a high-resolution feature trunk, multi-pass learned scaling or arbitrary resize after reconstruction for exact native scales unless a controlled quality/latency result warrants it.

### 3.5a WSR-inspired quality candidates (added after original research)

Rift73 WSR (https://github.com/Rift73/WSR) uses a full-resolution wide residual trunk with quarter-resolution context modulation; larger presets include local halo retrieval. Its architecture is an inspiration, not evidence of superior quality or speed. No matched WSR weights/benchmarks were available in the earlier inspection. Recheck upstream before adopting code and preserve applicable MIT/Apache-2.0 notices.

- Invert the WSR allocation: quarter-grid or half-grid main restoration trunk, narrow full-resolution detail stream, context-conditioned gates. Compare RGB and native YUV. Test wider nonlinear expansion C→E→C (E>C), including two-convolution residual blocks, against the asymmetric bottleneck C→K→K→C. A wide nonlinear block is not the same as a foldable linear expansion.
- Conv3XC-style training parameterization: compose linear 1×1→3×3→1×1 plus skip into a deployed 3×3. Check boundary bias exactly (bias-free intermediate projections or explicit equivalent padding). Compare against existing RepConv and edge branches; no extra inference expressivity for the same folded operator, but potentially better optimization.
- Low-grid context conditioning, learned reconstruction base and narrow full-grid detail residuals are independent ablations. Avoid duplicate skips. Test localized attention where it fits the measured budget, particularly 3×/4×; otherwise consider it for a teacher.
- A 16-channel full-grid two-layer detail path costs roughly 12.14 GFLOP at 1080p for the specific 1×1-head example above, excluding interactions. A 3×3 head costs more. Measure activation traffic, phase consistency and actual quality.
- Explore larger p4 widths, wider inner expansion, additional blocks and mixed-resolution context. The cost table below describes small reference designs, not the maximum useful model capacity.

### 3.6 Scale behavior at constant 4K output

| Candidate | 2× 1080p input GF | 3× 720p GF | 4× 540p GF |
|---|---:|---:|---:|
| PU48-5 RGB | 361.30 | 172.52 | 106.45 |
| B48/32-5 RGB | 229.92 | 114.13 | 73.60 |
| YB48/32-5 | 216.48 | 102.19 | 62.18 |
| YB48/32-5, 1×1 head | 206.93 | 92.63 | 52.63 |
| PU4-64 RGB | 184.47 | 97.91 | 67.62 |
| YPU4-64 | 166.55 | 81.99 | 52.39 |
| YP48/32-5 | 132.88 | 65.03 | 41.28 |

Backbone area shrinks as 1/s² for a fixed 4K output; theoretical direct phase head arithmetic is constant for fixed C, kernel and color domain, because output channels grow as s². Actual output-channel tails, write layout and kernel scheduling differ. At larger s, the head accounts for a larger fraction of total compute, and the decoder/encoder can become the bottleneck. Use native scale input/output shapes rather than extrapolating 1080p→8K timing to regular 4K playback.

### 3.7 What to eliminate now (conditional exclusions)

- Explicit materialized PixelUnshuffle/PixelShuffle, when exactly index-equivalent fused access is supported and no other consumer needs the intermediate. Useful for reference graph only.
- An extra full-rank linear wavelet or color basis before an unconstrained dense stem, **as a separate inference op**; fold into the first kernel instead. Training parameterization remains open.
- Independently executing foldable linear RepConv branches at inference, and building a standalone C++ autograd framework just to remove Python. Existing v1 results establish the cost/benefit.
- Blanket explicit im2col for fixed tiny dense convs: writes a huge repeated patch matrix; e.g. C48 half-grid, 9× activation elements ~448 MB vs ~50 MB input, plus subsequent reads. Retain as correctness/reference or unusual GEMM fallback only.
- Serial bicubic/AI double-2× to handle exactly 3×/4× when a trained native scale head exists. Retain arbitrary ratio fallback as a product capability.
- Whole-frame global attention at these resolutions: dense spatial affinity is O(A²); even p=2 gives A=518,400 and A²≈269 billion entries (~537 GB FP16 before heads). This is not a viable real-time main trunk. Small window/low-rank/local/global-summary attention is different and can be revisited if CNNs fail.
- Full FFT convolution for repeated 3×3 by default; transform and intermediate complexity is unlikely worthwhile compared with Winograd/implicit GEMM. Consider only for demonstrably large kernels.
- Unstructured runtime sparsity on dense WMMA with masks/branches: skips no native matrix work unless special sparse scheduling pays off. Structured sparse Tensor Core route is distinct.
- Approximate frame sameness or silent selective quality reduction from flat-region detection as default. Any lossy path needs its own opt-in quality evaluation.
- Claiming a dominated quality/latency architecture solely from fewer parameters or FLOP estimates. Novel model quality cannot be derived from arithmetic; eliminate an architecture experimentally when its measured performance and quality are dominated with uncertainty considered.

## 4. Native kernel and scheduler plan

### 4.1 Requirements before optimizing

Treat the architecture's canonical operations, model graph, precision and border conventions as the specification. Build a high-precision PyTorch/CPU reference later. The optimized engine must compare against that mildly slow reference, not against another potentially wrong optimized path. For each optimization label it as:
- mathematical equivalence (layout/index/folding; same function over real arithmetic);
- finite-precision approximation (FP16 accumulation, approximate activation, Winograd ordering);
- changed model (QAT, sparsity, architecture, color domain);
- content-dependent exact redundancy removal.

Never silently mix these classes in throughput charts. Report the selected model format, precision, backend, cache hit rate, clamp behavior and full-frame sizes.

### 4.2 Matrix kernel co-design

**Implicit GEMM remains primary.** For 3×3 convolution, M is output spatial positions, N output channels, Kdim=9·Cin; combine spatial offsets and contiguous channels on the reduction dimension. Preserve channel-contiguous packed NHWC-like feature maps (or blocked C16), not repeated NCHW↔NHWC conversion. Compare packing with v1's existing layout rather than assuming it. Pad physical leading dimensions where useful; mask edges and distinguish physical padded dimensions from logical graph dimensions.

A useful initial design grid for SM86:
- tile M in {32,64,128} positions; N in {16,32,48,64} channels, K stage in {16,32,48}, MMA fragments aligned to actual instruction shapes;
- block threads {128,256}, warp layouts respecting output channel tile and spatial stencil locality; test 1–3 pipeline stages;
- asynchronous copies/staging on SM80+ with explicit alignment and correct wait groups; vectorized global reads and stores (8 FP16/16 bytes where legal);
- shared-memory layout swizzle or stride padding measured with Nsight; do not assume v1 stride 40 is optimal for 48/64;
- compare WMMA against lower-level mma.sync + ldmatrix, and a tuned library/CUTLASS or cuDNN reference for each primitive. A bespoke kernel must actually win or offer integration benefit.

NVIDIA documents SM86 limits of 48 resident warps, 64K 32-bit registers, 100 KiB shared memory/SM and up to 99 KiB per block [R1]. Use these to compute occupancy for each compiled tile. Example: 32 KiB/block allows at most 3 resident blocks from SMEM alone; 256 threads × 64 regs = 16,384 registers/block, allowing at most 4 from registers alone; 3×8 warps gives at most 24 resident warps (~50%) before additional constraints. This is feasible, but more occupancy is not automatically more throughput. Register spills, memory misses and tensor-pipe issue rate matter. Record actual ptxas register counts and local traffic.

C48→32 and C32→48 should not be implemented internally as C64 or dense C48→48 unless measured padding overhead is acceptable. K alignment: 9·48=432 and 9·32=288 are multiples of 16. Test C24 as logical width with grouped reduction/tail vs padding to 32. Quantify padding ratio and ensure no extra feature permutations. Fuse bias/ReLU in epilogue for first/second convolutions; final convolution epilogue should fuse gate/residual wherever actual occupancy remains good. For parameter-free gate, a direct elementwise epilogue may avoid the 1×1 projection altogether. For learned gate, test v1's last-conv+gate strategy against a separate small GEMM; projection consumes r across channels, so the necessary cross-channel synchronization/fragment exchange must be included. Data dependency prevents a purely pointwise gate implementation for a dense learned projection.

**Avoid indiscriminate mega fusion.** Prior v1 three-convolution fused experiment was 72.24 ms vs 23.19 ms optimized v2 WMMA variant. This is direct project evidence that more fusion is not always faster. Model halo and occupancy before attempting multi-layer fusion. For L 3×3 layers with a final square output tile T, the first input region has side T+2L and intermediate outputs shrink by 2 per layer. For L=3,T=16, convolution output areas 20²+18²+16² are 1.276× the useful three 16² maps, and input is 22×22. A FP16 48ch 22×22 input needs 46,464 bytes; a 32ch 20×20 intermediate 25,600 bytes; preserving 16×16×48 residual adds 24,576 bytes if separate, almost the entire SM86 shared-memory budget before scratch/weights. Registers and staging make it worse. The lower-grid candidate improves node footprint for full frames, not this per-tile footprint. Test two-layer fusion only where on-chip reuse really beats redundant halo work and occupancy loss. Do not design a 15-conv persistent tile with huge overlap.

**Alternative exact convolution algorithm:** F(2×2,3×3) Winograd costs 16 transformed products per 4 outputs vs 36 direct, a 2.25× reduction in per-channel-pair multiplication. F(4×4,3×3) has 36 vs 144 (4×) in ideal transform arithmetic. Input/output transforms, 16/36 transform components, layout, shared memory, rounding and weight transform storage offset that advantage [R3]. Test F(2,3) on C32/C48/C64 with weight transform prepacked and FP32 where needed, fuse tile transform and epilogue where possible. F(4,3) is second stage because numerical conditioning/border cost increases. No global materialization of all transformed tiles unless measured. Verify sharp lines, constant images, worst-case activations and long-run color drift; if not equivalent within tolerance, treat separately. Do not use Winograd with INT8 as first implementation because quantized transforms add conditioning risk.

**Grouped/separable choices:** partial spatial mixing is a candidate because it can keep dense matrix tiles. A fully depthwise-separable 3×3 + 1×1 has far fewer operations but low arithmetic intensity and additional layer traffic; test a small fused microbenchmark only if an actual depthwise+pointwise fused kernel can beat a bottlenecked dense kernel. Group convolution with groups 2 or 3 (channel sizes 16/32) plus periodic mixing may help, but channel isolation and additional relayouts are real. Factorized 1×3→3×1 with intervening nonlinearity is a different model; purely linear version is restricted low-rank 3×3 and is not an exact general replacement. Dilation increases support without more weights but makes access wider, may weaken diagonal/phase quality; don't prioritize over contraction.

### 4.3 Stem and head kernels

- Fuse source plane reads, normalization, phase ordering and stem loads. Prepack weights using logical channel mapping, compile specialized p=2/p=4 kernels. Avoid converting chroma to full resolution unless RGB path requires it. Ensure proper pitch, plane offsets, crop origin, chroma siting, odd dimensions and range.
- For native RGB path, RGB→420 conversion may be fused with output phase stores, but output chroma sampling must use agreed filtering. Preserve parity on tile boundaries. For native YUV heads, output direct per-plane codes, preserve precision until final round/clamp, and emit plane-specific phases without building 4K RGB.
- Fused head accumulates phase values in registers/shared memory, adds interpolated skip with correct coordinate alignment, converts to code values and writes coalesced Y and UV surfaces. Do not write full float RGB outputs to DRAM only to reread; at 4K an FP16 RGB frame alone is ~49.77 MB, NV12 ~12.44 MB and P010 ~24.88 MB (no pitch overhead).
- Compare unified, split Y/UV, 1×1, full 3×3 and factorized heads. Split may reduce wasted MMA tiles and permit different luma/chroma width; may also repeat reads. For an exact fixed 4K output, head writes a constant number of output samples irrespective of scale, but compute packing and encoder timing differ.
- Test partial tiles at every boundary; tile origin must respect p-phase alignment plus UV sampling alignment. Full-frame vs tiled parity on impulse/ramp/odd dimension tests is mandatory. Store shape-independent packed weights and dispatch a limited set of shape profiles; avoid compiling every input size.

### 4.4 Precision ladder, in order

1. Canonical FP32 logical weights/reference; folded FP16 deployment. FP32 accumulator baseline for every architecture. Compare FP16 accumulation for body layers, FP32 stem/head/gate, and choose per-layer mixed accumulation based on parity *and restoration quality*. V1 already showed acceptable FP16 body accuracy, but larger reduction K, depth or activation range can amplify error. Accumulate bias and color output in adequate precision; avoid unnecessary casts.
2. Optional weight-only compression for storage/weight cache (FP16 already <1 MiB for many candidates, so low priority for speed; weight-only quantization alone may not reduce Tensor Core arithmetic).
3. Native W8A8 INT8 on SM86. Per-output-channel symmetric weight scales, activation scale per tensor or suitable group compatible with accumulator factoring. For arbitrary per-input-channel scales, one integer accumulator cannot simply multiply by one global scale: require group sums or rescaling; account for this. Compare calibrated activation percentiles including chroma outliers, symmetric signed vs affine activation handling, INT32 accum then fused dequant/activation/requant. Keep sensitive stem, gate, head FP16 initially. Fold QAT must target the actually deployed folded kernel, not individual branches. Calibration uses train/validation only, stratified by degradation, scale, color/bit depth and dark/bright lines; use actual runtime quantization. Establish FP16 and INT8 kernel parity plus end-to-end preference. V1's reported INT8 TensorRT calibration parity of ~35.15 dB versus high FP16 parity is a caution against blind PTQ, not proof QAT fails.
4. 2:4 structured sparsity. Ampere sparse matrix instructions require a specific two-of-four reduction-axis mask and compressed metadata [R8]. Prune/QAT on the **folded** inference weight; independent pruning of dense and point branches does not guarantee their sum stays 2:4. Convolution masks follow physical K packing. Start with body only, compare dense FP16, sparse FP16, INT8 separately before mixing. Do not count theoretical 2× as end-to-end gain; metadata, padding, gate and output cost remain.
5. SM89/SM120 lower precision: keep canonical FP16 graph portable. Investigate actual legal FP8 MMA forms and scaling for model, device and toolkit; FP8/FP4 is not native SM86 execution. FP8 QAT if enabled, retain high precision sensitive layers and compare to INT8. Blackwell RTX SM120 is not B200 SM100; don't assume data-center instruction availability or that a generic Blackwell SDK example maps to GeForce. Hardware-dependent precision pack at export/load, no vendor-specific architecture semantics.

Suggested quantized variant gate: 95% paired CI for RGB PSNR loss not worse than 0.05 dB on validation; no meaningful chroma/line/temporal regression, no visible banding, no worst-subset failure, actual uncached speed improvement beyond measurement noise. A quantized mode with a deliberate larger quality tradeoff must be separately named and opt-in. The threshold is a proposed engineering tolerance, not a universal measure of human perception.

### 4.5 Exact redundancy removal, designed for anime

The engine has whole-frame exact caching. Treat uncached numbers as the architectural performance result and separately publish repeat-dependent gains. V1 fixture with zero exact adjacent duplicates was essentially no opportunity, so never extrapolate from intentionally repeating clips.

**Novel candidate: receptive-field-closed tile reuse.** For a deterministic stateless local net, output tiles can be reused if the corresponding entire input dependency neighborhood (all planes, all halo, same border and phase) is byte-identical. Let radius r in coarse-grid pixels be the count of stacked 3×3 layers. For PU48-5 r=17 (stem+15+head); RF 70 LR, effective phase-dependent extents bounded by p·r plus phase. An input changed at cell q can affect outputs up to 17 coarse cells away. Derive dirty-mask dilation per operator; use integral box sums or GPU stencil to mark tiles. For LR square tile 128 and conservative 34 LR halo each side, patch coverage = (128+68)²/128²≈2.34. Small tiles make this much worse. Instead of independent full-network tile recompute, consider overlapping macro-tile regions, or layer-wise dirty propagation with persistent intermediate cache if VRAM justifies it. Model per-frame cache storage before choosing latter: fifteen half-grid 48ch FP16 maps alone ~746 MB, plus gate and skip states; v1 maps ~1.99 GB. Cache all layers only if measured savings exceed memory/per-frame update overhead. Deeper PU4 has larger LR halo and coarser phase; exact caching is topology dependent.

- Compare raw bytes, not RGB rounded transformations. Hashes can shortlist candidate matches, then verify equality to avoid collisions. Include model hash, precision, padding, color metadata, scale, phase and configuration in cache key.
- Cross-position exact reuse possible only for translations compatible with p-phase and source chroma grid, and identical dependency neighborhoods. Border positions must match padding semantics. For p=4, even 2-pixel motion can alter phase. Prove mapping and test negative shifts; don't silently reuse approximate matches.
- If the entire receptive neighborhood is uniform (including Y/chroma), the output may be predicted once for a representative input value and phase, then copied to identical interior regions. Biases/learned phases can make a constant LR patch nonconstant at HR, so copying a single scalar is not generally equivalent. Precompute actual output phase pattern, validate equality. Compression and grain often prevent exact uniformity, which limits coverage.
- Exact detector threshold: if detector costs d ms per frame and fraction f of neural work can be avoided, reuse only if d + reuse/compaction cost < saved inference time. For whole-frame cache with T_neural=10ms, t_reuse=0.2ms, detector 0.3ms pays only above ~3.1% hit rate. Measure detector separately, including host waits; avoid per-frame CPU .item synchronization. Device-side flags and event-driven dirty-tile scheduling need actual tests.
- Adaptive approximate inference (motion-estimated feature reuse, skip flat regions, variable compute) only as explicit separate research mode with flicker/visual acceptance, not falsely labeled exact. Avoid if quality baseline is already excellent and gains are content dependent.

### 4.6 End-to-end video plumbing

Decode and encode engines are hardware blocks, but memory and scheduling are shared [R9,R10]. Once neural inference reaches 10 ms or less, report stage latencies and throughput; encoder speed/codec, bitrate control, resolution limits and hardware sessions may dominate. Use CUDA events and surface lifetime tracking, never overwrite a decoded or encoded buffer while a consumer holds it. Keep 2–4 buffer rings initially; sweep queue depth for throughput versus startup latency. Bound prefetch, handle backpressure and cancellation. Avoid per-frame device/host sync unless necessarily reading a result. CUDA Graphs for static dimensions, distinct graph instances or correct parameter/address updates per buffer slot; don't capture mutable unsafe host callbacks.

- Offline: native 2×/3×/4× path plus final GPU resize only for nonnative target ratios. Preserve metadata, audio, subtitles, chapters, attachments and accurate PTS, including VFR and fractional FPS. Refuse impossible mux combinations or choose appropriate containers. Identical HEVC settings for v1/v2 FPS comparisons (include the actual daily-driver CQ setting and a separate streaming low-latency preset).
- Streaming: bounded buffer, cancellation/seeking, accurate timestamps, explicit format negotiation, no fallback to permanently storing 4K, time-to-first-segment and rebuffer rates. Current HTTP worker is a foundation, not a complete Jellyfin plugin. Handle startup engine weight loading and cached device kernels, concurrent sessions and GPU contention through backpressure. Authentication and local service exposure need explicit configuration. Performance claims must include full pipe and network/client tests when discussing Jellyfin.
- Long episodes with P010 and software decode fallback. Test 23.976, 25, 29.97, 30, 50 and 59.94 FPS, variable PTS, scene cuts, odd input dims, subtitles/attachments, chapters, SAR/rotation, limited/full range, BT.601/709/2020 where actually supported. HDR needs separate transfer-function-aware validation and may require a model not trained on SDR-only targets.
- When v2 is fully verified, retain v1 and legacy backends as selectable fallbacks in upscale-4k. Do not replace current daily driver during research.

## 5. Training architecture, not just inference architecture

The goal is useful quality gained per GPU-hour, not maximum crops/s in isolation. Keep existing Python/PyTorch orchestration, native CUDA training kernels and portable checkpoints. V1 native training path achieved ~1,900/s while a full rewrite offered no dispatch gain. Changing widths/phase factors necessitates new native kernels or generic fallback; do not expect v1 C32 fused code to automatically handle other C/K.

### 5.1 Differentiable folding and edge branches

For each compatible 3×3 deployed kernel, define W_eff = W_3 + pad(W_1) + I + W_edge. For unequal width, I=0 or a defined projection. If the training loss differentiates through W_eff, gradient G=dL/dW_eff propagates to W_3 directly, to center W_1 through center slice, and to edge coefficients through their fixed linear basis inner products. Clear distinction: training a standalone W_eff with one optimizer is not generally equivalent to independently optimizing the branch variables, because update geometry changes even if the forward matches.

Try:
- V1 existing RepConv as control.
- Edge branch dense channel projection followed by fixed Sobel x/y, diagonal and Laplacian depthwise basis with learnable coefficients; compose into 3×3. Use a bias-free first projection or padding-aware composition; a sequential biased 1×1 then zero-padded 3×3 can produce boundary bias that cannot be represented by one spatially uniform final bias without special handling.
- Factorized linear train-time W channels using low-rank factors or LoRA, exactly fold where spatial support ≤3×3. No extra inference layers. Controls with matched parameter budget and same training schedule.
- Reparameterized phase stem: a fixed Haar basis can alter optimization conditioning when trained as latent weights and mathematically fold into deployed stem. Do not claim network expressivity gain solely from basis change.
- Correct zero-residual initialization, gradient parity in FP32, compare folded/unfolded both forwards and gradients including boundary impulse, asymmetric widths, odd dimensions. ReLU masks are nondifferentiable exactly at zero; compare using known nonsingular inputs plus test expected subgradient convention.

ECBSR is direct evidence of foldable edge branches for SR [R4], not evidence that these exact branches improve AniRes. Test against V1-R on identical crops/optimizer. If the deployment topology is unchanged and visual quality improves, this is especially high-value.

### 5.2 Training kernel plan

Use existing highly optimized SM86 path as reference and generic PyTorch correctness backend. Build templates for relevant C_in/C_out, stride/p and scale heads with benchmark-driven fallback. Primary areas:
- Forward/backprop: FP16/BF16 inputs with FP32 accumulators, channel-packed activations, fuse bias/ReLU and bitset masks, implement dgrad with transposed weight packing, wgrad reduction across shifts. Avoid separate intermediate feature copies; choose split-K only if occupancy and atomic/reduction overhead favor it. Save or recompute activations based on actual bandwidth/compute, not VRAM filling. Lower-grid backbones may permit larger LR crops at same memory.
- Backward gate/elementwise: fuse residual and modulation, reduce parameter gradients in blocks, avoid excessive FP32 atomics. Derive reference Jacobian: if y=(x+r)·(1+g(r)), then dy direct contributions to x and r are dy·(1+g); gate branch receives dy·(x+r). For g=0.5 tanh(Wr+b), chain through 0.5(1-tanh²) and W. Account for residual path back to x separately.
- Phase stem/head: inverse indexing or scatter geometry with exact gradients; avoid autograd producing a materialized PixelUnshuffle tensor solely for layout. Polyphase stem backward must sum all contributions with correct padding and p-phase; gradient parity and finite differences mandatory. Direct YUV heads simplify output element count, but weighted luma/chroma loss and distinct resolution require explicit normalization.
- Fused fidelity/edge/frequency/chroma losses can become the bottleneck especially s=4 with many HR target pixels; compute reductions in FP32 and compare to reference. Use stable epsilon; do not drop terms to make speed look better. Avoid repeated layout conversion, interleaved full RGB copies on GPU if training in planes.
- Graph replay: preallocated fixed-shape batch buffers, pinned uint8 uploads, copy stream events, on-GPU normalization, graph-capturable optimizer, LR tensors and overflow control. Keep FP32 weights/master optimizer and EMA as appropriate. BF16 is the safe live baseline; FP16 graph-compatible loss scaling with device-side nonfinite detection and skipped updates is an experiment, not permission to remove scaling blindly. Preserve optimizer/scheduler/EMA and deterministic resume semantics; validate from both directions with the reference backend.
- Profile for actual throughput and GPU power. Benchmark multiple batch sizes 16/32/64/96/128, LR crops 96/128/160/192 as dataset/VRAM permit. Report examples/sec, LR pixels/sec, HR target pixels/sec, and quality per hour; large batch changes the number of optimizer updates per sample and may need LR/regularization retuning. Do not equate step/s at different batch sizes/crop sizes.

### 5.3 Crop and receptive field mismatch (urgent design issue)

V1 RF 35 means a conservative 17 LR-pixel border. PU2 B5 RF side 70 means up to 35 LR pixels of support per side depending on phase; PU4 B5 RF 140 implies up to 71. The existing hardcoded 17*s eval crop would be wrong. Derive asymmetric exact phase-aware border or conservatively use common maximum margin when comparing architectures. On a 96 LR crop, PU2 leaves ~26–28 LR pixels of fully contextual interior; PU4 could leave none. It is not fair or useful to train the latter exclusively on small patches then evaluate its larger field.

Plan:
- Train with random positions/phases, valid contexts, using core+halo or larger whole patches in stages. For fully contextual 64×64 LR core with a conservative radius 35, need at least 134×134 LR input; for radius 71, need at least 206×206, rounded up for alignment. Ensure p and codec alignment. Loss mask should reflect evaluation boundary rules, but train on legitimate frame edges as their own cases so real padding is learned/tested.
- Compare 96/128/160/192 (and 224/256 for PU4 if needed), progressively increase. At fixed batch, 128 is 1.78× the LR area of 96; crop throughput declines even if pixel throughput is good. Keep matched LR pixel exposure, update count and crop difficulty in experiment logs. For s=4, 192 LR requires 768×768 HR target; check source eligibility and VRAM.
- Use a common central region across v1/v2 full-frame evaluation and separately report full-frame borders/seams. Derive receptive field from model graph, never a manually copied constant. With too-small validation patch, use larger cached or on-the-fly materialized frames, not removing differences by invalid cropping.
- Phase augmentation: random LR crop origin over all p×p phases, translations, 90° rotations/reflections with correct plane/siting transform. Pair LR↔HR with exact s alignment. Test translation perturbation s·dx, s·dy in output; use common overlapping central crop. Consider a training-only phase-consistency loss comparing predictions of shifted input after alignment on an identical valid region. For YUV, shift by a full chroma sample where appropriate and handle odd luma shifts with valid chroma resampling; don't misinterpret a physically different chroma-sited input as exact equivariance failure.
- Initial trained model cannot be expected to be exactly equivariant under 1-pixel shifts after PU. Penalizing phase artifacts is a quality decision, not a guarantee of linearity. Evaluate tiled and full-frame parity separately from translation equivariance.

### 5.4 Optimize data as part of training throughput

Current reported CPU loader ~2,132–2,417 crops/s vs GPU ~1,900; GPU degradation prototype ~9,491 crops/s at B128 does not imply 9,491 training crops/s. Moving preprocessing onto the same saturated GPU may reduce throughput. Compare actual end-to-end overlap after v2 architecture/teacher selection.

Keep real codec degradation as quality reference. Batched intra-only codec is not necessarily identical to independently encoding each image; tiled mega-frame context, keyframe quantization/rate control, filters, tile boundaries and chroma alignment can change results even with the same encoder. Validate statistically and with individual vs grouped crop comparisons; prevent unrelated image content influencing another crop's label in unintended ways. Real interframe degrade for temporal clips should preserve sequence semantics rather than treating independent samples as temporally related.

- Profile decode, resize, blur, codec, color conversion, source sampling, worker IPC, transfer, GPU compute separately. Separate CPU data workers by P/E core affinity only if benchmarked. Cache decoded sources with a bounded memory budget; optimize SIMD native decode/crop and batch codecs where actual bottleneck. Use bounded queues, pinned slots and worker cleanup (v1 had orphaned workers).
- High crops_per_image amortizes decode but can correlate batch samples; sample-shuffle across sources and titles, measure effective diversity and convergence at matched crops. Keep artist/title-disjoint splits and hashes; don't invent a new dataset crawl without demonstrated coverage gap. Increase eligible source resolution for large patches or make variable crop policy explicit.
- Compare GPU-resident transforms only if loader limits sustained training, especially SM120 on weaker rental host CPU. Keep software codec path or validated equivalent, possibly hybrid real codec CPU + GPU resize/noise. Performance and degradation distribution must both match target. No approximate NVENC substitution without quality experiments.
- Data provenance: existing curated illustration/video inventories, track source, license/rights and train/validation/test assignment, avoid distributing protected source frames or entire corpora with model releases. Review permissions for model/weights, dependencies and examples independently; a public URL for a dataset is not a blanket license.

### 5.5 Multi-scale training design

One shared trained backbone with native heads can be shipped as a single logical model, but quality may trade off with scale specialization. Scale changes degradation distribution, and 4× has fewer observable details than 2×. Compare:
A. Independent p/C/K architecture and weights per scale; initialize appropriate layers from trained 2× if shapes match. Transfer not possible naïvely from v1 full-grid C32 to different v2 topology; distillation and teacher supervision more principled. Head outputs differ by s, initialize from aligned interpolation residual.
B. Shared v2 trunk + scale-specific phase heads, sample a single scale per homogeneous batch/graph for regular execution. Short head-only warmup, then joint fine-tune; sample scale by equal seen LR pixels or explicit balanced per-scale batches; normalize losses by target pixel count and channel/plane. Log per-scale gradient conflict (cosine), quality, and exposure. Use separate graph per shape, avoid mixed-shape batches.
C. Shared trunk + cheap scale-specific adapter/gate or partial blocks; fold linear adapters into the selected exported trunk where possible. A scale-specific affine modulation may be absorbed into adjacent conv at inference if no intervening nonlinearities/preactivation makes equivalence invalid; otherwise measure overhead. Provides middle ground.
D. Joint multi-scale pretraining followed by independent scale-specific fine-tuning, including expanded scale-specific residual branches where latency allows. Compare against independent training and fully shared trunks. Export specialized graphs without inactive branches.
E. For differing RGB/420 interface use separate stems/heads with a common trunk only if joint domain training does not cause quality regressions. Independent variants acceptable. Do not force one file if it loses quality.

Compare matched total GPU hours and seen samples per scale; a shared training job sees fewer samples per scale at the same total steps. Model storage is negligible (<few MB), so shared trunk is valuable for learning/maintenance, not mandatory for release. Export selected graph as a native scale specialization without inactive branches. Evaluate separately on correct s degradation and actual native target sizes; 2× result cannot establish 3× or 4× quality.

## 6. Training-only quality improvements: zero deployed operations

These are hypotheses to test separately from topology. Use V1-R or best v2 topology as fixed reference and introduce one change at a time; don't bundle six quality changes and attribute all gains to a single paper.

### 6.1 Teacher strategy

A larger teacher trained for anime restoration can provide cleaner line/textural cues without adding deployed student cost. Start two teachers rather than one enormous model:
- teacher M: deeper 64–96ch multi-scale CNN with high-resolution detail path and large receptive field; straightforward to train locally.
- teacher H: larger quality-oriented CNN/attention hybrid or clip-aware teacher, only if it yields substantial held-out quality gain. Evaluate existing APISR or strong public teachers for suitability and license/usage conditions before any dependency; do not assume their stylized output is true GT.

Train on the same permitted train sources and degradation distribution with true HR supervisions. Distill using output residual/Charbonnier, edge/frequency, optional normalized feature affinity from aligned intermediate maps. Use small training-only projections when channels differ; no feature adapters in deployed network. Spatial affinity can be quadratic if implemented naively; use local neighborhoods/sampled positions, stop-gradient teacher, blocked computation. DSCLoRA demonstrates training-only distillation gains in generic efficient SR, including a nontrivial teacher/student capacity relationship [R5]. This does not guarantee anime-specific quality gain.

Teacher reliability: retain real HR ground truth as primary target. Gate teacher targets with confidence/errors, don't force the student to reproduce hallucinations. For cached teacher supervision, cache **paired LR realization + teacher output + degradation seed**, not teacher output from a different LR draw. An endless randomized degradation pipeline cannot reuse arbitrary teacher output exactly. CPU/disk cache a limited shard or compute teacher in a separate offline process; verify resource tradeoffs. A clip-aware teacher can teach stability to a single-frame student, but missing LR information cannot be reliably recovered on every arbitrary frame. If student capacity prevents retention, compare different teachers and losses, not unlimited weight.

### 6.2 Anime-specific loss design

Baseline preserve v1 fidelity objective (pixel Charbonnier + edge + frequency + flat term), recalculate mask logic and normalization for native planes. Add per-region objectives as ablations. Starting conceptual loss:
- robust RGB or native YUV reconstruction; separate luma and chroma terms, per-plane mean normalized so chroma is not implicitly underweighted by 4× fewer pixels;
- signed gradient residual on edges (horizontal, vertical, diagonal); Laplacian/multi-scale downsample residual or frequency-band loss. Avoid arbitrary edge oversharpening.
- flat mask from target low local gradient/variance; supervise difference of prediction gradients vs target gradients rather than force all flat/mild gradients to zero. Include true color ramps, gradients and noise intentionally present in source. Use thresholds in normalized units and per-plane. Penalize ringing/overshoot around line boundaries; evaluate banding separately.
- anime and photo feature perceptual supervision (APISR motivates balanced features [R2]); small weights after fidelity convergence, test feature domain bias and whether it creates false line/texture. DISTS/LPIPS as secondary perceptual measures, not absolute anime preference.
- distillation residual, edge/frequency affinity terms, optionally low-rank training reparameterization.
- temporal objective below.

Normalize actual gradient magnitudes (measure per-term gradient RMS) when choosing loss weights rather than copying arbitrary coefficients. Sweep low, medium and zero each and compare matched compute. Begin pixel/edge-heavy; schedule perceptual and temporal terms only if significant quality effects. A small fidelity loss may be acceptable for clearly preferred visual outputs, but release as separately labeled perceptual variant if material. No GAN default: adversarial loss can favor visually plausible but unfaithful detail and introduce flicker; consider only for a documented optional mode after teacher/feature loss experiments. Retain the fidelity model.

### 6.3 Temporal stability without runtime recurrence

The cheap and robust initial strategy is train on sequences, deploy per-frame network. For pairs t,t+1, compute motion-compensated *error* residual:
e_t = pred_t − HR_t;
L_temp = mean(M_conf·|e_{t+1} − warp(e_t,F)|).
Equivalent to matching pred motion differences to real target motion differences in trusted correspondence. Compare identity/static-mask v1 style, optical flow on HR or both, and teacher-target temporal signals. Penalizing raw pred_t − warp(pred_prev) alone can incorrectly erase real changes; target residual design is preferable when HR available. Mask occlusions, scene cuts, noncorresponding areas, worn analog noise and low flow confidence; align chroma resolution. Add synthetic translations and anime hold/repeated-cel sequences. Use optional recurrent/temporal teacher only in training. Inference remains stateless and seek-friendly.

Many anime frames contain repeated cels, but camera pans, backgrounds, particles, grain and codecs differ. A single-frame student cannot invent true missing temporal details; training-only temporal consistency can reduce flicker, not provide additional observed information. If carefully evaluated and still inferior to a temporal model on hard motion, design optional cheap two-frame history (e.g. low-grid residual context) as a separate model mode, with resets, seek/state management and cache semantics; not default until its added throughput and temporal gains are measured.

### 6.4 Degradation realism and data coverage

Use existing artist-disjoint illustration inventory and the v1 anime sequence corpus. Re-audit duplicates/near-duplicates and split isolation if adding new content. Add controlled train distribution arms, based on actual target media:
- clean digital downsampling with mild blur/AA, varying resize kernels and chroma siting;
- bitrate/compression artifacts (intra and predictive codec clips, 420/444, re-encode chains, real x264/x265/AV1), texture loss, ringing/mosquito noise;
- old-master soft focus, hand-drawn line blur, grain/analog noise, mild blocking/ringing, color bleed and BT.601;
- flat fills, CG gradients, banding, typography and fine diagonals; avoid training out intentional grain or art style indiscriminately;
- real-world unpaired media for visual testing, not paired PSNR without genuine HR; label synthetic ground truth and actual mastered source clearly.

Avoid using screen-captured/upscaled/compressed supposed HR as clean reference when it carries artifacts. APISR's source selection and line/color emphasis are relevant [R2]; use original licensed logic, not copy an incompatible repo. Track distribution by degradation seed, codec/quality, color domain, title/artist, crop phase and scale. Freeze validation distribution first; compare improvement per arm rather than harder random degradation always being good. Quality of source and coverage can yield more than adding model parameter count.

## 7. Experiment tournament and decision rules

Every later experiment needs an ID, hypothesis, frozen reference, expected cost, correctness gates, hardware measurement and decision record. Do not start a full training run just because random-weight inference is fast; do not reject potentially high-quality candidates just because their unoptimized prototype is slow.

### Phase 0: baseline and paper analysis

- Confirm exact latest v1 code, scale exports, benchmark manifests; pin v1 before creating branches. Reproduce v1 kernel-by-kernel and end-to-end results with actual current encoder config and no cache. No modifying v1.
- Measure GPU actual clock/power/memory bandwidth and microbenchmark existing C32 forward/backward. Establish noise distribution (multiple runs) and hardware specifics. Audit v1's benchmark/corpus scripts, release titles and model-selection split.
- Draw graph layer-by-layer, declare tensor domain, shape, padding, output lattice, phase order, receptive field, per-layer operations/bytes, physical packing, exact model-format semantics.
- Lock an experiment ledger and preregister decision metrics. Begin empirical work when authorized by the user.

### Phase 1: minimal later feasibility prototypes (no long training yet)

When implementation is approved, create portable high-precision reference graphs and native runtime skeleton. Unit test phase mapping, direct YUV output, logical shape/padding, derivatives and skip alignment. Use random and representative real activations; random-weight latency alone may hide quantization outliers or data-dependent caches.

| Primitive | Shapes/configs | Immediate decision |
|---|---|---|
| 3×3 | C32→32, 48→48, 48→32, 32→48, 64→32, 32→64, 64→64, 96→96; C24 where sensible | Packed tile selection and actual throughput |
| Stem | RGB native fused gather p=2,4; YUV6/24; shallow full-grid16 | Verify parity, bandwidth, alignment |
| Head | RGB 48,108,192 and p4 192,432,768 out; YUV24,54,96 and p4 96,216,384; 1×1 vs 3×3 | Compare tails, split Y/UV, direct surface writes |
| Block end | learned gate, no gate, parameter-free, FP32/FP16 accumulation | Compute/traffic and correctness |
| Winograd | F(2,3) on C32/48/64 vs implicit GEMM | Keep only if clear latency/parity gain |
| Partial bottleneck | P48/32 actual fused, B48/32 | Test spatial mixing cost vs extra traffic |
| Training primitives | fwd, dgrad, wgrad, gate bwd at batch/crop shapes | Generic fallback vs native reuse |

Use actual A=518,400 (p2) or 129,600 (p4) for 1080p. Measure each across tile/warp/stage sweep; cap exhaustive autotune based on measured improvements. Candidate with plausible theoretical advantage but slow current primitive may receive focused kernel redesign, not be discarded prematurely. Conversely, if hardware limits mean only implausible throughput could meet budget, defer that candidate unless quality justifies slower mode.

Outcome: calibrated per-layer table (neural median/p95, DRAM bytes, achieved TC utilization, occupancy, graph overhead) and estimated graph latency with uncertainty. When full native graph exists, its measured latency supersedes summed estimates.

### Phase 2: topology screen

Use fixed initialization seeds, same degradation distribution and train split. Keep V1-R as a fresh/same-budget control, not a fully trained 200k reference against a barely trained new topology. Existing fully trained v1 is eventual release bar. Test coarse subset then refine around the Pareto frontier.

| ID | Architecture | Question / reason |
|---|---|---|
| R0 | V1-R 32/5, RGB | Training noise floor and fair control |
| A1 | PU32-5 RGB | Simple speed-biased phase baseline |
| A2 | PU48-5 RGB | Dense capacity control; conventional candidate |
| A3 | B48/32-5 RGB | Best initial balanced bottleneck |
| A4 | B48/24-5 RGB or PU24-5 | Lower arithmetic edge; choose based on measured primitive |
| A5 | B64/32-5 RGB | Test wide residual stream without fully wide inner layers |
| A6 | PU64-4 RGB | Quality-focused regular conv control |
| A7 | H16/48-5 RGB | Do full-resolution local features prevent phase artifacts? |
| A8 | PU4-64 RGB | More capacity & context at much lower activation cost |
| A9 | P48/32-5 RGB | Partial spatial mixing plus pointwise, latency conditional |
| A10 | YB48/32-5 | Native video domain vs same RGB topology |
| A11 | YPU4-64 | Combine cheap high-capacity quarter-grid and direct planes |

First-pass ~5k–8k updates at B32 (160–256k examples) to debug/identify gross failure; meaningful screen at ~20–30k updates (640–960k examples), with matched larger core/halo and actual LR pixel exposure. Earlier report suggested a ~100k-crop stage after 20–30k steps; that is fewer examples than the initial screen at B32 and should not be misread as expansion. Escalate surviving models to ~50k–100k updates, then full 200k or convergence rather than an arbitrary exact schedule. Align examples, pixel exposure, optimizer steps and compute budget in logs, not all can be identical if crop size differs. Use explicit matched-quality and matched-GPU-hour comparisons. Use 2× as a useful initial control, but screen quality-biased 3×/4× variants early because their larger latency headroom can change the ranking. Do not eliminate a topology at 2× solely for latency if it is feasible at higher scales.

At v1 benchmark 1,900 c/s, B32×20k takes ~337 seconds (~5.6 min) excluding validation if maintained; B32×200k ~56.1 min. These are arithmetic illustrations for v1 crop96, not v2 timing estimates. Larger crop, new backend, multi-frame batches and teacher change cost. Run small seeds first, two or three seeds for close candidates, and allocate full training to 2–3 nondominated finalists. Estimate actual time for each based on throughput of its first run.

Selection criteria:
- eliminate correctness failures, phase artifacts, unstable training or hard quality regressions after diagnostics;
- if A is measurably slower and worse on every relevant quality metric than B at matched training exposure, A is dominated within uncertainty and can stop;
- if A has worse PSNR but better perceptual/line stability and different latency, retain until visual testing clarifies. A Pareto front is multi-objective, not arbitrary weighted score;
- if speed result depends on a single optimized kernel not yet available for another architecture, annotate implementation status rather than declaring architecture inferiority;
- if early learning curves overlap or cross, extend candidate rather than extrapolating linear growth.

### Phase 3: targeted architecture ablations

On top 2–3 candidates only:
1. Gate learned vs parameter-free vs no gate; FP16/FP32 accumulation independently.
2. Head full 3×3 vs 1×1 vs factorized at native scales; output color domain.
3. Width/depth trade: PU48-4 vs PU48-5; B48/32-5 vs B48/32-6; PU32-7 vs B48/32-5 (~226 vs229.9 GF); B48/24 vs PU32 same cost; YPU4-96 and wider/deeper variants if quarter-grid quality and measured latency justify them.
4. Phase shift augmentation vs phase consistency loss; shallow full-res detail branch if needed; evaluate odd sizes and fine saturated lines.
5. Native YUV: compare same topology, exact final format, color-aware losses, 444 path; don't use YUV savings to hide quality loss.
6. Only after topology selection, compare INT8 and sparsity with actual folding/QAT. No need to search all precision formats × all architectures.
7. Test exact frame/tile cache separately after a fast uncached engine exists.

### Phase 4: quality tournament

Apply training upgrades independently to baseline finalist and v1-R:
- E: richer edge reparameterization, then fold, verify no new deployed params/op;
- D: medium teacher output distill, add affinity/frequency if wins; strong teacher only if medium plateaus;
- F: region-aware gradient/chroma/flat loss, then staged perceptual fine-tuning;
- T: sequence/flow-compensated residual consistency;
- G: revised realistic degradation distribution;
- combine best factors, compare interactions (E+D, D+F, F+T, G+T) instead of assuming additive gains.

At least one full run of the best pure fidelity and best perceived-quality recipe; optional distinct perceptual mode only if both are valuable. Verify improvements on independent hard test content. Record training hours and teacher cost; improvement from architecture vs recipe matters for portability.

### Phase 5: higher scales, precision, native runtime and release candidates

- Train 3× and 4× independently or jointly via §5.5 based on measured transfer. Compare shared trunk and independent specialization at matched per-scale exposure.
- Extend all engine parity, phase, crop and color tests to supported scale/bit-depth/format combinations. Export canonical FP32 safetensors and native FP16 .asr, matching the v1 distribution convention unless a justified change is needed. Retain independent v1 weights.
- Benchmark final trained weights (not random heads) with actual repeated and nonrepeated fixtures, include full episodes. Precision and cache variants distinguished in model cards.
- Test on each RTX family with actual hardware (or clearly mark build-only compatibility), choose low-VRAM tiling profiles and fallbacks.
- Run blinded visual and statistical evaluation, then finalize release. No external publication in this planning stage.

### Experiment ledger schema

Each run record should retain: experiment ID + parent; graph/version; code hash; dataset and split hashes; degradation arm/seed; scale p,C,K,B, activations, head type, RF/halo; precision/weight packing; initialization hash; trainer/backend and config; actual samples/seen LR+HR pixels/steps; wall time and GPU-hours; CPU workers; training throughput, loss curves, validation curves, exact checkpoint; engine median/p95/p99, uncached E2E, cache hits, VRAM and workspace, power/clocks/temperature; test subset metrics and bootstrap CIs; visual review result; reason for promotion/rejection; uncertainty and follow-up. Persist raw measurements, not merely best-number summaries.

## 8. Evaluation: prevent a fast but visually worse v2

The v1 white-patch issue showed how easy it is to inflate average dB. Keep a small deterministic quick curve for monitoring, but robustly select on extended validation and reserve test data for the final release. If validation or precision definition changes, version it and re-evaluate retained reference checkpoints; never splice scores into one learning curve.

Historical suite: 65 sequences/195 matched frames and 708 textured patches (from Neon reports). Retain as regression data, include original flat patches in separate analysis. Create new sealed final test with multiple independent titles in each category: modern digital anime, old mastered/analog, detailed CG/background-heavy, text/illustrations/manga, heavy compression/low-res; separate HR-source provenance and domain. Start with 3–5 independent titles per video category if lawful data exists, multiple scenes per title, several consecutive frames/clips; sample more if interval estimates wide. Do not treat 100 highly correlated frames from one shot as 100 independent observations. Chosen train/validation titles/artists cannot appear in final test. Dedup near-identical scenes and artworks across splits, log provenance. Existing Edgerunners test becomes a historical test rather than indefinite architecture-selection set.

Freeze paired LR synthesis recipes and color pipeline, multiple arms and scales; keep real unpaired encoded media for blinded visual preferences, not PSNR without HR truth. Include difficult art examples selected by objective rules, not cherry-picked only after seeing model results. Compute PSNR both scene means and pooled MSE-derived values with documented color/range/border; handle perfect flat cases separately (report number exactly reconstructed and absolute error), don't average artificial 120 dB sentinels. Stratify textured/flat, title, degradation, color/bit depth, phase and scale. Bootstrap by paired scenes or titles (cluster dependence), confidence intervals for differences vs v1 and baselines; report worst subgroup and failure examples. Use broad final test once choices are locked, not adjust model on it. If test fails, treat new experiments as iteration and create another sealed test if claiming fresh independent performance.

| Domain | Required |
|---|---|
| Fidelity | RGB and Y PSNR, SSIM, pooled MSE/MAE, explicit common crop/border |
| Lines | edge-gradient MAE in true edge masks, orientation-specific line crossings, ringing overshoot, line width/thin line survival, text legibility |
| Flat & color | flat-region gradient error, true gradient ramps, banding, chroma MAE, saturated edges/chroma offset, color consistency across frames; evaluate exact flat error without PSNR artifacts |
| Perceptual | LPIPS and DISTS (secondary metrics; not anime-calibrated human ground truth) |
| Temporal | static-region residual error, flow-compensated error with occlusion mask, scene-cut behavior, frame-to-frame line/jitter measures and actual playback |
| Phase | phase-specific residual error for all p² offset choices, shifted-input output consistency on aligned common area, checkerboards, impulse/diagonal/odd-dimension test |
| Numerical | FP32/FP16/INT8 model-reference parity (max/mean abs diff, relative diff, NaN/Inf, per-plane), full vs tiled, odd sizes, boundary padding, export and checkpoint correctness |
| Real pipeline | decoded output resolution, codec, color tags, stream metadata, PTS, frame count, audio sync and subtitle preservation |

Run randomized blind A/B against v1, bicubic, RealESR-AnimeVideo-v3, Real-CUGAN, APISR and newer deployable efficient models (SPAN and current entries) on matched inputs. Use correct checkpoint/task domain and report if a baseline is bicubic-only/nonblind versus trained for realistic degradation. Don't compare runtime with inconsistent tiling/precision/codec settings and present it as purely model speed. Reproduce fast viable backend for each if possible, otherwise explicitly report "stock runtime" and "our runtime" rather than claiming hardware-neutral superiority. Evaluate native-scale support individually.

At least two independent reviewers plus user if feasible, blinded side-by-side left/right randomized, score line fidelity, artifact removal, color stability, natural sharpness, flat fill cleanliness and temporal flicker separately; include ties and negative examples. For personal acceptance, user playback on their TV/monitor is crucial, but don't infer general preference from one reviewer. Do not release unlicensed anime clips as examples; use permitted material and document provenance.

### Proposed promotion thresholds (to be agreed when implementation begins)

- Matched v1 benchmark: sustained uncached ≥60 FPS on 3060 Ti for all three native 4K workloads; speed beyond that is secondary to quality; p95/p99 latency no severe spikes. For true streaming, test fixed real-time pacing and buffer underruns; ≥24 FPS average alone is insufficient if scene spikes exhaust buffer.
- Quality: paired extended-validation 95% CI lower bound of RGB PSNR difference ≥ −0.10 dB and no severe individual title/subgroup degradation. Prefer actual improvements, e.g. +0.2 dB or meaningful line/perceptual gains; exact numbers are proposed thresholds, not universal human perceptual values.
- No consistent regression in chroma, flat, edge, temporal or phase metrics beyond predeclared tolerances derived from repeated v1 measurements; flag material tradeoffs and report. If subjectively better with slightly lower fidelity, release separately as perceptual option rather than silently replace fidelity.
- Final native runtime parity: specify accuracy tolerance using canonical reference FP32/FP16 outputs, not original v1 weights. Compare precision at production output and before clamps. For equivalent FP16 transforms, aim for errors at least comparable to v1 verified parity across multiple real frames and adversarial numerical inputs, not merely one PSNR figure. Different topology is assessed against its own reference, then quality vs v1 GT metrics.
- Keep V1 as fallback and one click/CLI mode for comparative use. No caching/precision trick should hide true uncached performance or compromise user data.

### Native benchmarking protocol

- GPU exclusive access, record exact device (including memory revision), driver/toolkit/compiler, clocks, power/thermal limits, encoder preset/rc/CQ, build/model hash, graph/workspace and mode. Warm up engines and clocks, time ≥300–1,000 frames per repeated run, 3+ runs. Measure CUDA events correctly with asynchronous dependencies; separate initialization, steady state, total wall time. Report median, p95/p99, min/max, FPS from total elapsed not reciprocal of median alone. Report power and energy/frame when useful.
- Separate model graph inference on GPU-resident decoded surfaces, neural-only FP reference, preprocessing/postprocessing, decode and encode, mux and end-to-end. Use uncached all-unique workload as base. Include actual non-exact anime repeats and synthetic duplicates distinctly; report hit rate, memory overhead and accuracy of exact reuse.
- Test 2× 1080p→4K, 3×720p→4K, 4×540p→4K, arbitrary sizes, 10bit, 30/60fps input. Full-episode sustained throughput and interactive streaming latency. Check startup time, memory under seek/stop, process lifetime, output timestamps and audio/video sync. Maintain stable queue depths, no indefinite buffering.
- Per architecture benchmark memory copy, stencil access, body kernels, head, gate and encode. Compute logical FLOPs and measured DRAM bytes; effective TFLOP/s direct-equivalent can exceed literal arithmetic for Winograd/sparsity, so label it. Compare same precision and output correctness.
- Training throughput repeated after warmup with live eligible source mix, same data distribution, same crop/batch, measured validation overhead separately. Collect convergence-time curves not just maximum benchmark throughput. Record actual benchmark scripts/results in project on implementation turn.

## 9. Hardware roadmap, model format and rental strategy

| Target | Approach | Caveat |
|---|---|---|
| SM75 (RTX 20/Turing) | FP16 Tensor Core direct path, manual/double-buffered loads, no SM80-specific cp.async | Lower throughput and codec differences; test actual 2060-class VRAM/codec caps |
| SM80/SM86 (Ampere) | Direct specialized FP16/BF16 training and FP16/INT8 inference, async SMEM loads, optional structured sparsity | SM80 and SM86 occupancy/memory differ; not one tuning |
| SM89 (RTX 40/Ada) | Native FP16/INT8 kernel variants and optional supported lower-precision route | Device/codec differences; measure, don't infer |
| SM120 (RTX 50/Blackwell) | Native build via supported toolkit, FP16/BF16 first, tuned MMA/FP8/INT8 paths if beneficial | Not SM100; query instruction support and actual hardware; separate training optimization |

Architecture/build support must be explicit, runtime dispatch should detect capability and shape, precision, surface format and available memory. Select fast supported path, user override, fallback generic correct kernel (or clear unsupported error). Embedded cubins for known devices and a PTX fallback where sensible; review toolkit and driver range [R11]. No promise of RTX20/40/50 performance from successful compilation. NVDEC/NVENC profiles vary; query codec caps rather than assuming "RTX" implies all formats. If old cards have limited VRAM, use exact halo-aware tiling and conservative workspace profiles.

### Published v1 implementation status (supersedes earlier roadmap assumptions)

The v1.0.0 release already builds SM75/80/86/89/100/120, includes MMA-v7/v8, Blackwell bulk async copy/barriers/STMatrix, Ada/SM120 experimental FP8 QMMA, exact boundary-clamped L2 banding and a persistent two-phase autotuner. Only SM86 was hardware validated in the supplied reports. Reuse these foundations and generalize to v2 shapes; do not rebuild them merely because the older plan describes them as future work. Verify production autotuner use and cache invalidation for graph/model/build/driver changes. FP8 PTQ simulation on trained 2× gave ~39.4 dB agreement with FP16 (not GT PSNR), so FP16 remains default; investigate QAT only with real quality and speed evidence. Banding reduced SM86 workspace from 379.69 to 56.95 MiB but slowed inference. Do not assume it accelerates Ada/Blackwell without silicon measurements.

Published references: https://github.com/MR-kartoshki/AniRes/releases/tag/v1.0.0 and https://huggingface.co/MR-kartoshki/AniRes-v1. Spandrel #337 and OpenModelDB #529 were submitted, not established as merged. Preserve public v1 interfaces and weights.

### AMD later

Keep a hardware-neutral graph and serialized weights, no reliance on warp size, CUDA-specific packed layout or NV12 pitch metadata as logical model semantics. Abstract device allocation, execution/event, model plan, video surface and backend dispatch. For native HIP, explore rocWMMA where supported (RDNA3/4 selected devices, CDNA) [R12], separate generic fallback for older supported GPUs including potential Vulkan compute. AMD wavefront/fragment layout, LDS, asynchronous copies, hardware video decode/encode/interoperability are different, not a text replacement from CUDA. Do not constrain NVIDIA performance for a speculative universal kernel. Same canonical checkpoint can be packed independently. AMD validation needs actual device hardware and media backend (e.g. FFmpeg-supported platform APIs) rather than compilation alone.

### Model format and public engine design

Version the .asr logical graph header and operation metadata, with backward compatibility for v1. Include p, input/output domain, color/normalization convention, scale, tensor order, gate and block types, widths/depth, head, padding and phase order, canonical weight type, offset/shape/checksum, quantization scale/mask only in explicit variant sections. Validate sizes, limits, hashes and unsupported ops before allocating. Canonical weights layout independent of CUDA tiles; pack on load, disk cache keyed by model hash, device capability, driver/toolkit/build and precision. Keep portable safetensors or PyTorch weights, optional ONNX export (document exact planar input contract), native .asr, training recipe, and reference model/evaluation scripts. Public engine runtime can remain C++20 with optional GPU/video backends; training remains PyTorch + native kernels. Do not include huge GPU-specific prebuilt serialized TensorRT plans as the only distribution. Exclude private data/paths, logs with personal info and unlicensed examples from release.

### Cloud training (optional, after architecture screen)

Use the local 3060 Ti for architecture decisions and actual target inference. A 5090 rental makes more sense once larger teacher/student candidates and data recipes are chosen, not to burn paid time exploring every topology. Test SM120 BF16/FP16 generic and native paths on a short actual batch. Check disk throughput, CPU cores, network/data availability and correctness of new kernels; rental CPU may bottleneck degradation. Compare crops/s and quality per hour, not a fixed 4× assumed speedup. Consider on-GPU degradation only after validating output distribution and accounting for compute competition. Prepackage versioned code/environment/model/train manifest privately, measure ingestion and save/resume; ensure any uploaded source data is permitted and do not transfer unnecessary raw private corpus. A teacher trained on SM120 exports canonical platform-independent weights; optimized inference remains SM86. No rental or external upload has been made.

## 10. Decision matrix and priority summary

| Optimization | Priority | Theory | Risk / gate |
|---|---|---|---|
| Polyphase p2 stem + direct phase head | P0 | No loss in rearrangement; body arithmetic/traffic reduction | Phase/padding parity, quality |
| Asymmetric inner width | P0 | 41% dense body conv reduction for C48/K32 | Inner bottleneck may hurt detail |
| Native YUV420 | P0 paired experiment | Avoid redundant full RGB chroma, half logical head outputs | Color/siting/HDR, RGB illustration domain |
| Quarter-grid p4/64 | P0 exploratory | ~30% v1 arithmetic, ~12.5% body traffic, large RF | Phase artifacts, wider heads, larger training patches |
| Partial spatial block | P1 | Cheaper spatial mixing, denser TC than depthwise | Mixing capacity, bypass traffic |
| Phase-safe shallow detail branch | P1 conditional | Adds ~12 GF simple path, independent local cues | Additional full-grid traffic, redundancy |
| Native implicit GEMM / fusion | P0 | Direct TC exploitation, no im2col/extra buffers | Tile packing, occupancy, parity |
| Winograd F(2,3) | P1 | 2.25× ideal-product reduction | Transform overhead and precision |
| Full-block mega fusion | Defer | V1 empirical negative, halo/SMEM costs | Only reopen with evidence |
| Foldable edge training branches | P0 quality | No deployment topology change | Gradient/border parity, training gain |
| Teacher distill + region losses | P0 quality | Improvements without added inference ops | Teacher artifacts, cost, data match |
| Temporal training consistency | P1 | No runtime state, potential flicker reduction | Flow and masking, real motion |
| Direct native scale heads | P0 | Avoid cascade, lower compute at fixed output | Scale quality, domain transfer |
| INT8 QAT | P1 after FP16 | Higher integer TC throughput and lower activation traffic | Quantization quality and real kernel gain |
| 2:4 sparse folded weights | P2 | Potential sparse TC speed | Capacity, metadata, kernel complexity |
| FP8 Ada/SM120 | P2 hardware-specific | Lower precision path on supported hardware | Quality/actual support |
| Exact temporal/spatial reuse | P1 runtime after uncached | Content-dependent skip of proven identical work | Detector/halo costs and cache size |
| Depthwise-only trunk | Defer | Low nominal FLOPs but low arithmetic intensity | Must demonstrate fused measured latency |
| Heavy recurrent/transformer runtime | Defer for v2 realtime default | More context, potentially higher quality | Latency/VRAM/state; teacher first |
| Standalone C++ training rewrite | Reject as default | V1 measured dispatch overhead negligible | Focus on native operations |
| Data augmentation/degradation tuning | P0 quality; P1 speed | Match actual anime, maintain enough feed | Overfitting synthetic arms, diversity |
| Larger fresh sealed eval | P0 | Robust claims and avoids validation overfitting | Cost of clean data and visual review |

P0 does not mean implement every P0 item simultaneously. It means retain as a leading independent experiment. P1 after foundational data; P2 after promising result or relevant hardware. Deferred ideas may return if empirical bottlenecks change.

## 11. Deliverables requested from the eventual implementation agent

1. A v1 reference tag and reproducible benchmark manifest, untouched source/checkpoints.
2. Explicit graph/shape and kernel design for each short-listed architecture, accuracy reference and analytical cost report verified against this document.
3. Feasibility benchmark result matrix (kernel-level, full neural, end-to-end), profiling traces and a documented set of optimizations kept/rejected.
4. The architecture tournament: matched seeds, exposure, learning curves, evaluation by quality domain, Pareto frontier and selection rationale.
5. Quality recipe ablations, teacher/distillation and temporal results, with measured training cost.
6. Fully trained/correctly validated scale heads, canonical model weights, FP16 native export and optional lower-precision export only if validated; compatible .asr versions.
7. Native engine measured on SM86 and available other cards; compile-only vs device-validated clearly marked; long episode and streaming verification.
8. Final evaluation report on unseen titles and permitted release examples, with honest tradeoffs and reproducible methods. Do not quote inference-only FPS as full-pipeline FPS.
9. Optional v2 runtime integration into upscale-4k and Jellyfin only after successful quality/correctness gates.

**Bottom line:** PU48 alone was an excellent first hypothesis, but it does not exhaust the architecture opportunity. Native YUV and asymmetric residual blocks can substantially reduce theoretical cost, and PU4-64 is a credible high-capacity experiment that could rival their speed. Prefer these as a constrained tournament. Keep the CNN frame-local and simple enough for efficient Tensor Core kernels; move more complexity to training. We cannot mathematically prove superiority on visual restoration without experiments, and we should not discard a real Pareto candidate just because its architecture is unfamiliar. The plan is a research foundation for implementation when authorized. No v2 code, training or GPU benchmarking was done in preparing this document.

## Revision audit and limitations

This revision updates the objective, release baseline, scale budgets, WSR-inspired candidates, joint training and existing engine features. Historical arithmetic examples remain explicitly historical. The architecture table is a direct-convolution estimate for the specified graphs, not a performance or quality claim. Check graph-derived receptive fields including phase offsets, physical padding, actual gate/skip equations and head layouts against implementation. Match GPU-hour and exposure comparisons separately when they cannot both be held fixed. No new source-code audit, GPU tests, or external paper re-verification was performed; references below are retained from the original research. The implementation agent should challenge all estimates and choose experiments autonomously rather than treating the document as a checklist.

## References and evidence map

Project evidence:
- User-provided deep-research-report(1).md, "AniRes v2: evidence-based R&D roadmap for faster real-time anime super-resolution" (30 Dec 2026). Literature survey and initial PU48 hypothesis.
- Earlier inspected v1 animesr/model.py, TensorRT builder and Python video path, in conversation. Native engine and native trainer details are from later Neon reports supplied by user; not freshly executed or confirmed against the current machine. Latest v1 2× final metrics: step 178k best, final evaluation 65 temporal sequences/195 frames and 708 textured patches. All new cost tables computed analytically using specified graph shapes.
- Prior measured v1 native engine and training iteration reports in conversation; use exact raw logs/benchmarks at implementation kickoff.

External primary references and official technical documentation (reviewed for this plan; no claim that generic model benchmark results transfer directly to AniRes):
- [R1] NVIDIA, Ampere GPU Architecture Tuning Guide: https://docs.nvidia.com/cuda/ampere-tuning-guide/ . SM86 resources/async copies and architecture-specific considerations.
- [R2] Wang et al., APISR: Anime Production Inspired Real-World Anime Super-Resolution, CVPR 2024: https://arxiv.org/abs/2403.01598 and https://openaccess.thecvf.com/content/CVPR2024/papers/Wang_APISR_Anime_Production_Inspired_Real-World_Anime_Super-Resolution_CVPR_2024_paper.pdf . Anime-specific degradation, source selection, line/color artifacts.
- [R3] Lavin & Gray, Fast Algorithms for Convolutional Neural Networks, CVPR 2016: https://arxiv.org/abs/1509.09308 . Winograd multiplication reductions; actual RTX latency is unverified.
- [R4] Zhang, Zeng, Zhang, Edge-oriented Convolution Block for Real-time Super Resolution on Mobile Devices, MM 2021: https://www4.comp.polyu.edu.hk/~cslzhang/paper/MM21_ECBSR.pdf ; https://github.com/xindongzhang/ECBSR . Foldable linear edge-oriented training paths.
- [R5] Chai et al., Distillation-Supervised Convolutional Low-Rank Adaptation for Efficient Image Super-Resolution, NTIRE 2025: https://arxiv.org/abs/2504.11271 . Training-only distillation/low-rank gains, teacher capacity matching.
- [R6] Chen et al., Run, Don't Walk: Chasing Higher FLOPS for Faster Neural Networks, CVPR 2023: https://arxiv.org/abs/2303.03667 . Partial convolution and latency/traffic considerations in vision, not anime SR proof.
- [R7] Wan et al., Swift Parameter-free Attention Network for Efficient Super-Resolution: https://arxiv.org/abs/2311.12770 ; https://github.com/hongyuanyu/SPAN . Parameter-free modulation and efficient CNN comparator; benchmark domain differs.
- [R8] NVIDIA, TensorRT Data Formats and Tensors (structured sparsity), https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/data-formats-tensors.html ; PTX ISA https://docs.nvidia.com/cuda/parallel-thread-execution/ . Hardware constraints, not a TensorRT runtime requirement.
- [R9] NVIDIA NVDEC Application Note: https://docs.nvidia.com/video-technologies/video-codec-sdk/13.1/nvdec-application-note/index.html .
- [R10] NVIDIA NVENC Application Note: https://docs.nvidia.com/video-technologies/video-codec-sdk/13.1/nvenc-application-note/ .
- [R11] NVIDIA CUDA Toolkit, Driver and Architecture Matrix: https://docs.nvidia.com/datacenter/tesla/drivers/latest/cuda-toolkit-driver-and-architecture-matrix.html . Confirm architecture/compiler support and query actual device.
- [R12] AMD rocWMMA API: https://rocm.docs.amd.com/projects/rocWMMA/en/latest/api-reference/api-reference-guide.html . Vendor-specific matrix accelerator APIs and supported device families.
- [R13] Ren et al., Eleventh NTIRE 2026 Efficient Super-Resolution Challenge Report: https://arxiv.org/abs/2604.03198 . Runtime, FLOP and parameter comparison as separate criteria; generic benchmark not a claim about AniRes.
- [R14] Ding et al., Image Quality Assessment: Unifying Structure and Texture Similarity: https://arxiv.org/abs/2004.07728 . DISTS as supportive perceptual comparison, not anime-specific gold standard.

Source use: this plan proposes independently designed candidate graphs and kernels. Before borrowing third-party source, weights or datasets, verify the exact version, license and permitted use. Do not assume a paper's code is permissively licensed or that publishing a model permits redistributing its source media. Do not claim external methods' benchmark speed/quality for our hardware without our own reproducible evaluation.
