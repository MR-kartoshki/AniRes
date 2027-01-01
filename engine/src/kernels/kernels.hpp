#pragma once

#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "anires/backend.hpp"
#include "anires/gpu_arch.hpp"
#include "anires/model_format.hpp"

namespace anires {

// Launches fused color conversion + 3x3 stem + ReLU into NHWC [th, tw, 32].
// Coordinates (ox, oy) select the top-left pixel in the source frame; edges use zero pad.
void launch_nv12_stem_nhwc(
    const FrameDesc& in,
    const __half* w_okhi,  // [32, 3, 3, 3]
    const __half* bias,    // [32]
    __half* out_nhwc,      // [out_h, out_w, 32]
    int ox, int oy,
    int out_w, int out_h,
    cudaStream_t stream
);

void launch_rgb_fp16_stem_nhwc(
    const __half* in_nchw, // [1, 3, frame_h, frame_w]
    int frame_w, int frame_h,
    const __half* w_okhi,  // [32, 3, 3, 3]
    const __half* bias,    // [32]
    __half* out_nhwc,      // [out_h, out_w, 32]
    int ox, int oy,
    int out_w, int out_h,
    cudaStream_t stream
);

// Multi-generation Tensor Core implicit-GEMM 3x3 conv (C=32->32) + bias + ReLU.
// Supports SimtFp32, Dp4aInt8, TuringLowSmem, WmmaV5, MmaV7, MmaV8Tile16, BlackwellTmaV9 (sm_90+), Fp8Qmma (sm_89/sm_120+).
void launch_conv3x3_c32_relu(
    const __half* in_nhwc,  // [h, w, 32]
    const __half* w_kio,    // [9, 32, 32]
    const __half* bias,     // [32]
    __half* out_nhwc,       // [h, w, 32]
    int w, int h,
    cudaStream_t stream,
    KernelVariant variant = KernelVariant::WmmaV5,
    int swizzle_log2 = 0,
    const uint8_t* w_fp8_koi = nullptr,
    const float* w_scale = nullptr,
    const int32_t* w_i8_koi4 = nullptr,
    const float* w_i8_scale = nullptr
);

// Multi-generation Tensor Core fused conv2 (3x3) + gate (1x1) + tanh/linear + (x + r) * (1 + proj).
void launch_conv3x3_c32_res_gate(
    const __half* x_nhwc,   // residual skip input [h, w, 32]
    const __half* h_nhwc,   // conv1 output [h, w, 32]
    const __half* w2_kio,   // [9, 32, 32]
    const __half* b2,       // [32]
    const __half* wg_io,    // [32, 32] (nullptr if GateKind::None)
    const __half* bg,       // [32]
    GateKind gate_kind,
    __half* out_nhwc,       // [h, w, 32]
    int w, int h,
    cudaStream_t stream,
    KernelVariant variant = KernelVariant::WmmaV5,
    int swizzle_log2 = 0,
    const uint8_t* w2_fp8_koi = nullptr,
    const float* w2_scale = nullptr,
    const uint8_t* wg_fp8_oi = nullptr,
    const float* wg_scale = nullptr,
    const int32_t* w2_i8_koi4 = nullptr,
    const float* w2_i8_scale = nullptr
);

// One-time per-output-channel FP8 e4m3fn quantization + [K,I,O] -> [K,O,I] transpose for QMMA.
void launch_quantize_weights_fp8(
    const __half* w_kio,   // [k_count, 32, 32]
    uint8_t* w_fp8_koi,    // [k_count, 32, 32] (e4m3fn raw bytes, transposed O,I)
    float* w_scale,        // [32] per-output-channel scale (amax / 448.0f)
    int k_count,
    cudaStream_t stream
);

// One-time per-output-channel symmetric INT8 quantization + [K,I,O] -> [K,O,I/4] pack for DP4A.
void launch_quantize_weights_int8(
    const __half* w_kio,   // [k_count, c_in, c_out]
    int32_t* w_i8_koi4,    // [k_count, c_out, c_in/4] packed 4x int8_t
    float* w_scale,        // [c_out] per-output-channel scale (amax / 127.0f)
    int k_count,
    int c_in,
    int c_out,
    cudaStream_t stream
);

// Reserved 3-conv mega-fused residual block entry point.
void launch_mega_block_c32(
    const __half* x_nhwc,
    const __half* w0_kio, const __half* b0,
    const __half* w1_kio, const __half* b1,
    const __half* w2_kio, const __half* b2,
    const __half* wg_io, const __half* bg,
    GateKind gate_kind,
    __half* out_nhwc,
    int w, int h,
    cudaStream_t stream
);

// Fused head.residual (3x3, 32->3*s*s) + head.near (3x3, groups=3) + PixelShuffle(s) -> NV12/P010.
void launch_head_to_surface(
    const __half* feat_nhwc, // [feat_h, feat_w, 32]
    int feat_w, int feat_h,
    int feat_ox, int feat_oy, // interior offset inside feat_nhwc
    const FrameDesc& in,
    int frame_ox, int frame_oy, // top-left output LR coord in source frame
    const OutputFrameDesc& out,
    const __half* w_res_kio, // [9, 32, 3*s*s]
    const __half* b_res,     // [3*s*s]
    const __half* w_near,    // [3*s*s, 3, 3]
    const __half* b_near,    // [3*s*s]
    int scale,
    int tile_w, int tile_h,
    cudaStream_t stream,
    bool use_simt = false
);

// Direct head -> FP16 NCHW RGB (for strict parity tests against PyTorch folded()).
void launch_head_to_rgb_fp16(
    const __half* feat_nhwc, // [feat_h, feat_w, 32]
    int feat_w, int feat_h,
    int feat_ox, int feat_oy,
    const __half* in_nchw,   // [1, 3, frame_h, frame_w]
    int frame_w, int frame_h,
    int frame_ox, int frame_oy,
    __half* out_nchw,        // [1, 3, frame_h*s, frame_w*s]
    const __half* w_res_kio, // [9, 32, 3*s*s]
    const __half* b_res,     // [3*s*s]
    const __half* w_near,    // [3*s*s, 3, 3]
    const __half* b_near,    // [3*s*s]
    int scale,
    int tile_w, int tile_h,
    cudaStream_t stream,
    bool use_simt = false
);

// Vectorized 16-byte exact equality check for NV12 / P010 pitched CUDA frames.
void launch_surface_equal(
    const FrameDesc& a,
    const uint8_t* prev_y, int prev_y_pitch,
    const uint8_t* prev_uv, int prev_uv_pitch,
    int* diff_flag,
    cudaStream_t stream
);

void launch_surface_copy(
    const FrameDesc& src,
    uint8_t* dst_y, int dst_y_pitch,
    uint8_t* dst_uv, int dst_uv_pitch,
    cudaStream_t stream
);

// GPU-resident Catmull-Rom bicubic resize for NV12 / P010LE CUDA surfaces.
void launch_surface_resize_bicubic(
    const FrameDesc& src,
    const OutputFrameDesc& dst,
    cudaStream_t stream
);

}  // namespace anires
