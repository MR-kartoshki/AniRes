#include "anires/native_backend.hpp"

#include <algorithm>
#include <sstream>
#include <stdexcept>
#include <string>

#include "kernels/kernels.hpp"

namespace anires {

namespace {

inline void ck(cudaError_t err, const char* msg) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(msg) + ": " + cudaGetErrorString(err));
    }
}

constexpr int HALO = 17;

}  // namespace

NativeAniResBackend::NativeAniResBackend(
    const std::string& model_path,
    int macro_tile,
    bool mega_block,
    KernelVariant kernel_override,
    int swizzle_override,
    bool enable_l2_persist,
    int band_height_override,
    Precision precision
)
    : model_(load_asr_model(model_path)),
      gpu_info_(detect_gpu_info(0)),
      precision_(precision),
      active_kernel_(resolve_kernel_variant(kernel_override, gpu_info_, precision)),
      active_swizzle_log2_(resolve_swizzle_log2(swizzle_override, gpu_info_)),
      active_band_height_(macro_tile > 0 ? 0 : resolve_band_height(band_height_override, gpu_info_)),
      l2_persist_requested_(enable_l2_persist),
      macro_tile_(macro_tile),
      mega_block_(mega_block) {
    if (active_kernel_ == KernelVariant::Fp8Qmma) {
        precision_ = Precision::FP8;
    } else if (active_kernel_ == KernelVariant::Dp4aInt8) {
        precision_ = Precision::INT8;
    }

    std::ostringstream nm;
    nm << "native-sm" << gpu_info_.cc_major << gpu_info_.cc_minor
       << "-" << gpu_info_.arch_name
       << "-" << kernel_variant_name(active_kernel_);
    if (precision_ == Precision::FP8) nm << "-fp8";
    else if (precision_ == Precision::INT8) nm << "-int8";
    backend_name_ = nm.str();

    ck(cudaMalloc(&d_weights_, model_.payload.size()), "cudaMalloc weights");
    ck(cudaMemcpy(d_weights_, model_.payload.data(), model_.payload.size(), cudaMemcpyHostToDevice),
       "cudaMemcpy weights");

    if (l2_persist_requested_ && gpu_info_.has_l2_persistence) {
        const size_t align = 128;
        const size_t aligned_w = ((model_.payload.size() + align - 1) / align) * align;
        l2_persist_bytes_ = std::min(static_cast<size_t>(gpu_info_.persisting_l2_max_bytes), aligned_w);
        if (l2_persist_bytes_ > 0) {
            if (cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, l2_persist_bytes_) == cudaSuccess) {
                l2_persist_active_ = true;
            } else {
                cudaGetLastError();
                l2_persist_bytes_ = 0;
            }
        }
    }

    const uint8_t* ptr = static_cast<const uint8_t*>(d_weights_);
    auto take = [&](size_t elems) -> const __half* {
        auto p = reinterpret_cast<const __half*>(ptr);
        ptr += elems * sizeof(__half);
        return p;
    };

    const size_t c = model_.width();
    d_stem_w_ = take(c * 3 * 3 * 3);
    d_stem_b_ = take(c);

    blocks_.resize(model_.blocks());
    for (auto& b : blocks_) {
        b.w0 = take(9 * c * c);
        b.b0 = take(c);
        b.w1 = take(9 * c * c);
        b.b1 = take(c);
        b.w2 = take(9 * c * c);
        b.b2 = take(c);
        if (model_.gate_kind() != GateKind::None) {
            b.wg = take(c * c);
            b.bg = take(c);
        }
    }

    const size_t s = model_.scale();
    const size_t out_c = 3 * s * s;
    d_head_res_w_ = take(9 * c * out_c);
    d_head_res_b_ = take(out_c);
    d_head_near_w_ = take(out_c * 9);
    d_head_near_b_ = take(out_c);

    const size_t consumed = static_cast<size_t>(ptr - static_cast<const uint8_t*>(d_weights_));
    if (consumed != model_.payload.size()) {
        throw std::runtime_error("Internal .asr payload parsing mismatch");
    }

    if (precision_ == Precision::FP8) {
        if (c != 32) {
            throw std::runtime_error("FP8 QMMA currently requires channel width C=32");
        }
        allocate_fp8_weights();
    } else if (precision_ == Precision::INT8) {
        if (c != 32) {
            throw std::runtime_error("DP4A INT8 ASR1 currently requires channel width C=32");
        }
        allocate_int8_weights();
    }
}

void NativeAniResBackend::allocate_int8_weights() {
    const size_t c = model_.width();
    const size_t per_conv_i32 = 9 * c * (c / 4);
    const size_t align = 256;
    const size_t q_bytes = ((blocks_.size() * 3 * per_conv_i32 * sizeof(int32_t) + align - 1) / align) * align;
    const size_t sc_bytes = blocks_.size() * 3 * c * sizeof(float);

    ck(cudaMalloc(&d_int8_weights_, q_bytes + sc_bytes), "cudaMalloc int8 weights");
    int32_t* qp = static_cast<int32_t*>(d_int8_weights_);
    float* sp = reinterpret_cast<float*>(static_cast<uint8_t*>(d_int8_weights_) + q_bytes);

    cudaStream_t init_stream = nullptr;
    ck(cudaStreamCreate(&init_stream), "cudaStreamCreate int8 init");
    for (auto& b : blocks_) {
        b.w0_i8 = qp; qp += per_conv_i32;
        b.w0_i8_sc = sp; sp += c;
        launch_quantize_weights_int8(b.w0, b.w0_i8, b.w0_i8_sc, 9, static_cast<int>(c), static_cast<int>(c), init_stream);

        b.w1_i8 = qp; qp += per_conv_i32;
        b.w1_i8_sc = sp; sp += c;
        launch_quantize_weights_int8(b.w1, b.w1_i8, b.w1_i8_sc, 9, static_cast<int>(c), static_cast<int>(c), init_stream);

        b.w2_i8 = qp; qp += per_conv_i32;
        b.w2_i8_sc = sp; sp += c;
        launch_quantize_weights_int8(b.w2, b.w2_i8, b.w2_i8_sc, 9, static_cast<int>(c), static_cast<int>(c), init_stream);
    }
    ck(cudaStreamSynchronize(init_stream), "int8 weight quantization sync");
    cudaStreamDestroy(init_stream);
}

void NativeAniResBackend::allocate_fp8_weights() {
    const size_t c = model_.width();
    const bool has_gate = (model_.gate_kind() != GateKind::None);
    const size_t per_blk_q = (3 * 9 * c * c + (has_gate ? c * c : 0));
    const size_t per_blk_sc = (3 * c + (has_gate ? c : 0)) * sizeof(float);
    const size_t align = 256;
    const size_t q_bytes = ((blocks_.size() * per_blk_q + align - 1) / align) * align;
    const size_t sc_bytes = blocks_.size() * per_blk_sc;

    ck(cudaMalloc(&d_fp8_weights_, q_bytes + sc_bytes), "cudaMalloc fp8 weights");
    uint8_t* qp = static_cast<uint8_t*>(d_fp8_weights_);
    float* sp = reinterpret_cast<float*>(qp + q_bytes);

    cudaStream_t init_stream = nullptr;
    ck(cudaStreamCreate(&init_stream), "cudaStreamCreate fp8 init");
    for (auto& b : blocks_) {
        b.w0_fp8 = qp; qp += 9 * c * c;
        b.w0_sc = sp;  sp += c;
        launch_quantize_weights_fp8(b.w0, b.w0_fp8, b.w0_sc, 9, init_stream);

        b.w1_fp8 = qp; qp += 9 * c * c;
        b.w1_sc = sp;  sp += c;
        launch_quantize_weights_fp8(b.w1, b.w1_fp8, b.w1_sc, 9, init_stream);

        b.w2_fp8 = qp; qp += 9 * c * c;
        b.w2_sc = sp;  sp += c;
        launch_quantize_weights_fp8(b.w2, b.w2_fp8, b.w2_sc, 9, init_stream);

        if (has_gate) {
            b.wg_fp8 = qp; qp += c * c;
            b.wg_sc = sp;  sp += c;
            launch_quantize_weights_fp8(b.wg, b.wg_fp8, b.wg_sc, 1, init_stream);
        }
    }
    ck(cudaStreamSynchronize(init_stream), "fp8 weight quantization sync");
    cudaStreamDestroy(init_stream);
}

NativeAniResBackend::~NativeAniResBackend() {
    release_graph();
    if (l2_persist_active_) {
        cudaCtxResetPersistingL2Cache();
        cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, 0);
        cudaGetLastError();
    }
    if (d_buf_x_) cudaFree(d_buf_x_);
    if (d_buf_a_) cudaFree(d_buf_a_);
    if (d_buf_b_) cudaFree(d_buf_b_);
    if (d_fp8_weights_) cudaFree(d_fp8_weights_);
    if (d_int8_weights_) cudaFree(d_int8_weights_);
    if (d_weights_) cudaFree(d_weights_);
}

void NativeAniResBackend::apply_l2_persistence(cudaStream_t stream) {
    if (!l2_persist_active_ || !d_weights_ || l2_persist_bytes_ == 0) return;

    // On large-L2 Ada/Blackwell GPUs with L2 banding enabled, pin the band workspace
    // if persisting_l2_max_bytes covers it; otherwise fall back to weight-only persistence.
    l2_persist_ws_active_ = false;
    void* target_ptr = d_weights_;
    size_t target_bytes = model_.payload.size();

    if (active_band_height_ > 0 && d_buf_x_ && workspace_bytes_ > 0 &&
        static_cast<size_t>(gpu_info_.persisting_l2_max_bytes) >= workspace_bytes_ + model_.payload.size()) {
        // Pin weight pool + expand persisting reservation when supported.
        const size_t desired = std::min(
            static_cast<size_t>(gpu_info_.persisting_l2_max_bytes),
            workspace_bytes_ + ((model_.payload.size() + 127) & ~size_t(127))
        );
        if (desired > l2_persist_bytes_) {
            if (cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, desired) == cudaSuccess) {
                l2_persist_bytes_ = desired;
                l2_persist_ws_active_ = true;
            } else {
                cudaGetLastError();
            }
        } else {
            l2_persist_ws_active_ = true;
        }
    }

    cudaStreamAttrValue attr{};
    attr.accessPolicyWindow.base_ptr = target_ptr;
    attr.accessPolicyWindow.num_bytes = target_bytes;
    attr.accessPolicyWindow.hitRatio = 1.0f;
    attr.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
    attr.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
    if (cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr) != cudaSuccess) {
        cudaGetLastError();
    }
}

void NativeAniResBackend::reset_l2_persistence(cudaStream_t stream) {
    if (!l2_persist_active_) return;
    cudaStreamAttrValue attr{};
    attr.accessPolicyWindow.num_bytes = 0;
    if (cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr) != cudaSuccess) {
        cudaGetLastError();
    }
}

void NativeAniResBackend::release_graph() {
    if (cached_exec_) {
        cudaGraphExecDestroy(cached_exec_);
        cached_exec_ = nullptr;
    }
    if (cached_graph_) {
        cudaGraphDestroy(cached_graph_);
        cached_graph_ = nullptr;
    }
    graph_w_ = graph_h_ = 0;
    graph_in_ = nullptr;
    graph_out_ = nullptr;
}

void NativeAniResBackend::set_macro_tile(int mt) {
    if (mt != macro_tile_) {
        release_graph();
        macro_tile_ = mt;
        if (mt > 0) active_band_height_ = 0;
    }
}

void NativeAniResBackend::ensure_workspace(int buf_w, int buf_h) {
    const size_t elems = static_cast<size_t>(buf_w) * buf_h * model_.width();
    const size_t needed_each = elems * sizeof(__half);
    const size_t num_bufs = mega_block_ ? 2 : 3;
    const size_t needed_total = needed_each * num_bufs;
    if (needed_total > workspace_bytes_) {
        release_graph();
        if (d_buf_x_) cudaFree(d_buf_x_);
        if (d_buf_a_) cudaFree(d_buf_a_);
        if (d_buf_b_) cudaFree(d_buf_b_);
        d_buf_b_ = nullptr;
        ck(cudaMalloc(&d_buf_x_, needed_each), "cudaMalloc workspace x");
        ck(cudaMalloc(&d_buf_a_, needed_each), "cudaMalloc workspace a");
        if (!mega_block_) {
            ck(cudaMalloc(&d_buf_b_, needed_each), "cudaMalloc workspace b");
        }
        workspace_bytes_ = needed_total;
    }
}

void NativeAniResBackend::infer_rgb_fp16(
    const __half* in_nchw, __half* out_nchw, int width, int height, cudaStream_t stream
) {
    const int mt_w = (macro_tile_ > 0) ? std::min(macro_tile_, width) : width;
    const int mt_h = (macro_tile_ > 0) ? std::min(macro_tile_, height)
                   : (active_band_height_ > 0 ? std::min(active_band_height_, height) : height);
    const int pad_x = (macro_tile_ > 0) ? HALO : 0;
    const int pad_y = (macro_tile_ > 0 || active_band_height_ > 0) ? HALO : 0;
    ensure_workspace(mt_w + 2 * pad_x, mt_h + 2 * pad_y);

    auto emit = [&](cudaStream_t s) {
        const GateKind gk = model_.gate_kind();
        const int sc = scale();
        for (int ty = 0; ty < height; ty += mt_h) {
            const int th = std::min(mt_h, height - ty);
            const int oy = std::max(0, ty - pad_y);
            const int y_end = std::min(height, ty + th + pad_y);
            const int fh = y_end - oy;
            const int feat_oy = ty - oy;
            for (int tx = 0; tx < width; tx += mt_w) {
                const int tw = std::min(mt_w, width - tx);
                const int ox = std::max(0, tx - pad_x);
                const int x_end = std::min(width, tx + tw + pad_x);
                const int fw = x_end - ox;
                const int feat_ox = tx - ox;

                __half* cur = d_buf_x_;
                __half* nxt = d_buf_a_;
                launch_rgb_fp16_stem_nhwc(in_nchw, width, height, d_stem_w_, d_stem_b_,
                                          cur, ox, oy, fw, fh, s);
                for (const auto& b : blocks_) {
                    if (mega_block_ && gk == GateKind::Tanh) {
                        launch_mega_block_c32(cur, b.w0, b.b0, b.w1, b.b1, b.w2, b.b2,
                                              b.wg, b.bg, gk, nxt, fw, fh, s);
                        std::swap(cur, nxt);
                    } else {
                        launch_conv3x3_c32_relu(cur, b.w0, b.b0, d_buf_a_, fw, fh, s,
                                                active_kernel_, active_swizzle_log2_,
                                                b.w0_fp8, b.w0_sc, b.w0_i8, b.w0_i8_sc);
                        launch_conv3x3_c32_relu(d_buf_a_, b.w1, b.b1, d_buf_b_, fw, fh, s,
                                                active_kernel_, active_swizzle_log2_,
                                                b.w1_fp8, b.w1_sc, b.w1_i8, b.w1_i8_sc);
                        launch_conv3x3_c32_res_gate(cur, d_buf_b_, b.w2, b.b2,
                                                    b.wg, b.bg, gk, cur, fw, fh, s,
                                                    active_kernel_, active_swizzle_log2_,
                                                    b.w2_fp8, b.w2_sc, b.wg_fp8, b.wg_sc,
                                                    b.w2_i8, b.w2_i8_sc);
                    }
                }
                launch_head_to_rgb_fp16(cur, fw, fh, feat_ox, feat_oy,
                                        in_nchw, width, height, tx, ty, out_nchw,
                                        d_head_res_w_, d_head_res_b_,
                                        d_head_near_w_, d_head_near_b_,
                                        sc, tw, th, s,
                                        active_kernel_ == KernelVariant::SimtFp32 ||
                                        (active_kernel_ == KernelVariant::Dp4aInt8 && !gpu_info_.has_tensor_cores));
            }
        }
    };

    if (graph_w_ == width && graph_h_ == height && graph_in_ == in_nchw && graph_out_ == out_nchw && cached_exec_) {
        ck(cudaGraphLaunch(cached_exec_, stream), "cudaGraphLaunch");
        return;
    }
    release_graph();
    apply_l2_persistence(stream);
    emit(stream);
    ck(cudaStreamSynchronize(stream), "warmup sync");
    ck(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "cudaStreamBeginCapture");
    emit(stream);
    ck(cudaStreamEndCapture(stream, &cached_graph_), "cudaStreamEndCapture");
    ck(cudaGraphInstantiate(&cached_exec_, cached_graph_, 0), "cudaGraphInstantiate");
    graph_w_ = width;
    graph_h_ = height;
    graph_in_ = in_nchw;
    graph_out_ = out_nchw;
}

void NativeAniResBackend::infer_surface(
    const FrameDesc& in, const OutputFrameDesc& out, cudaStream_t stream
) {
    const int width = in.width;
    const int height = in.height;
    const int mt_w = (macro_tile_ > 0) ? std::min(macro_tile_, width) : width;
    const int mt_h = (macro_tile_ > 0) ? std::min(macro_tile_, height)
                   : (active_band_height_ > 0 ? std::min(active_band_height_, height) : height);
    const int pad_x = (macro_tile_ > 0) ? HALO : 0;
    const int pad_y = (macro_tile_ > 0 || active_band_height_ > 0) ? HALO : 0;
    ensure_workspace(mt_w + 2 * pad_x, mt_h + 2 * pad_y);
    apply_l2_persistence(stream);

    const GateKind gk = model_.gate_kind();
    const int sc = scale();
    for (int ty = 0; ty < height; ty += mt_h) {
        const int th = std::min(mt_h, height - ty);
        const int oy = std::max(0, ty - pad_y);
        const int y_end = std::min(height, ty + th + pad_y);
        const int fh = y_end - oy;
        const int feat_oy = ty - oy;
        for (int tx = 0; tx < width; tx += mt_w) {
            const int tw = std::min(mt_w, width - tx);
            const int ox = std::max(0, tx - pad_x);
            const int x_end = std::min(width, tx + tw + pad_x);
            const int fw = x_end - ox;
            const int feat_ox = tx - ox;

            __half* cur = d_buf_x_;
            __half* nxt = d_buf_a_;
            launch_nv12_stem_nhwc(in, d_stem_w_, d_stem_b_, cur, ox, oy, fw, fh, stream);
            for (const auto& b : blocks_) {
                if (mega_block_ && gk == GateKind::Tanh) {
                    launch_mega_block_c32(cur, b.w0, b.b0, b.w1, b.b1, b.w2, b.b2,
                                          b.wg, b.bg, gk, nxt, fw, fh, stream);
                    std::swap(cur, nxt);
                } else {
                    launch_conv3x3_c32_relu(cur, b.w0, b.b0, d_buf_a_, fw, fh, stream,
                                            active_kernel_, active_swizzle_log2_,
                                            b.w0_fp8, b.w0_sc, b.w0_i8, b.w0_i8_sc);
                    launch_conv3x3_c32_relu(d_buf_a_, b.w1, b.b1, d_buf_b_, fw, fh, stream,
                                            active_kernel_, active_swizzle_log2_,
                                            b.w1_fp8, b.w1_sc, b.w1_i8, b.w1_i8_sc);
                    launch_conv3x3_c32_res_gate(cur, d_buf_b_, b.w2, b.b2,
                                                b.wg, b.bg, gk, cur, fw, fh, stream,
                                                active_kernel_, active_swizzle_log2_,
                                                b.w2_fp8, b.w2_sc, b.wg_fp8, b.wg_sc,
                                                b.w2_i8, b.w2_i8_sc);
                }
            }
            launch_head_to_surface(cur, fw, fh, feat_ox, feat_oy,
                                   in, tx, ty, out,
                                   d_head_res_w_, d_head_res_b_,
                                   d_head_near_w_, d_head_near_b_,
                                   sc, tw, th, stream,
                                   active_kernel_ == KernelVariant::SimtFp32 ||
                                   (active_kernel_ == KernelVariant::Dp4aInt8 && !gpu_info_.has_tensor_cores));
        }
    }
    reset_l2_persistence(stream);
}

}  // namespace anires
