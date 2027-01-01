#pragma once

#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <string>
#include <vector>

#include "anires/backend.hpp"
#include "anires/gpu_arch.hpp"
#include "anires/model_format.hpp"

namespace anires {

struct BlockWeights {
    const __half* w0 = nullptr;
    const __half* b0 = nullptr;
    const __half* w1 = nullptr;
    const __half* b1 = nullptr;
    const __half* w2 = nullptr;
    const __half* b2 = nullptr;
    const __half* wg = nullptr;
    const __half* bg = nullptr;

    uint8_t* w0_fp8 = nullptr;
    float* w0_sc = nullptr;
    uint8_t* w1_fp8 = nullptr;
    float* w1_sc = nullptr;
    uint8_t* w2_fp8 = nullptr;
    float* w2_sc = nullptr;
    uint8_t* wg_fp8 = nullptr;
    float* wg_sc = nullptr;

    int32_t* w0_i8 = nullptr;
    float* w0_i8_sc = nullptr;
    int32_t* w1_i8 = nullptr;
    float* w1_i8_sc = nullptr;
    int32_t* w2_i8 = nullptr;
    float* w2_i8_sc = nullptr;
};

class NativeAniResBackend final : public ModelBackend {
public:
    explicit NativeAniResBackend(
        const std::string& model_path,
        int macro_tile = 0,
        bool mega_block = false,
        KernelVariant kernel_override = KernelVariant::Auto,
        int swizzle_override = -1,
        bool enable_l2_persist = true,
        int band_height_override = -1,
        Precision precision = Precision::FP16
    );
    ~NativeAniResBackend() override;

    const char* name() const override { return backend_name_.c_str(); }
    int scale() const override { return static_cast<int>(model_.scale()); }
    size_t workspace_bytes() const override { return workspace_bytes_; }
    int macro_tile() const { return macro_tile_; }
    void set_macro_tile(int mt);
    int active_band_height() const { return active_band_height_; }
    Precision active_precision() const { return precision_; }
    bool mega_block() const { return mega_block_; }
    const AsrModel& model() const { return model_; }
    const GpuInfo& gpu_info() const { return gpu_info_; }
    KernelVariant active_kernel() const { return active_kernel_; }
    int active_swizzle_log2() const { return active_swizzle_log2_; }
    bool l2_persist_enabled() const { return l2_persist_active_; }
    bool l2_persist_workspace_enabled() const { return l2_persist_ws_active_; }

    void infer_rgb_fp16(
        const __half* in_nchw,
        __half* out_nchw,
        int width,
        int height,
        cudaStream_t stream
    ) override;

    void infer_surface(
        const FrameDesc& in,
        const OutputFrameDesc& out,
        cudaStream_t stream
    ) override;

private:
    void ensure_workspace(int buf_w, int buf_h);
    void allocate_fp8_weights();
    void allocate_int8_weights();
    void apply_l2_persistence(cudaStream_t stream);
    void reset_l2_persistence(cudaStream_t stream);
    void release_graph();

    AsrModel model_;
    GpuInfo gpu_info_;
    Precision precision_;
    KernelVariant active_kernel_;
    int active_swizzle_log2_;
    int active_band_height_;
    bool l2_persist_requested_;
    bool l2_persist_active_ = false;
    bool l2_persist_ws_active_ = false;
    size_t l2_persist_bytes_ = 0;
    std::string backend_name_;

    int macro_tile_;
    bool mega_block_;
    void* d_weights_ = nullptr;
    void* d_fp8_weights_ = nullptr;
    void* d_int8_weights_ = nullptr;
    const __half* d_stem_w_ = nullptr;
    const __half* d_stem_b_ = nullptr;
    std::vector<BlockWeights> blocks_;
    const __half* d_head_res_w_ = nullptr;
    const __half* d_head_res_b_ = nullptr;
    const __half* d_head_near_w_ = nullptr;
    const __half* d_head_near_b_ = nullptr;

    __half* d_buf_x_ = nullptr;
    __half* d_buf_a_ = nullptr;
    __half* d_buf_b_ = nullptr;
    size_t workspace_bytes_ = 0;

    cudaGraph_t cached_graph_ = nullptr;
    cudaGraphExec_t cached_exec_ = nullptr;
    int graph_w_ = 0;
    int graph_h_ = 0;
    const void* graph_in_ = nullptr;
    void* graph_out_ = nullptr;
};

}  // namespace anires
