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

struct V2BlockWeights {
    const __half* w0 = nullptr;  // [9, C, E]
    const __half* b0 = nullptr;  // [E]
    const __half* w1 = nullptr;  // [9, E, C]
    const __half* b1 = nullptr;  // [C]
    const __half* wg = nullptr;  // [C, C] (I, O) or nullptr
    const __half* bg = nullptr;  // [C] or nullptr

    int32_t* w0_i8 = nullptr;    // [9, E, C/4] packed 4x int8_t
    float* w0_i8_sc = nullptr;   // [E]
    int32_t* w1_i8 = nullptr;    // [9, C, E/4] packed 4x int8_t
    float* w1_i8_sc = nullptr;   // [C]
};

class NativeAniResV2Backend final : public ModelBackend {
public:
    explicit NativeAniResV2Backend(
        const std::string& model_path,
        KernelVariant kernel_override = KernelVariant::Auto,
        Precision precision = Precision::FP16
    );
    ~NativeAniResV2Backend() override;

    const char* name() const override { return backend_name_.c_str(); }
    int scale() const override { return static_cast<int>(model_.scale()); }
    size_t workspace_bytes() const override { return workspace_bytes_; }
    const AsrModel& model() const { return model_; }
    const GpuInfo& gpu_info() const { return gpu_info_; }
    KernelVariant active_kernel() const { return active_kernel_; }
    Precision active_precision() const { return precision_; }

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
    void ensure_workspace(int cw, int ch, int out_c_pad);
    void allocate_int8_weights();

    AsrModel model_;
    GpuInfo gpu_info_;
    Precision precision_ = Precision::FP16;
    KernelVariant active_kernel_ = KernelVariant::Auto;
    std::string backend_name_;

    void* d_weights_ = nullptr;
    void* d_int8_weights_ = nullptr;
    const __half* w_stem_ = nullptr;  // [9, 16, C] (12..15 zero padded)
    const __half* b_stem_ = nullptr;  // [C]
    std::vector<V2BlockWeights> blocks_;
    const __half* w_head_ = nullptr;  // [9, C, out_c_pad]
    const __half* b_head_ = nullptr;  // [out_c_pad]
    int out_c_logical_ = 0;
    int out_c_pad_ = 0;

    // Workspace on coarse [ch, cw] grid
    int ws_cw_ = 0;
    int ws_ch_ = 0;
    size_t workspace_bytes_ = 0;
    __half* d_feat_a_ = nullptr;  // [ch, cw, C]
    __half* d_feat_b_ = nullptr;  // [ch, cw, C]
    __half* d_exp_ = nullptr;     // [ch, cw, E]
    __half* d_head_ = nullptr;    // [ch, cw, out_c_pad]
};

}  // namespace anires
