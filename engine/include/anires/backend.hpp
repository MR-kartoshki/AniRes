#pragma once

#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <string>

namespace anires {

struct FrameDesc {
    const uint8_t* y = nullptr;
    int y_pitch = 0;
    const uint8_t* uv = nullptr;
    int uv_pitch = 0;
    int width = 0;
    int height = 0;
    bool bt709 = false;
    bool full_range = false;
    bool is_p010 = false;
};

struct OutputFrameDesc {
    uint8_t* y = nullptr;
    int y_pitch = 0;
    uint8_t* uv = nullptr;
    int uv_pitch = 0;
    int width = 0;
    int height = 0;
    bool bt709 = false;
    bool full_range = false;
    bool is_p010 = false;
};

// Extensible backend interface: NativeAniResBackend implements custom SM86
// Tensor Core kernels; future backends (e.g. dlopen TensorRT plugin for
// third-party .plan models) implement the same zero-copy surface API.
class ModelBackend {
public:
    virtual ~ModelBackend() = default;
    virtual const char* name() const = 0;
    virtual int scale() const = 0;
    virtual size_t workspace_bytes() const = 0;

    // Direct FP16 NCHW RGB [0,1] inference for exact parity testing & benchmarks.
    virtual void infer_rgb_fp16(
        const __half* in_nchw,
        __half* out_nchw,
        int width,
        int height,
        cudaStream_t stream
    ) = 0;

    // Zero-copy NV12/P010 -> Neural Network -> NV12/P010 inference.
    virtual void infer_surface(
        const FrameDesc& in,
        const OutputFrameDesc& out,
        cudaStream_t stream
    ) = 0;
};

}  // namespace anires
