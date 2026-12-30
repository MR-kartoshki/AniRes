#include <cassert>
#include <cmath>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <iostream>
#include <vector>

#include "../src/kernels/kernels.hpp"
#include "anires/autotune.hpp"
#include "anires/backend.hpp"
#include "anires/gpu_arch.hpp"
#include "anires/model_format.hpp"
#include <cstdio>

int main() {
    using namespace anires;
    const GpuInfo gpu = detect_gpu_info(0);
    assert(gpu.sm_count > 0);
    assert(gpu.cc_major >= 7);
    assert(gpu.l2_bytes > 0);
    assert(!gpu.arch_name.empty());
    assert(parse_kernel_variant("auto") == KernelVariant::Auto);
    assert(parse_kernel_variant("turing") == KernelVariant::TuringLowSmem);
    assert(parse_kernel_variant("wmma-v5") == KernelVariant::WmmaV5);
    assert(parse_kernel_variant("mma-v7") == KernelVariant::MmaV7);
    assert(parse_kernel_variant("mma-v8-16x16") == KernelVariant::MmaV8Tile16);
    assert(parse_kernel_variant("bw-tma-v9") == KernelVariant::BlackwellTmaV9);
    assert(parse_kernel_variant("fp8-qmma") == KernelVariant::Fp8Qmma);
    assert(parse_precision("fp16") == Precision::FP16);
    assert(parse_precision("fp8") == Precision::FP8);
    assert(resolve_band_height(128, gpu) == 128);
    assert(resolve_band_height(0, gpu) == 0);

    // Autotune cache save/load round-trip (always execute even under -DNDEBUG)
    const std::string tmp_cache = "/tmp/anires_test_tune_cache.json";
    std::remove(tmp_cache.c_str());
    const std::string key = make_autotune_key(gpu, 2, 1920, 1080, Precision::FP16);
    TuneConfig wcfg{KernelVariant::MmaV7, 3, 128, true, 15.5};
    const bool saved = save_autotune_entry(tmp_cache, key, wcfg);
    if (!saved) return 1;
    TuneConfig rcfg;
    const bool loaded = load_autotune_entry(tmp_cache, key, rcfg);
    if (!loaded || rcfg.kernel != KernelVariant::MmaV7 || rcfg.swizzle_log2 != 3 ||
        rcfg.band_height != 128 || !rcfg.l2_persist) {
        return 1;
    }
    std::remove(tmp_cache.c_str());

    const int w = 128, h = 96;
    std::vector<uint8_t> y(w * h, 128);
    std::vector<uint8_t> uv(w * (h / 2), 128);

    uint8_t *dy = nullptr, *duv = nullptr, *py = nullptr, *puv = nullptr;
    int* d_diff = nullptr;
    cudaMalloc(&dy, y.size());
    cudaMalloc(&duv, uv.size());
    cudaMalloc(&py, y.size());
    cudaMalloc(&puv, uv.size());
    cudaMalloc(&d_diff, sizeof(int));

    cudaMemcpy(dy, y.data(), y.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(duv, uv.data(), uv.size(), cudaMemcpyHostToDevice);

    FrameDesc f{dy, w, duv, w, w, h, false, false, false};
    cudaStream_t stream = nullptr;
    cudaStreamCreate(&stream);

    launch_surface_copy(f, py, w, puv, w, stream);
    cudaMemsetAsync(d_diff, 0, sizeof(int), stream);
    launch_surface_equal(f, py, w, puv, w, d_diff, stream);
    int h_diff = -1;
    cudaMemcpyAsync(&h_diff, d_diff, sizeof(int), cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);
    assert(h_diff == 0);

    // Mutate one byte and confirm detection
    uint8_t one = 129;
    cudaMemcpy(dy + (h / 2) * w + (w / 3), &one, 1, cudaMemcpyHostToDevice);
    cudaMemsetAsync(d_diff, 0, sizeof(int), stream);
    launch_surface_equal(f, py, w, puv, w, d_diff, stream);
    cudaMemcpyAsync(&h_diff, d_diff, sizeof(int), cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);
    assert(h_diff == 1);

    cudaStreamDestroy(stream);
    cudaFree(dy);
    cudaFree(duv);
    cudaFree(py);
    cudaFree(puv);
    cudaFree(d_diff);
    std::cout << "test_anires_engine: PASS\n";
    return 0;
}
