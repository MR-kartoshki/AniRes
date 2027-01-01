#pragma once

#include <cstddef>
#include <string>

namespace anires {

enum class GpuArch {
    Generic = 0,
    Pascal,
    TuringGtx,
    Turing,
    Ampere,
    Ada,
    Blackwell,
};

enum class KernelVariant {
    Auto = 0,
    SimtFp32,
    Dp4aInt8,
    TuringLowSmem,
    WmmaV5,
    MmaV7,
    MmaV8Tile16,
    BlackwellTmaV9,
    Fp8Qmma,
};

enum class Precision {
    FP16 = 0,
    INT8,
    FP8,
};

struct GpuInfo {
    int device_id = 0;
    std::string name;
    int cc_major = 0;
    int cc_minor = 0;
    int sm_count = 0;
    int smem_per_sm_bytes = 0;
    int l2_bytes = 0;
    int persisting_l2_max_bytes = 0;
    size_t total_vram_bytes = 0;

    GpuArch arch = GpuArch::Generic;
    std::string arch_name = "generic";

    bool has_tensor_cores = true;
    bool has_dp4a = false;
    bool has_cp_async = false;
    bool has_mma_m16n8k16 = false;
    bool has_l2_persistence = false;
    bool has_fp8_qmma = false;
    bool has_tma_stmatrix = false;
    bool has_nvdec_av1 = false;
    bool has_nvenc_av1 = false;
    bool has_nvenc_hevc_bframes = true;

    KernelVariant default_kernel = KernelVariant::WmmaV5;
    int recommended_swizzle_log2 = 0;
    int recommended_band_height = 0;
    int recommended_pool_size = 16;
    int recommended_queue_depth = 8;
    std::string recommended_nvenc_preset = "p4";
};

GpuInfo detect_gpu_info(int device = 0);
const char* gpu_arch_name(GpuArch arch);
const char* kernel_variant_name(KernelVariant v);
const char* precision_name(Precision p);
KernelVariant parse_kernel_variant(const std::string& s);
Precision parse_precision(const std::string& s);
KernelVariant resolve_kernel_variant(KernelVariant requested, const GpuInfo& info, Precision precision = Precision::FP16);
int resolve_swizzle_log2(int requested, const GpuInfo& info);
int resolve_band_height(int requested, const GpuInfo& info);
std::string gpu_info_to_json(const GpuInfo& info);
const char* compiled_cuda_archs_str();

}  // namespace anires
