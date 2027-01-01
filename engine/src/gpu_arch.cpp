#include "anires/gpu_arch.hpp"

#include <algorithm>
#include <cctype>
#include <cuda_runtime.h>
#include <sstream>
#include <stdexcept>

namespace anires {

namespace {

std::string to_lower(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

std::string escape_json(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (char c : s) {
        if (c == '"' || c == '\\') out.push_back('\\');
        out.push_back(c);
    }
    return out;
}

bool is_turing_non_tensor_sku(const std::string& lower_name) {
    return lower_name.find("gtx 16") != std::string::npos ||
           lower_name.find("quadro t") != std::string::npos ||
           lower_name.find("t400") != std::string::npos ||
           lower_name.find("t600") != std::string::npos ||
           lower_name.find("t1000") != std::string::npos ||
           lower_name.find("t1200") != std::string::npos ||
           lower_name.find("t2000") != std::string::npos ||
           lower_name.find("mx4") != std::string::npos ||
           lower_name.find("mx5") != std::string::npos;
}

bool is_tu117_no_hevc_bframes(const std::string& lower_name) {
    return lower_name.find("gtx 1650") != std::string::npos &&
           lower_name.find("super") == std::string::npos;
}

int compute_recommended_band_height(int l2_bytes) {
    if (l2_bytes < 24 * 1024 * 1024) return 0;
    const double budget = 0.80 * static_cast<double>(l2_bytes);
    // 3 ping-pong buffers * (band_h + 34 halo) * 1920 px * 32 ch * 2 B (FP16)
    constexpr double bytes_per_row = 3.0 * 1920.0 * 32.0 * 2.0;
    const int max_rows = static_cast<int>(budget / bytes_per_row);
    int band_h = max_rows - 34;
    band_h = (band_h / 16) * 16;
    if (band_h < 64) return 64;
    if (band_h > 256) return 256;
    return band_h;
}

}  // namespace

const char* gpu_arch_name(GpuArch arch) {
    switch (arch) {
        case GpuArch::Pascal: return "pascal";
        case GpuArch::TuringGtx: return "turing-gtx";
        case GpuArch::Turing: return "turing";
        case GpuArch::Ampere: return "ampere";
        case GpuArch::Ada: return "ada";
        case GpuArch::Blackwell: return "blackwell";
        default: return "generic";
    }
}

const char* kernel_variant_name(KernelVariant v) {
    switch (v) {
        case KernelVariant::Auto: return "auto";
        case KernelVariant::SimtFp32: return "simt-fp32";
        case KernelVariant::Dp4aInt8: return "dp4a-int8";
        case KernelVariant::TuringLowSmem: return "turing";
        case KernelVariant::WmmaV5: return "wmma-v5";
        case KernelVariant::MmaV7: return "mma-v7";
        case KernelVariant::MmaV8Tile16: return "mma-v8-16x16";
        case KernelVariant::BlackwellTmaV9: return "bw-tma-v9";
        case KernelVariant::Fp8Qmma: return "fp8-qmma";
        default: return "unknown";
    }
}

const char* precision_name(Precision p) {
    if (p == Precision::FP8) return "fp8";
    if (p == Precision::INT8) return "int8";
    return "fp16";
}

KernelVariant parse_kernel_variant(const std::string& s) {
    const std::string k = to_lower(s);
    if (k.empty() || k == "auto") return KernelVariant::Auto;
    if (k == "simt-fp32" || k == "simt" || k == "gtx" || k == "pascal") return KernelVariant::SimtFp32;
    if (k == "dp4a-int8" || k == "dp4a" || k == "int8") return KernelVariant::Dp4aInt8;
    if (k == "turing" || k == "turing-low-smem" || k == "low-smem") return KernelVariant::TuringLowSmem;
    if (k == "wmma" || k == "wmma-v5" || k == "v5") return KernelVariant::WmmaV5;
    if (k == "mma" || k == "mma-v7" || k == "v7") return KernelVariant::MmaV7;
    if (k == "mma-v8" || k == "mma-v8-16x16" || k == "v8" || k == "16x16") return KernelVariant::MmaV8Tile16;
    if (k == "bw-tma-v9" || k == "bw-tma" || k == "tma" || k == "v9") return KernelVariant::BlackwellTmaV9;
    if (k == "fp8" || k == "fp8-qmma" || k == "qmma") return KernelVariant::Fp8Qmma;
    throw std::runtime_error(
        "Unknown kernel variant: " + s +
        " (expected auto|simt-fp32|dp4a-int8|turing|wmma-v5|mma-v7|mma-v8-16x16|bw-tma-v9|fp8-qmma)"
    );
}

Precision parse_precision(const std::string& s) {
    const std::string k = to_lower(s);
    if (k.empty() || k == "fp16" || k == "half") return Precision::FP16;
    if (k == "int8" || k == "dp4a" || k == "int8-dp4a") return Precision::INT8;
    if (k == "fp8" || k == "e4m3" || k == "fp8-e4m3") return Precision::FP8;
    throw std::runtime_error("Unknown precision: " + s + " (expected fp16|int8|fp8)");
}

KernelVariant resolve_kernel_variant(KernelVariant requested, const GpuInfo& info, Precision precision) {
    if (precision == Precision::INT8) {
        if (!info.has_dp4a) {
            throw std::runtime_error(
                "DP4A INT8 requires Pascal sm_61+ (cc >= 6.1); detected " + info.name +
                " (cc " + std::to_string(info.cc_major) + "." +
                std::to_string(info.cc_minor) + "). Use --precision fp16."
            );
        }
        if (requested == KernelVariant::Auto || requested == KernelVariant::Dp4aInt8) {
            return KernelVariant::Dp4aInt8;
        }
        throw std::runtime_error(
            std::string("Precision int8 requires kernel dp4a-int8 or auto, got ") +
            kernel_variant_name(requested)
        );
    }

    if (requested == KernelVariant::Dp4aInt8) {
        if (!info.has_dp4a) {
            throw std::runtime_error(
                "Kernel dp4a-int8 requires Pascal sm_61+ (cc >= 6.1); detected " + info.name +
                " (cc " + std::to_string(info.cc_major) + "." +
                std::to_string(info.cc_minor) + ")."
            );
        }
        return KernelVariant::Dp4aInt8;
    }

    if (precision == Precision::FP8) {
        if (!info.has_fp8_qmma) {
            throw std::runtime_error(
                "FP8 QMMA (e4m3) requires Ada Lovelace (sm_89) or Consumer Blackwell (sm_120+); "
                "detected " + info.name + " (cc " + std::to_string(info.cc_major) + "." +
                std::to_string(info.cc_minor) + "). Use --precision fp16."
            );
        }
        if (requested == KernelVariant::Auto || requested == KernelVariant::Fp8Qmma) {
            return KernelVariant::Fp8Qmma;
        }
        throw std::runtime_error(
            std::string("Precision fp8 requires kernel fp8-qmma or auto, got ") +
            kernel_variant_name(requested)
        );
    }

    if (requested == KernelVariant::Fp8Qmma) {
        if (!info.has_fp8_qmma) {
            throw std::runtime_error(
                "Kernel fp8-qmma requires Ada Lovelace (sm_89) or Consumer Blackwell (sm_120+); "
                "detected " + info.name + " (cc " + std::to_string(info.cc_major) + "." +
                std::to_string(info.cc_minor) + ")."
            );
        }
        return KernelVariant::Fp8Qmma;
    }

    if (requested == KernelVariant::Auto) return info.default_kernel;
    if (!info.has_tensor_cores) return KernelVariant::SimtFp32;
    if (requested == KernelVariant::SimtFp32) return KernelVariant::SimtFp32;
    if (requested == KernelVariant::BlackwellTmaV9 && !info.has_tma_stmatrix) {
        return info.has_mma_m16n8k16 ? KernelVariant::MmaV7 : KernelVariant::TuringLowSmem;
    }
    if ((requested == KernelVariant::MmaV7 || requested == KernelVariant::MmaV8Tile16) &&
        !info.has_mma_m16n8k16) {
        return KernelVariant::TuringLowSmem;
    }
    return requested;
}

int resolve_swizzle_log2(int requested, const GpuInfo& info) {
    if (requested < 0) return info.recommended_swizzle_log2;
    return std::max(0, std::min(requested, 6));
}

int resolve_band_height(int requested, const GpuInfo& info) {
    if (requested < 0) return info.recommended_band_height;
    return std::max(0, requested);
}

const char* compiled_cuda_archs_str() {
#ifdef ANIRES_COMPILED_CUDA_ARCHS
    return ANIRES_COMPILED_CUDA_ARCHS;
#else
    return "75;80;86;89;100;120";
#endif
}

GpuInfo detect_gpu_info(int device) {
    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess || count <= 0) {
        throw std::runtime_error(std::string("No CUDA device available: ") + cudaGetErrorString(err));
    }
    if (device < 0 || device >= count) {
        throw std::runtime_error("Invalid CUDA device index: " + std::to_string(device));
    }

    cudaDeviceProp prop{};
    err = cudaGetDeviceProperties(&prop, device);
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("cudaGetDeviceProperties failed: ") + cudaGetErrorString(err));
    }

    GpuInfo info;
    info.device_id = device;
    info.name = prop.name;
    info.cc_major = prop.major;
    info.cc_minor = prop.minor;
    info.sm_count = prop.multiProcessorCount;
    info.smem_per_sm_bytes = static_cast<int>(prop.sharedMemPerMultiprocessor);
    info.l2_bytes = prop.l2CacheSize;
    info.total_vram_bytes = prop.totalGlobalMem;

    int persist_max = 0;
    if (cudaDeviceGetAttribute(&persist_max, cudaDevAttrMaxPersistingL2CacheSize, device) == cudaSuccess) {
        info.persisting_l2_max_bytes = persist_max;
    } else {
        cudaGetLastError();
        info.persisting_l2_max_bytes = 0;
    }

    const int cc = info.cc_major * 10 + info.cc_minor;
    const std::string lower_name = to_lower(info.name);
    if (cc >= 100) {
        info.arch = GpuArch::Blackwell;
    } else if (cc == 89) {
        info.arch = GpuArch::Ada;
    } else if (cc >= 80 && cc < 90) {
        info.arch = GpuArch::Ampere;
    } else if (cc == 75) {
        info.arch = is_turing_non_tensor_sku(lower_name) ? GpuArch::TuringGtx : GpuArch::Turing;
    } else if (cc >= 60 && cc < 70) {
        info.arch = GpuArch::Pascal;
    } else {
        info.arch = GpuArch::Generic;
    }
    info.arch_name = gpu_arch_name(info.arch);

    info.has_tensor_cores = (cc >= 70 && info.arch != GpuArch::TuringGtx);
    info.has_dp4a = (cc >= 61);
    info.has_cp_async = (cc >= 80);
    info.has_mma_m16n8k16 = (cc >= 80);
    info.has_l2_persistence = (info.persisting_l2_max_bytes > 0 && cc >= 80);
    info.has_fp8_qmma = (cc == 89 || cc >= 120);
    info.has_tma_stmatrix = (cc >= 90);
    info.has_nvdec_av1 = (cc >= 80);
    info.has_nvenc_av1 = (cc == 89 || cc >= 100);
    info.has_nvenc_hevc_bframes = (cc >= 75 && !is_tu117_no_hevc_bframes(lower_name));
    info.recommended_band_height = compute_recommended_band_height(info.l2_bytes);

    info.recommended_nvenc_preset = "p4";
    switch (info.arch) {
        case GpuArch::Pascal:
        case GpuArch::TuringGtx:
            info.default_kernel = KernelVariant::SimtFp32;
            info.recommended_swizzle_log2 = 0;
            info.recommended_pool_size = 6;
            info.recommended_queue_depth = 3;
            break;
        case GpuArch::Turing:
            info.default_kernel = KernelVariant::TuringLowSmem;
            info.recommended_swizzle_log2 = 0;
            info.recommended_pool_size = 12;
            info.recommended_queue_depth = 6;
            break;
        case GpuArch::Ampere:
            info.default_kernel = KernelVariant::MmaV7;
            info.recommended_swizzle_log2 = 0;
            info.recommended_pool_size = 16;
            info.recommended_queue_depth = 8;
            break;
        case GpuArch::Ada:
            info.default_kernel = KernelVariant::MmaV8Tile16;
            info.recommended_swizzle_log2 = (info.l2_bytes >= 24 * 1024 * 1024) ? 4 : 3;
            info.recommended_pool_size = 24;
            info.recommended_queue_depth = 12;
            break;
        case GpuArch::Blackwell:
            info.default_kernel = KernelVariant::BlackwellTmaV9;
            info.recommended_swizzle_log2 = (info.l2_bytes >= 24 * 1024 * 1024) ? 4 : 3;
            info.recommended_pool_size = 32;
            info.recommended_queue_depth = 16;
            break;
        default:
            info.default_kernel = (cc >= 80) ? KernelVariant::WmmaV5 : KernelVariant::SimtFp32;
            info.recommended_swizzle_log2 = 0;
            info.recommended_pool_size = 16;
            info.recommended_queue_depth = 8;
            break;
    }

    // Tight VRAM scaling for 2-6 GB GPUs (GTX 1050/1060/1650/1660, RTX 2060/3050 laptops, etc.)
    const double vram_gib = static_cast<double>(info.total_vram_bytes) / (1024.0 * 1024.0 * 1024.0);
    if (vram_gib > 0.0 && vram_gib <= 3.5) {
        info.recommended_pool_size = std::min(info.recommended_pool_size, 4);
        info.recommended_queue_depth = std::min(info.recommended_queue_depth, 2);
        if (info.recommended_band_height == 0 || info.recommended_band_height > 128) {
            info.recommended_band_height = 128;
        }
    } else if (vram_gib > 3.5 && vram_gib <= 6.5) {
        info.recommended_pool_size = std::min(info.recommended_pool_size, 6);
        info.recommended_queue_depth = std::min(info.recommended_queue_depth, 3);
        if (info.recommended_band_height == 0 || info.recommended_band_height > 256) {
            info.recommended_band_height = 256;
        }
    }

    return info;
}

std::string gpu_info_to_json(const GpuInfo& info) {
    std::ostringstream os;
    os << "{\"device\":" << info.device_id
       << ",\"name\":\"" << escape_json(info.name) << "\""
       << ",\"cc\":\"" << info.cc_major << "." << info.cc_minor << "\""
       << ",\"arch\":\"" << info.arch_name << "\""
       << ",\"sm_count\":" << info.sm_count
       << ",\"smem_per_sm_bytes\":" << info.smem_per_sm_bytes
       << ",\"l2_bytes\":" << info.l2_bytes
       << ",\"persisting_l2_max_bytes\":" << info.persisting_l2_max_bytes
       << ",\"total_vram_mib\":" << (info.total_vram_bytes / (1024 * 1024))
       << ",\"has_tensor_cores\":" << (info.has_tensor_cores ? "true" : "false")
       << ",\"has_dp4a\":" << (info.has_dp4a ? "true" : "false")
       << ",\"has_cp_async\":" << (info.has_cp_async ? "true" : "false")
       << ",\"has_mma_m16n8k16\":" << (info.has_mma_m16n8k16 ? "true" : "false")
       << ",\"has_l2_persistence\":" << (info.has_l2_persistence ? "true" : "false")
       << ",\"has_fp8_qmma\":" << (info.has_fp8_qmma ? "true" : "false")
       << ",\"has_tma_stmatrix\":" << (info.has_tma_stmatrix ? "true" : "false")
       << ",\"has_nvdec_av1\":" << (info.has_nvdec_av1 ? "true" : "false")
       << ",\"has_nvenc_hevc_bframes\":" << (info.has_nvenc_hevc_bframes ? "true" : "false")
       << ",\"has_nvenc_av1\":" << (info.has_nvenc_av1 ? "true" : "false")
       << ",\"default_kernel\":\"" << kernel_variant_name(info.default_kernel) << "\""
       << ",\"recommended_swizzle_log2\":" << info.recommended_swizzle_log2
       << ",\"recommended_band_height\":" << info.recommended_band_height
       << ",\"recommended_pool_size\":" << info.recommended_pool_size
       << ",\"recommended_queue_depth\":" << info.recommended_queue_depth
       << ",\"recommended_nvenc_preset\":\"" << info.recommended_nvenc_preset << "\""
       << ",\"compiled_cuda_archs\":\"" << compiled_cuda_archs_str() << "\"}";
    return os.str();
}

}  // namespace anires
