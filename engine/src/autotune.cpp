#include "anires/autotune.hpp"

#include <algorithm>
#include <cstdlib>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <vector>

#include "anires/native_backend.hpp"

namespace anires {

namespace {

std::string json_get_str(const std::string& line, const std::string& key) {
    const std::string needle = "\"" + key + "\":\"";
    auto pos = line.find(needle);
    if (pos == std::string::npos) return "";
    pos += needle.size();
    auto end = line.find('"', pos);
    if (end == std::string::npos) return "";
    return line.substr(pos, end - pos);
}

std::string json_get_raw(const std::string& line, const std::string& key) {
    const std::string needle = "\"" + key + "\":";
    auto pos = line.find(needle);
    if (pos == std::string::npos) return "";
    pos += needle.size();
    auto end = line.find_first_of(",}", pos);
    if (end == std::string::npos) return line.substr(pos);
    return line.substr(pos, end - pos);
}

double time_candidate(
    const std::string& model_path,
    int width,
    int height,
    Precision precision,
    KernelVariant kernel,
    int swizzle_log2,
    int band_height,
    bool l2_persist,
    __half* d_in,
    __half* d_out,
    cudaStream_t stream
) {
    NativeAniResBackend backend(
        model_path, 0, false, kernel, swizzle_log2, l2_persist, band_height, precision
    );
    // Warmup + graph capture
    for (int i = 0; i < 5; ++i) backend.infer_rgb_fp16(d_in, d_out, width, height, stream);
    cudaStreamSynchronize(stream);

    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    cudaEventCreate(&ev0);
    cudaEventCreate(&ev1);
    std::vector<float> times;
    times.reserve(15);
    for (int i = 0; i < 15; ++i) {
        cudaEventRecord(ev0, stream);
        backend.infer_rgb_fp16(d_in, d_out, width, height, stream);
        cudaEventRecord(ev1, stream);
        cudaEventSynchronize(ev1);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ev0, ev1);
        times.push_back(ms);
    }
    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    std::sort(times.begin(), times.end());
    return static_cast<double>(times[times.size() / 2]);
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

}  // namespace

std::string default_autotune_cache_path() {
    if (const char* env = std::getenv("ANIRES_TUNE_CACHE")) {
        if (*env != '\0') return std::string(env);
    }
    if (const char* xdg = std::getenv("XDG_CACHE_HOME")) {
        if (*xdg != '\0') return std::string(xdg) + "/anires/autotune-v1.json";
    }
    if (const char* home = std::getenv("HOME")) {
        if (*home != '\0') return std::string(home) + "/.cache/anires/autotune-v1.json";
    }
#ifdef _WIN32
    if (const char* local_app = std::getenv("LOCALAPPDATA")) {
        if (*local_app != '\0') return std::string(local_app) + "\\anires\\autotune-v1.json";
    }
    if (const char* profile = std::getenv("USERPROFILE")) {
        if (*profile != '\0') return std::string(profile) + "\\.cache\\anires\\autotune-v1.json";
    }
#endif
    return "./anires-autotune-v1.json";
}

std::string make_autotune_key(
    const GpuInfo& info, int scale, int width, int height, Precision precision
) {
    std::ostringstream os;
    os << info.name << "|cc=" << info.cc_major << "." << info.cc_minor
       << "|sm=" << info.sm_count
       << "|l2=" << info.l2_bytes
       << "|s=" << scale
       << "|" << width << "x" << height
       << "|" << precision_name(precision);
    return os.str();
}

std::string tune_config_to_json(const std::string& key, const TuneConfig& cfg) {
    std::ostringstream os;
    os << std::fixed << std::setprecision(3)
       << "{\"key\":\"" << escape_json(key) << "\""
       << ",\"kernel\":\"" << kernel_variant_name(cfg.kernel) << "\""
       << ",\"swizzle_log2\":" << cfg.swizzle_log2
       << ",\"band_height\":" << cfg.band_height
       << ",\"l2_persist\":" << (cfg.l2_persist ? "true" : "false")
       << ",\"median_ms\":" << cfg.median_ms << "}";
    return os.str();
}

bool load_autotune_entry(
    const std::string& cache_path,
    const std::string& key,
    TuneConfig& out
) {
    std::ifstream ifs(cache_path);
    if (!ifs) return false;
    std::string line;
    bool found = false;
    while (std::getline(ifs, line)) {
        if (json_get_str(line, "key") != key) continue;
        const std::string ks = json_get_str(line, "kernel");
        if (ks.empty()) continue;
        try {
            out.kernel = parse_kernel_variant(ks);
            out.swizzle_log2 = std::stoi(json_get_raw(line, "swizzle_log2"));
            out.band_height = std::stoi(json_get_raw(line, "band_height"));
            out.l2_persist = (json_get_raw(line, "l2_persist") == "true");
            out.median_ms = std::stod(json_get_raw(line, "median_ms"));
            found = true;
        } catch (...) {
            continue;
        }
    }
    return found;
}

bool save_autotune_entry(
    const std::string& cache_path,
    const std::string& key,
    const TuneConfig& cfg
) {
    std::filesystem::path p(cache_path);
    if (p.has_parent_path()) {
        std::error_code ec;
        std::filesystem::create_directories(p.parent_path(), ec);
    }

    std::vector<std::string> lines;
    {
        std::ifstream ifs(cache_path);
        std::string line;
        while (std::getline(ifs, line)) {
            if (line.empty()) continue;
            if (json_get_str(line, "key") == key) continue;
            lines.push_back(line);
        }
    }
    lines.push_back(tune_config_to_json(key, cfg));

    const std::string tmp_path = cache_path + ".tmp";
    {
        std::ofstream ofs(tmp_path, std::ios::trunc);
        if (!ofs) return false;
        for (const auto& l : lines) ofs << l << "\n";
        ofs.flush();
        if (!ofs) return false;
    }
    std::error_code ec;
    std::filesystem::rename(tmp_path, cache_path, ec);
    return !ec;
}

TuneConfig run_autotune(
    const std::string& model_path,
    int width,
    int height,
    Precision precision,
    const std::string& cache_path,
    bool force,
    bool verbose
) {
    const GpuInfo gpu = detect_gpu_info(0);
    const AsrModel meta = load_asr_model(model_path);
    const int scale = static_cast<int>(meta.scale());
    const std::string key = make_autotune_key(gpu, scale, width, height, precision);

    if (!force) {
        TuneConfig cached;
        if (load_autotune_entry(cache_path, key, cached)) {
            return cached;
        }
    }

    const size_t in_bytes = static_cast<size_t>(3) * width * height * sizeof(__half);
    const size_t out_bytes = static_cast<size_t>(3) * (width * scale) * (height * scale) * sizeof(__half);
    __half *d_in = nullptr, *d_out = nullptr;
    if (cudaMalloc(&d_in, in_bytes) != cudaSuccess || cudaMalloc(&d_out, out_bytes) != cudaSuccess) {
        if (d_in) cudaFree(d_in);
        if (d_out) cudaFree(d_out);
        throw std::runtime_error("cudaMalloc failed during autotune");
    }
    cudaMemset(d_in, 0x38, in_bytes);
    cudaStream_t stream = nullptr;
    cudaStreamCreate(&stream);

    std::vector<KernelVariant> kernels;
    if (precision == Precision::INT8) {
        if (!gpu.has_dp4a) {
            cudaStreamDestroy(stream);
            cudaFree(d_in);
            cudaFree(d_out);
            throw std::runtime_error("INT8 DP4A autotune requires Pascal sm_61+ (cc >= 6.1)");
        }
        kernels = {KernelVariant::Dp4aInt8};
    } else if (precision == Precision::FP8) {
        if (!gpu.has_fp8_qmma) {
            cudaStreamDestroy(stream);
            cudaFree(d_in);
            cudaFree(d_out);
            throw std::runtime_error("FP8 autotune requires Ada (sm_89) or Consumer Blackwell (sm_120+)");
        }
        kernels = {KernelVariant::Fp8Qmma};
    } else if (!gpu.has_tensor_cores) {
        kernels.push_back(KernelVariant::SimtFp32);
    } else {
        kernels.push_back(KernelVariant::TuringLowSmem);
        kernels.push_back(KernelVariant::WmmaV5);
        if (gpu.has_mma_m16n8k16) {
            kernels.push_back(KernelVariant::MmaV7);
            kernels.push_back(KernelVariant::MmaV8Tile16);
        }
        if (gpu.has_tma_stmatrix) {
            kernels.push_back(KernelVariant::BlackwellTmaV9);
        }
    }

    struct Cand { KernelVariant k; double ms; };
    std::vector<Cand> phase_a;
    TuneConfig best;
    best.median_ms = 1e30;

    for (KernelVariant k : kernels) {
        const double ms = time_candidate(
            model_path, width, height, precision, k, 0, 0, gpu.has_l2_persistence, d_in, d_out, stream
        );
        phase_a.push_back({k, ms});
        if (verbose) {
            std::cerr << "[tune:A] kernel=" << kernel_variant_name(k)
                      << " sw=0 band=0 l2=" << (gpu.has_l2_persistence ? 1 : 0)
                      << " -> " << std::fixed << std::setprecision(2) << ms << " ms\n";
        }
        if (ms < best.median_ms) {
            best = {k, 0, 0, gpu.has_l2_persistence, ms};
        }
    }

    std::sort(phase_a.begin(), phase_a.end(), [](const Cand& a, const Cand& b) {
        return a.ms < b.ms;
    });
    const size_t top_n = std::min<size_t>(2, phase_a.size());
    const std::vector<int> swizzles = {0, 3, 4};
    const std::vector<int> bands = (gpu.l2_bytes >= 24 * 1024 * 1024)
        ? std::vector<int>{0, 96, 128, 192}
        : std::vector<int>{0, 128};
    const std::vector<bool> l2_opts = gpu.has_l2_persistence
        ? std::vector<bool>{true, false}
        : std::vector<bool>{false};

    for (size_t i = 0; i < top_n; ++i) {
        const KernelVariant k = phase_a[i].k;
        for (int sw : swizzles) {
            for (int bh : bands) {
                if (bh >= height) continue;
                for (bool l2 : l2_opts) {
                    if (sw == 0 && bh == 0 && l2 == gpu.has_l2_persistence) continue;
                    const double ms = time_candidate(
                        model_path, width, height, precision, k, sw, bh, l2, d_in, d_out, stream
                    );
                    if (verbose) {
                        std::cerr << "[tune:B] kernel=" << kernel_variant_name(k)
                                  << " sw=" << sw << " band=" << bh
                                  << " l2=" << (l2 ? 1 : 0)
                                  << " -> " << std::fixed << std::setprecision(2) << ms << " ms\n";
                    }
                    if (ms < best.median_ms) {
                        best = {k, sw, bh, l2, ms};
                    }
                }
            }
        }
    }

    cudaStreamDestroy(stream);
    cudaFree(d_in);
    cudaFree(d_out);

    save_autotune_entry(cache_path, key, best);
    return best;
}

}  // namespace anires
