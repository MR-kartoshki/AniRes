#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#ifdef _WIN32
#include <io.h>
#else
#include <unistd.h>
#endif
#include <vector>

#include "anires/autotune.hpp"
#include "anires/gpu_arch.hpp"
#include "anires/native_backend.hpp"
#include "anires/server.hpp"
#include "anires/v2_backend.hpp"
#include "anires/video_pipeline.hpp"

namespace {

void print_usage() {
    std::cerr <<
        "Usage:\n"
        "  anires info\n"
        "  anires membench [--size-mb N]\n"
        "  anires tune    --model <m.asr> [--size WxH] [--precision fp16|int8|fp8] [--force] [--tune-cache PATH]\n"
        "  anires upscale --model <m.asr> [--target-size WxH] [--kernel auto|simt-fp32|dp4a-int8|turing|wmma-v5|mma-v7|mma-v8-16x16|bw-tma-v9|fp8-qmma] [--swizzle auto|0|2|3|4] [--band-height auto|0|N] [--precision fp16|int8|fp8] [--autotune] [options] <input> <output>\n"
        "  anires bench   --model <m.asr> [--size WxH] [--frames N] [--macro-tile M] [--kernel ...] [--swizzle ...] [--band-height ...] [--precision fp16|int8|fp8] [--no-l2-persist] [--autotune] [--tune-cache PATH]\n"
        "  anires verify  --model <m.asr> --ref-in <in.f16> --ref-out <out.f16> --size WxH [--macro-tile M] [--kernel ...] [--swizzle ...] [--band-height ...] [--precision fp16|int8|fp8]\n"
        "  anires serve   --model <m.asr> [--bind IP] [--port PORT] [--codec hevc_nvenc] [--cq 23] [--kernel ...] [--swizzle ...] [--band-height ...] [--precision fp16|int8|fp8]\n";
}

std::pair<int, int> parse_size(const std::string& s) {
    auto x = s.find('x');
    if (x == std::string::npos) x = s.find('X');
    if (x == std::string::npos) throw std::runtime_error("Expected WxH size: " + s);
    return {std::stoi(s.substr(0, x)), std::stoi(s.substr(x + 1))};
}

std::vector<__half> read_f16(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) throw std::runtime_error("Cannot open " + path);
    auto bytes = static_cast<size_t>(ifs.tellg());
    ifs.seekg(0, std::ios::beg);
    std::vector<__half> data(bytes / sizeof(__half));
    ifs.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(bytes));
    return data;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        print_usage();
        return 1;
    }
    std::string cmd = argv[1];
    std::string model_path;
    std::string size_str = "1920x1080";
    std::string ref_in, ref_out;
    int frames = 60;
    int membench_mb = 64;
    int macro_tile = 0;
    bool mega_block = false;
    int progress_override = -1;
    anires::KernelVariant kernel_override = anires::KernelVariant::Auto;
    int swizzle_override = -1;
    int band_height_override = -1;
    anires::Precision precision = anires::Precision::FP16;
    bool l2_persist = true;
    bool l2_explicit = false;
    bool force_tune = false;
    bool run_autotune_flag = false;
    std::string tune_cache_path = anires::default_autotune_cache_path();
    anires::PipelineOptions popts;
    anires::ServerOptions sopts;
    std::vector<std::string> positional;

    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error("Missing value for " + a);
            return argv[++i];
        };
        if (a == "--model") model_path = next();
        else if (a == "--size") size_str = next();
        else if (a == "--frames") frames = std::stoi(next());
        else if (a == "--size-mb") membench_mb = std::max(1, std::stoi(next()));
        else if (a == "--macro-tile") macro_tile = std::stoi(next());
        else if (a == "--mega-block") mega_block = true;
        else if (a == "--no-mega") mega_block = false;
        else if (a == "--kernel") kernel_override = anires::parse_kernel_variant(next());
        else if (a == "--precision") precision = anires::parse_precision(next());
        else if (a == "--swizzle") {
            std::string sv = next();
            swizzle_override = (sv == "auto") ? -1 : std::stoi(sv);
        }
        else if (a == "--band-height") {
            std::string bv = next();
            band_height_override = (bv == "auto") ? -1 : std::stoi(bv);
        }
        else if (a == "--l2-persist") { l2_persist = true; l2_explicit = true; }
        else if (a == "--no-l2-persist") { l2_persist = false; l2_explicit = true; }
        else if (a == "--autotune") run_autotune_flag = true;
        else if (a == "--force") force_tune = true;
        else if (a == "--tune-cache") tune_cache_path = next();
        else if (a == "--ref-in") ref_in = next();
        else if (a == "--ref-out") ref_out = next();
        else if (a == "--codec") { popts.codec = next(); sopts.codec = popts.codec; }
        else if (a == "--cq") { popts.cq = std::stoi(next()); sopts.cq = popts.cq; }
        else if (a == "--preset") popts.preset = next();
        else if (a == "--bf") popts.bframes = std::stoi(next());
        else if (a == "--profile") popts.profile = true;
        else if (a == "--format") popts.output_format = next();
        else if (a == "--target-size") {
            auto [tw, th] = parse_size(next());
            popts.target_width = tw;
            popts.target_height = th;
        }
        else if (a == "--width") popts.target_width = std::stoi(next());
        else if (a == "--height") popts.target_height = std::stoi(next());
        else if (a == "--realtime") { popts.realtime = true; sopts.realtime = true; }
        else if (a == "--no-cache") { popts.exact_cache = false; sopts.exact_cache = false; }
        else if (a == "--exact-cache") { popts.exact_cache = true; sopts.exact_cache = true; }
        else if (a == "--progress") progress_override = 1;
        else if (a == "--no-progress") progress_override = 0;
        else if (a == "--no-audio") popts.copy_audio = false;
        else if (a == "--bt709") popts.bt709_override = 1;
        else if (a == "--bt601") popts.bt709_override = 0;
        else if (a == "--bind") sopts.bind = next();
        else if (a == "--port") sopts.port = std::stoi(next());
        else if (a == "-h" || a == "--help") { print_usage(); return 0; }
        else positional.push_back(a);
    }

    try {
        if (cmd == "info") {
            std::cout << anires::gpu_info_to_json(anires::detect_gpu_info(0)) << "\n";
            return 0;
        }
        if (cmd == "membench") {
            auto gpu = anires::detect_gpu_info(0);
            const size_t buf_bytes = static_cast<size_t>(membench_mb) * 1024ull * 1024ull;
            void *d_src = nullptr, *d_dst = nullptr;
            if (cudaMalloc(&d_src, buf_bytes) != cudaSuccess || cudaMalloc(&d_dst, buf_bytes) != cudaSuccess) {
                if (d_src) cudaFree(d_src);
                if (d_dst) cudaFree(d_dst);
                throw std::runtime_error("cudaMalloc failed during membench");
            }
            cudaMemset(d_src, 0x5A, buf_bytes);
            cudaStream_t stream = nullptr;
            cudaStreamCreate(&stream);
            for (int i = 0; i < 5; ++i) cudaMemcpyAsync(d_dst, d_src, buf_bytes, cudaMemcpyDeviceToDevice, stream);
            cudaStreamSynchronize(stream);
            cudaEvent_t ev0, ev1;
            cudaEventCreate(&ev0);
            cudaEventCreate(&ev1);
            constexpr int ITERS = 20;
            cudaEventRecord(ev0, stream);
            for (int i = 0; i < ITERS; ++i) cudaMemcpyAsync(d_dst, d_src, buf_bytes, cudaMemcpyDeviceToDevice, stream);
            cudaEventRecord(ev1, stream);
            cudaEventSynchronize(ev1);
            float total_ms = 0.0f;
            cudaEventElapsedTime(&total_ms, ev0, ev1);
            const double avg_s = (total_ms / ITERS) * 1e-3;
            const double bw_gbps = (2.0 * static_cast<double>(buf_bytes)) / std::max(avg_s, 1e-9) / 1e9;
            size_t free_b = 0, total_b = 0;
            cudaMemGetInfo(&free_b, &total_b);
            std::cout << std::fixed << std::setprecision(2)
                      << "{\"gpu_name\":\"" << gpu.name
                      << "\",\"buffer_mib\":" << membench_mb
                      << ",\"bandwidth_gbps\":" << bw_gbps
                      << ",\"free_vram_mib\":" << (free_b / (1024.0 * 1024.0))
                      << ",\"total_vram_mib\":" << (total_b / (1024.0 * 1024.0)) << "}\n";
            cudaEventDestroy(ev0);
            cudaEventDestroy(ev1);
            cudaStreamDestroy(stream);
            cudaFree(d_src);
            cudaFree(d_dst);
            return 0;
        }
        if (cmd == "-h" || cmd == "--help") {
            print_usage();
            return 0;
        }
        if (model_path.empty()) throw std::runtime_error("--model is required");

        if (cmd == "tune") {
            auto [tw, th] = parse_size(size_str);
            auto gpu = anires::detect_gpu_info(0);
            auto meta = anires::load_asr_model(model_path);
            auto key = anires::make_autotune_key(gpu, static_cast<int>(meta.scale()), tw, th, precision);
            auto cfg = anires::run_autotune(model_path, tw, th, precision, tune_cache_path, force_tune, true);
            std::cout << anires::tune_config_to_json(key, cfg) << "\n";
            return 0;
        }

        auto meta_peek = anires::load_asr_model(model_path);
        std::unique_ptr<anires::ModelBackend> backend_ptr;
        anires::NativeAniResBackend* v1_raw = nullptr;
        anires::NativeAniResV2Backend* v2_raw = nullptr;
        if (meta_peek.is_v2) {
            auto v2b = std::make_unique<anires::NativeAniResV2Backend>(model_path, kernel_override, precision);
            v2_raw = v2b.get();
            backend_ptr = std::move(v2b);
        } else {
            // Auto-apply cached autotune result when user leaves kernel/swizzle/band-height on auto.
            if ((kernel_override == anires::KernelVariant::Auto) &&
                swizzle_override < 0 && band_height_override < 0 && macro_tile == 0) {
                auto gpu = anires::detect_gpu_info(0);
                auto [tw, th] = parse_size(size_str);
                auto key = anires::make_autotune_key(gpu, static_cast<int>(meta_peek.scale()), tw, th, precision);
                anires::TuneConfig tc;
                if (run_autotune_flag) {
                    tc = anires::run_autotune(model_path, tw, th, precision, tune_cache_path, force_tune, true);
                    kernel_override = tc.kernel;
                    swizzle_override = tc.swizzle_log2;
                    band_height_override = tc.band_height;
                    if (!l2_explicit) l2_persist = tc.l2_persist;
                } else if (cmd == "bench" && anires::load_autotune_entry(tune_cache_path, key, tc)) {
                    kernel_override = tc.kernel;
                    swizzle_override = tc.swizzle_log2;
                    band_height_override = tc.band_height;
                    if (!l2_explicit) l2_persist = tc.l2_persist;
                }
            }
            auto v1b = std::make_unique<anires::NativeAniResBackend>(
                model_path, macro_tile, mega_block, kernel_override, swizzle_override,
                l2_persist, band_height_override, precision
            );
            v1_raw = v1b.get();
            backend_ptr = std::move(v1b);
        }
        anires::ModelBackend& backend = *backend_ptr;
        const auto& active_gpu = v1_raw ? v1_raw->gpu_info() : v2_raw->gpu_info();
        const auto& active_model = v1_raw ? v1_raw->model() : v2_raw->model();
        const std::string active_kname = v1_raw ? anires::kernel_variant_name(v1_raw->active_kernel())
                                                : anires::kernel_variant_name(v2_raw->active_kernel());
        const std::string active_pname = v1_raw ? anires::precision_name(v1_raw->active_precision())
                                                : anires::precision_name(v2_raw->active_precision());
        const int active_sw = v1_raw ? v1_raw->active_swizzle_log2() : 0;
        const int active_bh = v1_raw ? v1_raw->active_band_height() : 0;
        const bool active_l2 = v1_raw ? v1_raw->l2_persist_enabled() : false;

        if (cmd == "verify") {
            auto [w, h] = parse_size(size_str);
            const int s = backend.scale();
            auto h_in = read_f16(ref_in);
            auto h_ref = read_f16(ref_out);
            const size_t in_n = static_cast<size_t>(3) * w * h;
            const size_t out_n = static_cast<size_t>(3) * (w * s) * (h * s);
            if (h_in.size() != in_n || h_ref.size() != out_n) {
                throw std::runtime_error("Reference tensor size mismatch");
            }
            __half *d_in = nullptr, *d_out = nullptr;
            cudaMalloc(&d_in, in_n * sizeof(__half));
            cudaMalloc(&d_out, out_n * sizeof(__half));
            cudaMemcpy(d_in, h_in.data(), in_n * sizeof(__half), cudaMemcpyHostToDevice);
            cudaStream_t stream = nullptr;
            cudaStreamCreate(&stream);
            backend.infer_rgb_fp16(d_in, d_out, w, h, stream);
            cudaStreamSynchronize(stream);
            std::vector<__half> h_out(out_n);
            cudaMemcpy(h_out.data(), d_out, out_n * sizeof(__half), cudaMemcpyDeviceToHost);
            double max_d = 0.0, sum_d = 0.0, mse = 0.0;
            for (size_t i = 0; i < out_n; ++i) {
                double d = static_cast<double>(__half2float(h_out[i])) - static_cast<double>(__half2float(h_ref[i]));
                double ad = std::abs(d);
                if (ad > max_d) max_d = ad;
                sum_d += ad;
                mse += d * d;
            }
            mse /= static_cast<double>(out_n);
            double mean_d = sum_d / static_cast<double>(out_n);
            double psnr = -10.0 * std::log10(std::max(mse, 1e-12));
            std::cout << std::fixed << std::setprecision(6)
                      << "{\"backend\":\"" << backend.name()
                      << "\",\"gpu_name\":\"" << active_gpu.name
                      << "\",\"gpu_arch\":\"" << active_gpu.arch_name
                      << "\",\"cc\":\"" << active_gpu.cc_major << "." << active_gpu.cc_minor
                      << "\",\"kernel\":\"" << active_kname
                      << "\",\"precision\":\"" << active_pname
                      << "\",\"swizzle_log2\":" << active_sw
                      << ",\"band_height\":" << active_bh
                      << ",\"l2_persist\":" << (active_l2 ? "true" : "false")
                      << ",\"scale\":" << s
                      << ",\"macro_tile\":" << macro_tile
                      << ",\"max_diff\":" << max_d
                      << ",\"mean_diff\":" << mean_d
                      << ",\"psnr_db\":" << std::setprecision(2) << psnr << "}\n";
            cudaStreamDestroy(stream);
            cudaFree(d_in);
            cudaFree(d_out);
            const auto active_prec = v1_raw ? v1_raw->active_precision() : v2_raw->active_precision();
            const double thresh = (active_prec == anires::Precision::FP8) ? 35.0
                                : (active_prec == anires::Precision::INT8) ? 38.0
                                : 60.0;
            return (psnr >= thresh) ? 0 : 2;
        }

        if (cmd == "bench") {
            auto [w, h] = parse_size(size_str);
            const int s = backend.scale();
            const size_t in_bytes = static_cast<size_t>(3) * w * h * sizeof(__half);
            const size_t out_bytes = static_cast<size_t>(3) * (w * s) * (h * s) * sizeof(__half);
            __half *d_in = nullptr, *d_out = nullptr;
            cudaMalloc(&d_in, in_bytes);
            cudaMalloc(&d_out, out_bytes);
            cudaMemset(d_in, 0x38, in_bytes);
            cudaStream_t stream = nullptr;
            cudaStreamCreate(&stream);

            for (int i = 0; i < 10; ++i) backend.infer_rgb_fp16(d_in, d_out, w, h, stream);
            cudaStreamSynchronize(stream);

            std::vector<float> times;
            times.reserve(frames);
            cudaEvent_t ev0, ev1;
            cudaEventCreate(&ev0);
            cudaEventCreate(&ev1);
            for (int i = 0; i < frames; ++i) {
                cudaEventRecord(ev0, stream);
                backend.infer_rgb_fp16(d_in, d_out, w, h, stream);
                cudaEventRecord(ev1, stream);
                cudaEventSynchronize(ev1);
                float ms = 0.0f;
                cudaEventElapsedTime(&ms, ev0, ev1);
                times.push_back(ms);
            }
            std::sort(times.begin(), times.end());
            float min_ms = times.front();
            float med = times[times.size() / 2];
            float p95 = times[std::min(times.size() - 1, static_cast<size_t>(0.95 * times.size()))];
            float p99 = times[std::min(times.size() - 1, static_cast<size_t>(0.99 * times.size()))];
            float max_ms = times.back();
            const double px = static_cast<double>(w) * h;
            const double c = active_model.width();
            const double e = active_model.expand();
            const double blk = active_model.blocks();
            const double flops = active_model.is_v2
                ? (px * 0.25) * 2.0 * (9.0 * 12.0 * c + blk * (2.0 * 9.0 * c * e + c * c) + 9.0 * c * 3.0 * (4.0 * s * s))
                : px * 2.0 * (9.0 * 3.0 * c + blk * (3.0 * 9.0 * c * c + c * c) + 9.0 * c * (3.0 * s * s));
            const double tflops = flops / (med * 1e-3) / 1e12;
            size_t free_b = 0, total_b = 0;
            cudaMemGetInfo(&free_b, &total_b);

            std::cout << std::fixed << std::setprecision(2)
                      << "{\"backend\":\"" << backend.name()
                      << "\",\"gpu_name\":\"" << active_gpu.name
                      << "\",\"gpu_arch\":\"" << active_gpu.arch_name
                      << "\",\"cc\":\"" << active_gpu.cc_major << "." << active_gpu.cc_minor
                      << "\",\"kernel\":\"" << active_kname
                      << "\",\"precision\":\"" << active_pname
                      << "\",\"swizzle_log2\":" << active_sw
                      << ",\"band_height\":" << active_bh
                      << ",\"l2_persist\":" << (active_l2 ? "true" : "false")
                      << ",\"size\":\"" << w << "x" << h
                      << "\",\"scale\":" << s
                      << ",\"macro_tile\":" << macro_tile
                      << ",\"min_ms\":" << min_ms
                      << ",\"median_ms\":" << med
                      << ",\"p95_ms\":" << p95
                      << ",\"p99_ms\":" << p99
                      << ",\"max_ms\":" << max_ms
                      << ",\"fps\":" << (1000.0 / med)
                      << ",\"tflops\":" << tflops
                      << ",\"workspace_mib\":" << (backend.workspace_bytes() / (1024.0 * 1024.0))
                      << ",\"vram_used_mib\":" << ((total_b - free_b) / (1024.0 * 1024.0)) << "}\n";

            cudaEventDestroy(ev0);
            cudaEventDestroy(ev1);
            cudaStreamDestroy(stream);
            cudaFree(d_in);
            cudaFree(d_out);
            return 0;
        }

        if (cmd == "upscale") {
            if (positional.size() != 2) throw std::runtime_error("upscale requires <input> <output>");
            popts.input_path = positional[0];
            popts.output_path = positional[1];
#ifdef _WIN32
            popts.progress = (progress_override == 1) || (progress_override == -1 && _isatty(_fileno(stderr)));
#else
            popts.progress = (progress_override == 1) || (progress_override == -1 && isatty(STDERR_FILENO));
#endif
            auto st = anires::run_video_pipeline(backend, popts);
            std::cout << std::fixed << std::setprecision(2)
                      << "{\"frames\":" << st.frames
                      << ",\"cache_hits\":" << st.cache_hits
                      << ",\"seconds\":" << st.seconds
                      << ",\"fps\":" << st.fps
                      << ",\"in\":\"" << st.in_width << "x" << st.in_height
                      << "\",\"out\":\"" << st.out_width << "x" << st.out_height << "\""
                      << ",\"passes\":" << st.infer_passes
                      << ",\"gpu_resize\":" << (st.used_gpu_resize ? "true" : "false")
                      << ",\"hw_decode\":" << (st.used_hw_decode ? "true" : "false")
                      << ",\"p010\":" << (st.is_p010 ? "true" : "false")
                      << ",\"bt709\":" << (st.bt709 ? "true" : "false") << "}\n";
            return 0;
        }

        if (cmd == "serve") {
            anires::run_worker_server(backend, sopts);
            return 0;
        }

        print_usage();
        return 1;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}
