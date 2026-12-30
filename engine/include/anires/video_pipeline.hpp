#pragma once

#include <cstdint>
#include <string>

#include "anires/backend.hpp"

namespace anires {

struct PipelineOptions {
    std::string input_path;          // file path or "-" for stdin
    std::string output_path;         // file path or "-" for stdout
    std::string output_format;       // optional override, e.g. "mpegts", "mp4", "matroska"
    std::string codec = "hevc_nvenc";
    int cq = 23;
    std::string preset = "p4";
    int bframes = -1;                // -1 = auto (0 if realtime, 3 otherwise)
    int target_width = 0;            // 0 = native in_width * scale
    int target_height = 0;           // 0 = native in_height * scale
    bool realtime = false;           // low-latency streaming profile (bf=0, p4, ull)
    bool exact_cache = true;         // skip GPU inference on byte-identical NV12/P010 frames
    bool copy_audio = true;          // passthrough audio/subtitle/attachment streams
    int bt709_override = -1;         // -1=auto, 0=bt601, 1=bt709
    bool progress = false;           // emit live stderr progress bar & ETA
    bool profile = false;            // print per-stage timing breakdown to stderr
};

struct PipelineStats {
    int64_t frames = 0;
    int64_t cache_hits = 0;
    double seconds = 0.0;
    double fps = 0.0;
    int in_width = 0;
    int in_height = 0;
    int out_width = 0;
    int out_height = 0;
    int infer_passes = 1;
    bool used_hw_decode = false;
    bool used_gpu_resize = false;
    bool is_p010 = false;
    bool bt709 = false;
};

PipelineStats run_video_pipeline(ModelBackend& backend, const PipelineOptions& opts);

}  // namespace anires
