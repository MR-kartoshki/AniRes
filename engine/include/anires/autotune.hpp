#pragma once

#include <string>

#include "anires/gpu_arch.hpp"

namespace anires {

struct TuneConfig {
    KernelVariant kernel = KernelVariant::MmaV7;
    int swizzle_log2 = 0;
    int band_height = 0;
    bool l2_persist = true;
    double median_ms = 0.0;
};

std::string default_autotune_cache_path();
std::string make_autotune_key(
    const GpuInfo& info, int scale, int width, int height, Precision precision
);

// Returns true and fills `out` if a cached entry exists for the given key.
bool load_autotune_entry(
    const std::string& cache_path,
    const std::string& key,
    TuneConfig& out
);

// Atomically saves/updates a single entry in the JSON-lines cache file.
bool save_autotune_entry(
    const std::string& cache_path,
    const std::string& key,
    const TuneConfig& cfg
);

// Two-phase on-device autotuner (5 warmup + 15 timed iterations per candidate).
TuneConfig run_autotune(
    const std::string& model_path,
    int width,
    int height,
    Precision precision,
    const std::string& cache_path,
    bool force = false,
    bool verbose = false
);

std::string tune_config_to_json(const std::string& key, const TuneConfig& cfg);

}  // namespace anires
