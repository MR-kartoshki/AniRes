#pragma once

#include <string>

#include "anires/backend.hpp"

namespace anires {

struct ServerOptions {
    std::string bind = "127.0.0.1";
    int port = 8765;
    std::string codec = "hevc_nvenc";
    int cq = 23;
    bool realtime = true;
    bool exact_cache = true;
};

// Lightweight POSIX HTTP worker for remote Jellyfin GPU upscaling.
// Endpoints:
//   GET  /health      -> JSON status + backend metadata + GPU memory
//   POST /v1/upscale  -> streams input video (pipe) and returns upscaled MPEG-TS stream
void run_worker_server(ModelBackend& backend, const ServerOptions& opts);

}  // namespace anires
