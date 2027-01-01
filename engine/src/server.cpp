#include "anires/server.hpp"

#include <atomic>
#include <cctype>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <cuda_runtime.h>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#ifndef MSG_NOSIGNAL
#define MSG_NOSIGNAL 0
#endif
using socket_t = SOCKET;
constexpr socket_t INVALID_SOCK = INVALID_SOCKET;
inline void close_socket(socket_t s) { closesocket(s); }
#else
#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>
using socket_t = int;
constexpr socket_t INVALID_SOCK = -1;
inline void close_socket(socket_t s) { close(s); }
#endif

#include "anires/gpu_arch.hpp"
#include "anires/video_pipeline.hpp"

namespace anires {

namespace {

#ifdef _WIN32
struct WsaGuard {
    bool ok = false;
    WsaGuard() {
        WSADATA wsa{};
        ok = (WSAStartup(MAKEWORD(2, 2), &wsa) == 0);
    }
    ~WsaGuard() {
        if (ok) WSACleanup();
    }
};
#endif

std::atomic<bool> g_stop{false};
std::atomic<uint64_t> g_req_counter{0};

void handle_sig(int) { g_stop.store(true); }

std::string read_headers(socket_t fd, std::string& leftover) {
    std::string buf;
    char tmp[4096];
    while (buf.find("\r\n\r\n") == std::string::npos && buf.size() < 65536) {
        auto n = recv(fd, tmp, static_cast<int>(sizeof(tmp)), 0);
        if (n <= 0) break;
        buf.append(tmp, static_cast<size_t>(n));
    }
    auto pos = buf.find("\r\n\r\n");
    if (pos == std::string::npos) return "";
    leftover = buf.substr(pos + 4);
    return buf.substr(0, pos + 4);
}

int64_t parse_content_length(const std::string& hdr) {
    std::string lower = hdr;
    for (auto& c : lower) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    auto pos = lower.find("content-length:");
    if (pos == std::string::npos) return -1;
    pos += 15;
    while (pos < lower.size() && lower[pos] == ' ') ++pos;
    return std::stoll(lower.substr(pos));
}

bool send_all(socket_t fd, const void* data, size_t len) {
    const auto* p = static_cast<const char*>(data);
    while (len > 0) {
        auto n = send(fd, p, static_cast<int>(std::min<size_t>(len, 1 << 20)), MSG_NOSIGNAL);
        if (n <= 0) return false;
        p += n;
        len -= static_cast<size_t>(n);
    }
    return true;
}

void handle_client(socket_t client_fd, ModelBackend& backend, const ServerOptions& opts) {
    std::string leftover;
    std::string hdr = read_headers(client_fd, leftover);
    if (hdr.empty()) {
        close_socket(client_fd);
        return;
    }

    auto line_end = hdr.find("\r\n");
    std::string req_line = hdr.substr(0, line_end);

    if (req_line.rfind("GET /health", 0) == 0) {
        size_t free_b = 0, total_b = 0;
        cudaMemGetInfo(&free_b, &total_b);
        const GpuInfo gpu = detect_gpu_info(0);
        std::ostringstream body;
        body << "{\"status\":\"ok\",\"backend\":\"" << backend.name()
             << "\",\"gpu_name\":\"" << gpu.name
             << "\",\"gpu_arch\":\"" << gpu.arch_name
             << "\",\"cc\":\"" << gpu.cc_major << "." << gpu.cc_minor
             << "\",\"scale\":" << backend.scale()
             << ",\"workspace_mib\":" << (backend.workspace_bytes() / (1024.0 * 1024.0))
             << ",\"vram_free_mib\":" << (free_b / (1024.0 * 1024.0))
             << ",\"vram_total_mib\":" << (total_b / (1024.0 * 1024.0)) << "}\n";
        std::string b = body.str();
        std::ostringstream resp;
        resp << "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: "
             << b.size() << "\r\nConnection: close\r\n\r\n" << b;
        std::string r = resp.str();
        send_all(client_fd, r.data(), r.size());
        close_socket(client_fd);
        return;
    }

    if (req_line.rfind("POST /v1/upscale", 0) == 0) {
        const int64_t content_len = parse_content_length(hdr);
        const uint64_t req_id = ++g_req_counter;
        const auto tmp_dir = std::filesystem::temp_directory_path();
        const auto in_path = (tmp_dir / ("anires-req-in-" + std::to_string(req_id) + ".mkv")).string();
        const auto out_path = (tmp_dir / ("anires-req-out-" + std::to_string(req_id) + ".ts")).string();

        std::ofstream in_file(in_path, std::ios::binary | std::ios::trunc);
        if (!in_file) {
            const char* err = "HTTP/1.1 500 Internal Server Error\r\nConnection: close\r\n\r\n";
            send_all(client_fd, err, std::strlen(err));
            close_socket(client_fd);
            return;
        }

        int64_t received = 0;
        if (!leftover.empty()) {
            in_file.write(leftover.data(), static_cast<std::streamsize>(leftover.size()));
            received += static_cast<int64_t>(leftover.size());
        }
        char buf[65536];
        while (content_len < 0 || received < content_len) {
            size_t to_read = sizeof(buf);
            if (content_len >= 0 && content_len - received < static_cast<int64_t>(to_read)) {
                to_read = static_cast<size_t>(content_len - received);
            }
            auto n = recv(client_fd, buf, static_cast<int>(to_read), 0);
            if (n <= 0) break;
            in_file.write(buf, static_cast<std::streamsize>(n));
            received += n;
        }
        in_file.close();

        try {
            PipelineOptions popts;
            popts.input_path = in_path;
            popts.output_path = out_path;
            popts.output_format = "mpegts";
            popts.codec = opts.codec;
            popts.cq = opts.cq;
            popts.realtime = opts.realtime;
            popts.exact_cache = opts.exact_cache;
            popts.copy_audio = true;
            auto stats = run_video_pipeline(backend, popts);

            std::ifstream out_file(out_path, std::ios::binary | std::ios::ate);
            if (out_file) {
                const auto fsize = static_cast<int64_t>(out_file.tellg());
                out_file.seekg(0, std::ios::beg);
                std::ostringstream resp;
                resp << "HTTP/1.1 200 OK\r\nContent-Type: video/mp2t\r\nContent-Length: "
                     << fsize
                     << "\r\nX-AniRes-Frames: " << stats.frames
                     << "\r\nX-AniRes-FPS: " << stats.fps
                     << "\r\nConnection: close\r\n\r\n";
                std::string r = resp.str();
                send_all(client_fd, r.data(), r.size());
                while (out_file) {
                    out_file.read(buf, static_cast<std::streamsize>(sizeof(buf)));
                    const auto n = out_file.gcount();
                    if (n <= 0) break;
                    if (!send_all(client_fd, buf, static_cast<size_t>(n))) break;
                }
            }
        } catch (const std::exception& e) {
            std::string body = std::string("upscale error: ") + e.what() + "\n";
            std::ostringstream resp;
            resp << "HTTP/1.1 500 Internal Server Error\r\nContent-Length: "
                 << body.size() << "\r\nConnection: close\r\n\r\n" << body;
            std::string r = resp.str();
            send_all(client_fd, r.data(), r.size());
        }

        std::error_code ec;
        std::filesystem::remove(in_path, ec);
        std::filesystem::remove(out_path, ec);
        close_socket(client_fd);
        return;
    }

    const char* nf = "HTTP/1.1 404 Not Found\r\nContent-Length: 10\r\nConnection: close\r\n\r\nnot found\n";
    send_all(client_fd, nf, std::strlen(nf));
    close_socket(client_fd);
}

}  // namespace

void run_worker_server(ModelBackend& backend, const ServerOptions& opts) {
#ifdef _WIN32
    WsaGuard wsa;
    if (!wsa.ok) throw std::runtime_error("WSAStartup() failed");
#endif
    std::signal(SIGINT, handle_sig);
    std::signal(SIGTERM, handle_sig);

    socket_t srv = socket(AF_INET, SOCK_STREAM, 0);
    if (srv == INVALID_SOCK) throw std::runtime_error("socket() failed");
    int yes = 1;
    setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&yes), sizeof(yes));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(opts.port));
    if (inet_pton(AF_INET, opts.bind.c_str(), &addr.sin_addr) != 1) {
        close_socket(srv);
        throw std::runtime_error("Invalid bind address: " + opts.bind);
    }
    if (bind(srv, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
        close_socket(srv);
        throw std::runtime_error("bind() failed on " + opts.bind + ":" + std::to_string(opts.port));
    }
    if (listen(srv, 16) < 0) {
        close_socket(srv);
        throw std::runtime_error("listen() failed");
    }

    std::cout << "{\"status\":\"listening\",\"bind\":\"" << opts.bind
              << "\",\"port\":" << opts.port
              << ",\"backend\":\"" << backend.name()
              << "\",\"scale\":" << backend.scale() << "}" << std::endl;

    while (!g_stop.load()) {
        fd_set rfds;
        FD_ZERO(&rfds);
        FD_SET(srv, &rfds);
        timeval tv{0, 250000};
#ifdef _WIN32
        int sel = select(0, &rfds, nullptr, nullptr, &tv);
#else
        int sel = select(srv + 1, &rfds, nullptr, nullptr, &tv);
#endif
        if (sel <= 0) continue;
        sockaddr_in caddr{};
        socklen_t clen = sizeof(caddr);
        socket_t cfd = accept(srv, reinterpret_cast<sockaddr*>(&caddr), &clen);
        if (cfd == INVALID_SOCK) continue;
        handle_client(cfd, backend, opts);
    }
    close_socket(srv);
}

}  // namespace anires
