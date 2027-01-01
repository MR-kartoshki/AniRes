#include "anires/gpu_arch.hpp"
#include "anires/video_pipeline.hpp"

#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cuda.h>
#include <cuda_runtime.h>
#include <deque>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/hwcontext.h>
#include <libavutil/hwcontext_cuda.h>
#include <libavutil/opt.h>
#include <libavutil/pixdesc.h>
#include <libswscale/swscale.h>
}

#include "kernels/kernels.hpp"

namespace anires {

namespace {

std::string av_err(int code) {
    char buf[AV_ERROR_MAX_STRING_SIZE]{};
    av_strerror(code, buf, sizeof(buf));
    return std::string(buf);
}

template <typename T>
class BoundedQueue {
public:
    explicit BoundedQueue(size_t cap) : cap_(cap) {}

    bool push(T item) {
        std::unique_lock<std::mutex> lk(mu_);
        cv_full_.wait(lk, [&] { return closed_ || q_.size() < cap_; });
        if (closed_) return false;
        q_.push_back(std::move(item));
        cv_empty_.notify_one();
        return true;
    }

    bool pop(T& out) {
        std::unique_lock<std::mutex> lk(mu_);
        cv_empty_.wait(lk, [&] { return closed_ || !q_.empty(); });
        if (q_.empty()) return false;
        out = std::move(q_.front());
        q_.pop_front();
        cv_full_.notify_one();
        return true;
    }

    void close() {
        std::lock_guard<std::mutex> lk(mu_);
        closed_ = true;
        cv_empty_.notify_all();
        cv_full_.notify_all();
    }

private:
    size_t cap_;
    std::mutex mu_;
    std::condition_variable cv_empty_;
    std::condition_variable cv_full_;
    std::deque<T> q_;
    bool closed_ = false;
};

struct FrameItem {
    AVFrame* frame = nullptr;
    int64_t pts = AV_NOPTS_VALUE;
    int64_t duration = 0;
    cudaEvent_t ready_ev = nullptr;
};

enum AVPixelFormat get_cuda_format(AVCodecContext* /*ctx*/, const enum AVPixelFormat* pix_fmts) {
    for (const auto* p = pix_fmts; *p != AV_PIX_FMT_NONE; ++p) {
        if (*p == AV_PIX_FMT_CUDA) return *p;
    }
    return AV_PIX_FMT_NONE;
}

AVBufferRef* create_shared_cuda_device() {
    // Ensure CUDA runtime primary context is initialized before FFmpeg binds to it.
    cudaFree(0);
    CUcontext cu_ctx = nullptr;
    if (cuCtxGetCurrent(&cu_ctx) != CUDA_SUCCESS || !cu_ctx) {
        throw std::runtime_error("No active CUDA context");
    }
    AVBufferRef* hw_ref = av_hwdevice_ctx_alloc(AV_HWDEVICE_TYPE_CUDA);
    if (!hw_ref) throw std::runtime_error("av_hwdevice_ctx_alloc failed");
    auto* hw_ctx = reinterpret_cast<AVHWDeviceContext*>(hw_ref->data);
    auto* cuda_ctx = reinterpret_cast<AVCUDADeviceContext*>(hw_ctx->hwctx);
    cuda_ctx->cuda_ctx = cu_ctx;
    cuda_ctx->stream = nullptr;
    int err = av_hwdevice_ctx_init(hw_ref);
    if (err < 0) {
        av_buffer_unref(&hw_ref);
        throw std::runtime_error("av_hwdevice_ctx_init failed: " + av_err(err));
    }
    return hw_ref;
}

bool detect_bt709(const AVCodecParameters* par, int width, int height, int override_flag) {
    if (override_flag == 0) return false;
    if (override_flag == 1) return true;
    if (par->color_space == AVCOL_SPC_BT709) return true;
    if (par->color_space == AVCOL_SPC_SMPTE170M || par->color_space == AVCOL_SPC_BT470BG) return false;
    return width >= 1280 || height >= 720;
}

bool is_mp4_like_muxer(const AVOutputFormat* ofmt) {
    if (!ofmt || !ofmt->name) return false;
    std::string name(ofmt->name);
    return name.find("mp4") != std::string::npos ||
           name.find("mov") != std::string::npos ||
           name.find("ipod") != std::string::npos;
}

void format_hms(double seconds, char* buf, size_t n) {
    if (seconds < 0.0 || !std::isfinite(seconds)) seconds = 0.0;
    const int64_t total = static_cast<int64_t>(seconds + 0.5);
    const int64_t h = total / 3600;
    const int64_t m = (total % 3600) / 60;
    const int64_t s = total % 60;
    if (h > 0) std::snprintf(buf, n, "%lld:%02lld:%02lld", (long long)h, (long long)m, (long long)s);
    else std::snprintf(buf, n, "%02lld:%02lld", (long long)m, (long long)s);
}

int64_t estimate_total_frames(const AVFormatContext* fmt, const AVStream* vs, double vid_fps) {
    if (vs->nb_frames > 0) return vs->nb_frames;
    if (vid_fps > 0.0) {
        if (vs->duration > 0) {
            return static_cast<int64_t>(std::llround(vs->duration * av_q2d(vs->time_base) * vid_fps));
        }
        if (fmt->duration > 0 && fmt->duration != AV_NOPTS_VALUE) {
            return static_cast<int64_t>(std::llround((fmt->duration / static_cast<double>(AV_TIME_BASE)) * vid_fps));
        }
    }
    return 0;
}

void render_progress(int64_t done, int64_t total, int64_t hits, double elapsed, double vid_fps, bool final_line) {
    const double fps = elapsed > 1e-6 ? static_cast<double>(done) / elapsed : 0.0;
    char el_buf[32], eta_buf[32];
    format_hms(elapsed, el_buf, sizeof(el_buf));
    if (total > 0) {
        const double frac = std::min(1.0, std::max(0.0, static_cast<double>(done) / static_cast<double>(total)));
        const int bar_w = 20;
        const int filled = static_cast<int>(frac * bar_w + 0.5);
        char bar[21];
        for (int i = 0; i < bar_w; ++i) bar[i] = (i < filled) ? '#' : '-';
        bar[bar_w] = '\0';
        const double remain = (fps > 1e-3 && done < total) ? static_cast<double>(total - done) / fps : 0.0;
        format_hms(remain, eta_buf, sizeof(eta_buf));
        const double speed_x = vid_fps > 1e-3 ? fps / vid_fps : 0.0;
        if (speed_x > 0.0) {
            std::fprintf(stderr,
                         "\r[%s] %5.1f%% | %lld/%lld | %.1f FPS (%.2fx) | cache %lld | %s / ETA %s\033[K%s",
                         bar, frac * 100.0, (long long)done, (long long)total,
                         fps, speed_x, (long long)hits, el_buf, eta_buf,
                         final_line ? "\n" : "");
        } else {
            std::fprintf(stderr,
                         "\r[%s] %5.1f%% | %lld/%lld | %.1f FPS | cache %lld | %s / ETA %s\033[K%s",
                         bar, frac * 100.0, (long long)done, (long long)total,
                         fps, (long long)hits, el_buf, eta_buf,
                         final_line ? "\n" : "");
        }
    } else {
        std::fprintf(stderr, "\r[AniRes] %lld frames | %.1f FPS | cache %lld | %s\033[K%s",
                     (long long)done, fps, (long long)hits, el_buf,
                     final_line ? "\n" : "");
    }
    std::fflush(stderr);
}

struct GpuSurface {
    uint8_t* y = nullptr;
    uint8_t* uv = nullptr;
    int y_pitch = 0;
    int uv_pitch = 0;
    int width = 0;
    int height = 0;
    bool is_p010 = false;

    void alloc(int w, int h, bool p010) {
        release();
        width = w;
        height = h;
        is_p010 = p010;
        const int row_bytes = p010 ? (w * 2) : w;
        const int aligned = (row_bytes + 255) & ~255;
        y_pitch = aligned;
        uv_pitch = aligned;
        if (cudaMalloc(&y, static_cast<size_t>(y_pitch) * h) != cudaSuccess ||
            cudaMalloc(&uv, static_cast<size_t>(uv_pitch) * (h >> 1)) != cudaSuccess) {
            release();
            throw std::runtime_error("cudaMalloc intermediate surface failed");
        }
    }

    void release() {
        if (y) { cudaFree(y); y = nullptr; }
        if (uv) { cudaFree(uv); uv = nullptr; }
        y_pitch = uv_pitch = width = height = 0;
    }

    ~GpuSurface() { release(); }
};

}  // namespace

PipelineStats run_video_pipeline(ModelBackend& backend, const PipelineOptions& opts) {
    PipelineStats stats;
    AVFormatContext* in_fmt = nullptr;
    const char* in_url = (opts.input_path == "-") ? "pipe:0" : opts.input_path.c_str();
    int err = avformat_open_input(&in_fmt, in_url, nullptr, nullptr);
    if (err < 0) throw std::runtime_error("open input failed: " + av_err(err));
    if ((err = avformat_find_stream_info(in_fmt, nullptr)) < 0) {
        avformat_close_input(&in_fmt);
        throw std::runtime_error("find stream info failed: " + av_err(err));
    }

    int vidx = av_find_best_stream(in_fmt, AVMEDIA_TYPE_VIDEO, -1, -1, nullptr, 0);
    if (vidx < 0) {
        avformat_close_input(&in_fmt);
        throw std::runtime_error("No video stream found");
    }
    AVStream* in_vs = in_fmt->streams[vidx];
    const AVCodecParameters* vpar = in_vs->codecpar;
    const int in_w = vpar->width;
    const int in_h = vpar->height;
    const int scale = backend.scale();
    const int target_w = opts.target_width > 0 ? opts.target_width : (in_w * scale);
    const int target_h = opts.target_height > 0 ? opts.target_height : (in_h * scale);
    if (target_w <= 0 || target_h <= 0 || (target_w & 1) || (target_h & 1)) {
        avformat_close_input(&in_fmt);
        throw std::runtime_error("Target output dimensions must be positive even integers");
    }
    // Only cascade two neural passes when target exceeds 1.5x of a single model pass.
    const int passes = (static_cast<int64_t>(target_w) * 2 > static_cast<int64_t>(in_w) * scale * 3 ||
                        static_cast<int64_t>(target_h) * 2 > static_cast<int64_t>(in_h) * scale * 3) ? 2 : 1;
    const int pass1_w = in_w * scale;
    const int pass1_h = in_h * scale;
    const int pass_last_w = (passes == 2) ? (pass1_w * scale) : pass1_w;
    const int pass_last_h = (passes == 2) ? (pass1_h * scale) : pass1_h;
    const bool need_gpu_resize = (pass_last_w != target_w || pass_last_h != target_h);
    const int out_w = target_w;
    const int out_h = target_h;
    const bool bt709 = detect_bt709(vpar, in_w, in_h, opts.bt709_override);
    const bool full_range = (vpar->color_range == AVCOL_RANGE_JPEG);
    const bool is_p010 = (vpar->format == AV_PIX_FMT_YUV420P10LE || vpar->format == AV_PIX_FMT_P010LE);

    stats.in_width = in_w;
    stats.in_height = in_h;
    stats.out_width = out_w;
    stats.out_height = out_h;
    stats.infer_passes = passes;
    stats.used_gpu_resize = need_gpu_resize;
    stats.bt709 = bt709;
    stats.is_p010 = is_p010;

    const GpuInfo gpu = detect_gpu_info(0);
    if (opts.codec == "av1_nvenc" && !gpu.has_nvenc_av1) {
        throw std::runtime_error(
            "av1_nvenc requires Ada Lovelace (RTX 40xx, sm_89) or Blackwell (RTX 50xx, sm_120); "
            "detected " + gpu.name + " (cc " + std::to_string(gpu.cc_major) + "." +
            std::to_string(gpu.cc_minor) + "). Use --codec hevc_nvenc."
        );
    }

    AVBufferRef* hw_device_ctx = create_shared_cuda_device();

    // Open decoder (zero-copy NVDEC via AV_HWDEVICE_TYPE_CUDA with clean SW fallback).
    const AVCodec* dec_codec = avcodec_find_decoder(vpar->codec_id);
    if (!dec_codec) {
        av_buffer_unref(&hw_device_ctx);
        avformat_close_input(&in_fmt);
        throw std::runtime_error("Unsupported input video codec");
    }
    AVCodecContext* dec_ctx = avcodec_alloc_context3(dec_codec);
    avcodec_parameters_to_context(dec_ctx, vpar);
    bool use_hw_dec = false;
    for (int i = 0;; ++i) {
        const AVCodecHWConfig* cfg = avcodec_get_hw_config(dec_codec, i);
        if (!cfg) break;
        if ((cfg->methods & AV_CODEC_HW_CONFIG_METHOD_HW_DEVICE_CTX) &&
            cfg->device_type == AV_HWDEVICE_TYPE_CUDA) {
            dec_ctx->hw_device_ctx = av_buffer_ref(hw_device_ctx);
            dec_ctx->get_format = get_cuda_format;
            use_hw_dec = true;
            break;
        }
    }
    if ((err = avcodec_open2(dec_ctx, dec_codec, nullptr)) < 0) {
        throw std::runtime_error("decoder open failed: " + av_err(err));
    }
    stats.used_hw_decode = use_hw_dec;

    // Open output format context
    AVFormatContext* out_fmt = nullptr;
    const char* out_url = (opts.output_path == "-") ? "pipe:1" : opts.output_path.c_str();
    const char* fmt_name = opts.output_format.empty() ? nullptr : opts.output_format.c_str();
    if ((err = avformat_alloc_output_context2(&out_fmt, nullptr, fmt_name, out_url)) < 0) {
        throw std::runtime_error("output context failed: " + av_err(err));
    }

    // Create output HW frames pool (AV_PIX_FMT_CUDA -> NV12 or P010LE) for zero-copy NVENC.
    const AVPixelFormat sw_fmt = is_p010 ? AV_PIX_FMT_P010LE : AV_PIX_FMT_NV12;
    AVBufferRef* out_hw_frames_ref = av_hwframe_ctx_alloc(hw_device_ctx);
    auto* out_frames_ctx = reinterpret_cast<AVHWFramesContext*>(out_hw_frames_ref->data);
    out_frames_ctx->format = AV_PIX_FMT_CUDA;
    out_frames_ctx->sw_format = sw_fmt;
    out_frames_ctx->width = out_w;
    out_frames_ctx->height = out_h;
    out_frames_ctx->initial_pool_size = opts.realtime ? 6 : gpu.recommended_pool_size;
    if ((err = av_hwframe_ctx_init(out_hw_frames_ref)) < 0) {
        throw std::runtime_error("out hwframe init failed: " + av_err(err));
    }

    // Open NVENC encoder
    const AVCodec* enc_codec = avcodec_find_encoder_by_name(opts.codec.c_str());
    if (!enc_codec) throw std::runtime_error("Encoder not found: " + opts.codec);
    AVCodecContext* enc_ctx = avcodec_alloc_context3(enc_codec);
    enc_ctx->width = out_w;
    enc_ctx->height = out_h;
    enc_ctx->pix_fmt = AV_PIX_FMT_CUDA;
    enc_ctx->hw_frames_ctx = av_buffer_ref(out_hw_frames_ref);
    enc_ctx->time_base = in_vs->time_base;
    if (in_vs->avg_frame_rate.num > 0 && in_vs->avg_frame_rate.den > 0) {
        enc_ctx->framerate = in_vs->avg_frame_rate;
    } else {
        enc_ctx->framerate = in_vs->r_frame_rate;
    }
    enc_ctx->color_primaries = vpar->color_primaries;
    enc_ctx->color_trc = vpar->color_trc;
    enc_ctx->colorspace = vpar->color_space;
    enc_ctx->color_range = vpar->color_range;
    if (out_fmt->oformat->flags & AVFMT_GLOBALHEADER) {
        enc_ctx->flags |= AV_CODEC_FLAG_GLOBAL_HEADER;
    }

    const int default_bf = (opts.realtime || !gpu.has_nvenc_hevc_bframes) ? 0 : 3;
    const int bframes = (opts.bframes >= 0) ? opts.bframes : default_bf;
    AVDictionary* enc_opts = nullptr;
    if (opts.realtime) {
        av_dict_set(&enc_opts, "preset", "p4", 0);
        av_dict_set(&enc_opts, "tune", "ull", 0);
        av_dict_set(&enc_opts, "rc", "vbr", 0);
        av_dict_set(&enc_opts, "cq", std::to_string(opts.cq).c_str(), 0);
        av_dict_set(&enc_opts, "bf", std::to_string(bframes).c_str(), 0);
        av_dict_set(&enc_opts, "zerolatency", "1", 0);
    } else {
        av_dict_set(&enc_opts, "preset", opts.preset.c_str(), 0);
        av_dict_set(&enc_opts, "tune", "hq", 0);
        av_dict_set(&enc_opts, "rc", "vbr", 0);
        av_dict_set(&enc_opts, "cq", std::to_string(opts.cq).c_str(), 0);
        av_dict_set(&enc_opts, "bf", std::to_string(bframes).c_str(), 0);
    }
    if ((err = avcodec_open2(enc_ctx, enc_codec, &enc_opts)) < 0) {
        av_dict_free(&enc_opts);
        if (bframes > 0) {
            std::fprintf(stderr,
                "[anires] NVENC open failed with bf=%d (%s); retrying with bf=0 for Pascal/TU117 compatibility.\n",
                bframes, av_err(err).c_str());
            AVDictionary* fb_opts = nullptr;
            av_dict_set(&fb_opts, "preset", opts.realtime ? "p4" : opts.preset.c_str(), 0);
            av_dict_set(&fb_opts, "rc", "vbr", 0);
            av_dict_set(&fb_opts, "cq", std::to_string(opts.cq).c_str(), 0);
            av_dict_set(&fb_opts, "bf", "0", 0);
            err = avcodec_open2(enc_ctx, enc_codec, &fb_opts);
            av_dict_free(&fb_opts);
        }
        if (err < 0) {
            throw std::runtime_error(
                "encoder open failed: " + av_err(err) +
                " (on NVENC-less GPUs, pass --codec libx265 or --codec libx264)"
            );
        }
    }
    av_dict_free(&enc_opts);

    // Map streams (video + passthrough audio/subtitles/attachments), metadata, and chapters.
    const bool mp4_like = is_mp4_like_muxer(out_fmt->oformat);
    av_dict_copy(&out_fmt->metadata, in_fmt->metadata, 0);
    if (in_fmt->nb_chapters > 0) {
        out_fmt->chapters = static_cast<AVChapter**>(av_calloc(in_fmt->nb_chapters, sizeof(AVChapter*)));
        if (out_fmt->chapters) {
            out_fmt->nb_chapters = in_fmt->nb_chapters;
            for (unsigned i = 0; i < in_fmt->nb_chapters; ++i) {
                const AVChapter* src_ch = in_fmt->chapters[i];
                AVChapter* dst_ch = static_cast<AVChapter*>(av_mallocz(sizeof(AVChapter)));
                dst_ch->id = src_ch->id;
                dst_ch->time_base = src_ch->time_base;
                dst_ch->start = src_ch->start;
                dst_ch->end = src_ch->end;
                av_dict_copy(&dst_ch->metadata, src_ch->metadata, 0);
                out_fmt->chapters[i] = dst_ch;
            }
        }
    }

    std::vector<int> stream_map(in_fmt->nb_streams, -1);
    AVStream* out_vs = avformat_new_stream(out_fmt, nullptr);
    avcodec_parameters_from_context(out_vs->codecpar, enc_ctx);
    if (mp4_like && opts.codec == "hevc_nvenc") {
        out_vs->codecpar->codec_tag = MKTAG('h', 'v', 'c', '1');
    } else if (mp4_like && opts.codec == "av1_nvenc") {
        out_vs->codecpar->codec_tag = MKTAG('a', 'v', '0', '1');
    }
    out_vs->time_base = enc_ctx->time_base;
    out_vs->avg_frame_rate = in_vs->avg_frame_rate;
    out_vs->r_frame_rate = in_vs->r_frame_rate;
    out_vs->sample_aspect_ratio = {1, 1};
    out_vs->disposition = in_vs->disposition;
    av_dict_copy(&out_vs->metadata, in_vs->metadata, 0);
    stream_map[vidx] = out_vs->index;

    if (opts.copy_audio) {
        for (unsigned i = 0; i < in_fmt->nb_streams; ++i) {
            if (static_cast<int>(i) == vidx) continue;
            const auto* ist = in_fmt->streams[i];
            const auto t = ist->codecpar->codec_type;
            if (t == AVMEDIA_TYPE_ATTACHMENT && mp4_like) continue;
            if (t == AVMEDIA_TYPE_AUDIO || t == AVMEDIA_TYPE_SUBTITLE || t == AVMEDIA_TYPE_ATTACHMENT) {
                AVStream* os = avformat_new_stream(out_fmt, nullptr);
                if (avcodec_parameters_copy(os->codecpar, ist->codecpar) >= 0) {
                    os->codecpar->codec_tag = 0;
                    os->time_base = ist->time_base;
                    os->disposition = ist->disposition;
                    av_dict_copy(&os->metadata, ist->metadata, 0);
                    stream_map[i] = os->index;
                }
            }
        }
    }

    if (!(out_fmt->oformat->flags & AVFMT_NOFILE)) {
        if ((err = avio_open(&out_fmt->pb, out_url, AVIO_FLAG_WRITE)) < 0) {
            throw std::runtime_error("open output failed: " + av_err(err));
        }
    }
    AVDictionary* mux_opts = nullptr;
    if (mp4_like && opts.output_path != "-") {
        av_dict_set(&mux_opts, "movflags", "+faststart", 0);
    }
    err = avformat_write_header(out_fmt, &mux_opts);
    av_dict_free(&mux_opts);
    if (err < 0) {
        throw std::runtime_error("write header failed: " + av_err(err));
    }

    std::mutex mux_mu;
    auto write_pkt = [&](AVPacket* pkt, int out_stream_idx, AVRational src_tb) {
        std::lock_guard<std::mutex> lk(mux_mu);
        av_packet_rescale_ts(pkt, src_tb, out_fmt->streams[out_stream_idx]->time_base);
        pkt->stream_index = out_stream_idx;
        int werr = av_interleaved_write_frame(out_fmt, pkt);
        if (werr < 0) throw std::runtime_error("write frame failed: " + av_err(werr));
    };

    const size_t q_depth = opts.realtime ? 4 : static_cast<size_t>(gpu.recommended_queue_depth);
    BoundedQueue<FrameItem> dec_q(q_depth);
    BoundedQueue<FrameItem> enc_q(q_depth);
    // Pool events so Stage 2 overlaps frame N+1 inference with Stage 3 NVENC of frame N.
    constexpr int EV_POOL = 16;
    cudaEvent_t ev_pool[EV_POOL]{};
    for (int i = 0; i < EV_POOL; ++i) {
        cudaEventCreateWithFlags(&ev_pool[i], cudaEventDisableTiming);
    }
    int ev_idx = 0;
    std::atomic<double> prof_dec_wait_ms{0.0};
    std::atomic<double> prof_cache_ms{0.0};
    std::atomic<double> prof_infer_submit_ms{0.0};
    std::atomic<double> prof_enc_wait_ms{0.0};
    double prof_ev_sync_ms = 0.0;
    double prof_enc_send_ms = 0.0;
    std::exception_ptr worker_err = nullptr;
    std::mutex err_mu;
    auto record_err = [&](std::exception_ptr ep) {
        std::lock_guard<std::mutex> lk(err_mu);
        if (!worker_err) worker_err = ep;
        dec_q.close();
        enc_q.close();
    };

    auto t0 = std::chrono::steady_clock::now();
    const double vid_fps = (enc_ctx->framerate.num > 0 && enc_ctx->framerate.den > 0)
                               ? av_q2d(enc_ctx->framerate)
                               : 0.0;
    const int64_t total_frames_est = estimate_total_frames(in_fmt, in_vs, vid_fps);
    std::atomic<int64_t> cache_hits_atomic{0};

    // Stage 1: Demux + NVDEC thread (audio/subtitles muxed directly).
    std::thread dec_thread([&] {
        try {
            AVPacket* pkt = av_packet_alloc();
            AVFrame* frame = av_frame_alloc();
            auto drain = [&] {
                while (true) {
                    int r = avcodec_receive_frame(dec_ctx, frame);
                    if (r == AVERROR(EAGAIN) || r == AVERROR_EOF) break;
                    if (r < 0) throw std::runtime_error("decode receive failed: " + av_err(r));
                    AVFrame* cloned = av_frame_alloc();
                    av_frame_move_ref(cloned, frame);
                    int64_t pts = cloned->best_effort_timestamp;
                    int64_t dur = cloned->duration;
                    if (!dec_q.push({cloned, pts, dur})) {
                        av_frame_free(&cloned);
                        return;
                    }
                }
            };
            while (av_read_frame(in_fmt, pkt) >= 0) {
                if (pkt->stream_index == vidx) {
                    if (avcodec_send_packet(dec_ctx, pkt) >= 0) drain();
                } else if (stream_map[pkt->stream_index] >= 0) {
                    write_pkt(pkt, stream_map[pkt->stream_index], in_fmt->streams[pkt->stream_index]->time_base);
                }
                av_packet_unref(pkt);
            }
            avcodec_send_packet(dec_ctx, nullptr);
            drain();
            av_frame_free(&frame);
            av_packet_free(&pkt);
            dec_q.close();
        } catch (...) {
            record_err(std::current_exception());
        }
    });

    // Stage 2: GPU Neural Inference thread (zero-copy CUDA surface -> CUDA surface).
    std::thread infer_thread([&] {
        try {
            // Use default-synchronizing stream so reads wait for FFmpeg NVDEC writes on stream 0.
            cudaStream_t stream = nullptr;
            cudaStreamCreate(&stream);

            uint8_t* prev_y = nullptr;
            uint8_t* prev_uv = nullptr;
            int* d_diff = nullptr;
            int* h_diff_pinned = nullptr;
            const int row_bytes = is_p010 ? (in_w * 2) : in_w;
            const int prev_pitch = (row_bytes + 255) & ~255;
            if (opts.exact_cache) {
                cudaMalloc(&prev_y, static_cast<size_t>(prev_pitch) * in_h);
                cudaMalloc(&prev_uv, static_cast<size_t>(prev_pitch) * (in_h >> 1));
                cudaMalloc(&d_diff, sizeof(int));
                cudaMallocHost(&h_diff_pinned, sizeof(int));
            }
            AVFrame* last_out = nullptr;
            AVFrame* sw_upload = nullptr;
            AVFrame* sw_conv = nullptr;
            AVBufferRef* in_hw_frames = nullptr;
            SwsContext* sws = nullptr;
            int sws_src_fmt = AV_PIX_FMT_NONE;
            bool has_prev = false;

            GpuSurface mid1, mid2;
            if (passes == 2 || need_gpu_resize) {
                mid1.alloc(pass1_w, pass1_h, is_p010);
            }
            if (passes == 2 && need_gpu_resize) {
                mid2.alloc(pass_last_w, pass_last_h, is_p010);
            }

            FrameItem item;
            double acc_dec = 0.0, acc_cache = 0.0, acc_infer = 0.0, acc_encw = 0.0;
            while (true) {
                auto td0 = opts.profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                if (!dec_q.pop(item)) break;
                if (opts.profile) acc_dec += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
                AVFrame* src = item.frame;
                AVFrame* gpu_in = src;
                if (src->format != AV_PIX_FMT_CUDA) {
                    // Persistent SW-decode fallback: convert any format to NV12/P010LE, then upload.
                    if (!in_hw_frames) {
                        in_hw_frames = av_hwframe_ctx_alloc(hw_device_ctx);
                        auto* ic = reinterpret_cast<AVHWFramesContext*>(in_hw_frames->data);
                        ic->format = AV_PIX_FMT_CUDA;
                        ic->sw_format = sw_fmt;
                        ic->width = in_w;
                        ic->height = in_h;
                        ic->initial_pool_size = 2;
                        if (av_hwframe_ctx_init(in_hw_frames) < 0) {
                            throw std::runtime_error("in hwframe init failed");
                        }
                        sw_upload = av_frame_alloc();
                        av_hwframe_get_buffer(in_hw_frames, sw_upload, 0);
                        sw_conv = av_frame_alloc();
                        sw_conv->format = sw_fmt;
                        sw_conv->width = in_w;
                        sw_conv->height = in_h;
                        if (av_frame_get_buffer(sw_conv, 32) < 0) {
                            throw std::runtime_error("sw staging alloc failed");
                        }
                    }
                    AVFrame* upload_src = src;
                    if (src->format != sw_fmt) {
                        if (!sws || sws_src_fmt != src->format) {
                            if (sws) sws_freeContext(sws);
                            sws = sws_getContext(
                                in_w, in_h, static_cast<AVPixelFormat>(src->format),
                                in_w, in_h, sw_fmt,
                                SWS_BILINEAR, nullptr, nullptr, nullptr);
                            sws_src_fmt = src->format;
                            if (!sws) throw std::runtime_error("sws_getContext failed");
                        }
                        sws_scale(sws, src->data, src->linesize, 0, in_h,
                                  sw_conv->data, sw_conv->linesize);
                        upload_src = sw_conv;
                    }
                    if (av_hwframe_transfer_data(sw_upload, upload_src, 0) < 0) {
                        throw std::runtime_error("av_hwframe_transfer_data upload failed");
                    }
                    gpu_in = sw_upload;
                }

                FrameDesc fin;
                fin.y = gpu_in->data[0];
                fin.y_pitch = gpu_in->linesize[0];
                fin.uv = gpu_in->data[1];
                fin.uv_pitch = gpu_in->linesize[1];
                fin.width = in_w;
                fin.height = in_h;
                fin.bt709 = bt709;
                fin.full_range = full_range;
                fin.is_p010 = is_p010;

                bool reuse = false;
                auto tc0 = opts.profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                if (opts.exact_cache && has_prev && last_out) {
                    cudaMemsetAsync(d_diff, 0, sizeof(int), stream);
                    launch_surface_equal(fin, prev_y, prev_pitch, prev_uv, prev_pitch, d_diff, stream);
                    cudaMemcpyAsync(h_diff_pinned, d_diff, sizeof(int), cudaMemcpyDeviceToHost, stream);
                    cudaStreamSynchronize(stream);
                    reuse = (*h_diff_pinned == 0);
                }
                if (opts.profile) acc_cache += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc0).count();

                AVFrame* out_f = nullptr;
                cudaEvent_t ready_ev = nullptr;
                if (reuse) {
                    out_f = av_frame_clone(last_out);
                    stats.cache_hits++;
                    cache_hits_atomic.fetch_add(1, std::memory_order_relaxed);
                } else {
                    auto ti0 = opts.profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                    if (opts.exact_cache) {
                        launch_surface_copy(fin, prev_y, prev_pitch, prev_uv, prev_pitch, stream);
                        has_prev = true;
                    }
                    out_f = av_frame_alloc();
                    int r = av_hwframe_get_buffer(out_hw_frames_ref, out_f, 0);
                    if (r < 0) throw std::runtime_error("out hwframe alloc failed: " + av_err(r));

                    OutputFrameDesc fout;
                    fout.y = out_f->data[0];
                    fout.y_pitch = out_f->linesize[0];
                    fout.uv = out_f->data[1];
                    fout.uv_pitch = out_f->linesize[1];
                    fout.width = out_w;
                    fout.height = out_h;
                    fout.bt709 = bt709;
                    fout.full_range = full_range;
                    fout.is_p010 = is_p010;

                    if (passes == 1 && !need_gpu_resize) {
                        // Direct zero-copy 1080p -> 4K / 720p -> 4K / 540p -> 4K fast path.
                        backend.infer_surface(fin, fout, stream);
                    } else if (passes == 1 && need_gpu_resize) {
                        OutputFrameDesc fm1{mid1.y, mid1.y_pitch, mid1.uv, mid1.uv_pitch,
                                            mid1.width, mid1.height, bt709, full_range, is_p010};
                        backend.infer_surface(fin, fm1, stream);
                        FrameDesc fm1_in{mid1.y, mid1.y_pitch, mid1.uv, mid1.uv_pitch,
                                         mid1.width, mid1.height, bt709, full_range, is_p010};
                        launch_surface_resize_bicubic(fm1_in, fout, stream);
                    } else if (passes == 2 && !need_gpu_resize) {
                        OutputFrameDesc fm1{mid1.y, mid1.y_pitch, mid1.uv, mid1.uv_pitch,
                                            mid1.width, mid1.height, bt709, full_range, is_p010};
                        backend.infer_surface(fin, fm1, stream);
                        FrameDesc fm1_in{mid1.y, mid1.y_pitch, mid1.uv, mid1.uv_pitch,
                                         mid1.width, mid1.height, bt709, full_range, is_p010};
                        backend.infer_surface(fm1_in, fout, stream);
                    } else {
                        OutputFrameDesc fm1{mid1.y, mid1.y_pitch, mid1.uv, mid1.uv_pitch,
                                            mid1.width, mid1.height, bt709, full_range, is_p010};
                        backend.infer_surface(fin, fm1, stream);
                        FrameDesc fm1_in{mid1.y, mid1.y_pitch, mid1.uv, mid1.uv_pitch,
                                         mid1.width, mid1.height, bt709, full_range, is_p010};
                        OutputFrameDesc fm2{mid2.y, mid2.y_pitch, mid2.uv, mid2.uv_pitch,
                                            mid2.width, mid2.height, bt709, full_range, is_p010};
                        backend.infer_surface(fm1_in, fm2, stream);
                        FrameDesc fm2_in{mid2.y, mid2.y_pitch, mid2.uv, mid2.uv_pitch,
                                         mid2.width, mid2.height, bt709, full_range, is_p010};
                        launch_surface_resize_bicubic(fm2_in, fout, stream);
                    }
                    ready_ev = ev_pool[ev_idx];
                    ev_idx = (ev_idx + 1) % EV_POOL;
                    cudaEventRecord(ready_ev, stream);
                    if (opts.profile) acc_infer += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ti0).count();
                    if (opts.exact_cache) {
                        av_frame_free(&last_out);
                        last_out = av_frame_clone(out_f);
                    }
                }
                av_frame_free(&src);

                out_f->pts = item.pts;
                out_f->duration = item.duration;
                stats.frames++;
                auto te0 = opts.profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                if (!enc_q.push({out_f, item.pts, item.duration, ready_ev})) {
                    av_frame_free(&out_f);
                    break;
                }
                if (opts.profile) acc_encw += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - te0).count();
            }
            if (opts.profile) {
                prof_dec_wait_ms.store(acc_dec);
                prof_cache_ms.store(acc_cache);
                prof_infer_submit_ms.store(acc_infer);
                prof_enc_wait_ms.store(acc_encw);
            }
            // Ensure all queued GPU work using `stream` completes before freeing buffers/context.
            cudaStreamSynchronize(stream);

            if (last_out) av_frame_free(&last_out);
            if (sw_upload) av_frame_free(&sw_upload);
            if (sw_conv) av_frame_free(&sw_conv);
            if (in_hw_frames) av_buffer_unref(&in_hw_frames);
            if (sws) sws_freeContext(sws);
            if (prev_y) cudaFree(prev_y);
            if (prev_uv) cudaFree(prev_uv);
            if (d_diff) cudaFree(d_diff);
            if (h_diff_pinned) cudaFreeHost(h_diff_pinned);
            cudaStreamDestroy(stream);
            enc_q.close();
        } catch (...) {
            record_err(std::current_exception());
        }
    });

    // Stage 3: NVENC + Mux on calling thread.
    try {
        AVPacket* epkt = av_packet_alloc();
        auto drain_enc = [&] {
            while (true) {
                int r = avcodec_receive_packet(enc_ctx, epkt);
                if (r == AVERROR(EAGAIN) || r == AVERROR_EOF) break;
                if (r < 0) throw std::runtime_error("encode receive failed: " + av_err(r));
                write_pkt(epkt, out_vs->index, enc_ctx->time_base);
                av_packet_unref(epkt);
            }
        };
        FrameItem item;
        int64_t sent_frames = 0;
        auto last_prog = std::chrono::steady_clock::now();
        while (enc_q.pop(item)) {
            if (item.ready_ev) {
                auto ts0 = opts.profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                cudaEventSynchronize(item.ready_ev);
                if (opts.profile) prof_ev_sync_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
            }
            auto te0 = opts.profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            int r = avcodec_send_frame(enc_ctx, item.frame);
            av_frame_free(&item.frame);
            if (r < 0) throw std::runtime_error("encode send failed: " + av_err(r));
            drain_enc();
            if (opts.profile) prof_enc_send_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - te0).count();
            sent_frames++;
            if (opts.progress) {
                auto now = std::chrono::steady_clock::now();
                if (std::chrono::duration_cast<std::chrono::milliseconds>(now - last_prog).count() >= 250) {
                    const double el = std::chrono::duration<double>(now - t0).count();
                    render_progress(sent_frames, total_frames_est,
                                    cache_hits_atomic.load(std::memory_order_relaxed),
                                    el, vid_fps, false);
                    last_prog = now;
                }
            }
        }
        avcodec_send_frame(enc_ctx, nullptr);
        drain_enc();
        av_packet_free(&epkt);
        if (opts.progress) {
            const double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            render_progress(sent_frames, total_frames_est > 0 ? total_frames_est : sent_frames,
                            cache_hits_atomic.load(std::memory_order_relaxed),
                            el, vid_fps, true);
        }
    } catch (...) {
        record_err(std::current_exception());
    }

    dec_thread.join();
    infer_thread.join();
    for (int i = 0; i < EV_POOL; ++i) {
        if (ev_pool[i]) cudaEventDestroy(ev_pool[i]);
    }
    if (worker_err) std::rethrow_exception(worker_err);

    av_write_trailer(out_fmt);
    auto t1 = std::chrono::steady_clock::now();
    stats.seconds = std::chrono::duration<double>(t1 - t0).count();
    stats.fps = stats.seconds > 0.0 ? static_cast<double>(stats.frames) / stats.seconds : 0.0;
    if (opts.profile) {
        std::fprintf(stderr,
                     "{\"profile\":{\"frames\":%lld,\"total_ms\":%.2f,\"dec_wait_ms\":%.2f,"
                     "\"cache_ms\":%.2f,\"infer_submit_ms\":%.2f,\"enc_wait_ms\":%.2f,"
                     "\"ev_sync_ms\":%.2f,\"enc_send_ms\":%.2f}}\n",
                     (long long)stats.frames, stats.seconds * 1000.0,
                     prof_dec_wait_ms.load(), prof_cache_ms.load(),
                     prof_infer_submit_ms.load(), prof_enc_wait_ms.load(),
                     prof_ev_sync_ms, prof_enc_send_ms);
    }

    if (!(out_fmt->oformat->flags & AVFMT_NOFILE)) avio_closep(&out_fmt->pb);
    avformat_free_context(out_fmt);
    avcodec_free_context(&enc_ctx);
    av_buffer_unref(&out_hw_frames_ref);
    avcodec_free_context(&dec_ctx);
    av_buffer_unref(&hw_device_ctx);
    avformat_close_input(&in_fmt);
    return stats;
}

}  // namespace anires
