#include "kernels.hpp"

#include <cuda_fp16.h>
#include <mma.h>

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
using namespace nvcuda;
#endif

namespace anires {

namespace {

__device__ __forceinline__ void sample_surface_rgb(
    const uint8_t* __restrict__ y_plane, int y_pitch,
    const uint8_t* __restrict__ uv_plane, int uv_pitch,
    int x, int y, bool bt709, bool full_range, bool is_p010,
    float& r, float& g, float& b
) {
    float yf, u, v;
    if (is_p010) {
        const uint16_t* yr = reinterpret_cast<const uint16_t*>(y_plane + static_cast<size_t>(y) * y_pitch);
        const uint16_t* uvr = reinterpret_cast<const uint16_t*>(uv_plane + static_cast<size_t>(y >> 1) * uv_pitch);
        yf = static_cast<float>(yr[x] >> 6) * 0.25f;
        u = static_cast<float>(uvr[x & ~1] >> 6) * 0.25f;
        v = static_cast<float>(uvr[(x & ~1) + 1] >> 6) * 0.25f;
    } else {
        yf = static_cast<float>(y_plane[static_cast<size_t>(y) * y_pitch + x]);
        const uint8_t* uvr = uv_plane + static_cast<size_t>(y >> 1) * uv_pitch + (x & ~1);
        u = static_cast<float>(uvr[0]);
        v = static_cast<float>(uvr[1]);
    }
    const float d = u - 128.0f;
    const float e = v - 128.0f;
    float c;
    if (full_range) {
        c = yf;
        if (bt709) {
            r = c + 1.5748000f * e;
            g = c - 0.1873243f * d - 0.4681243f * e;
            b = c + 1.8556000f * d;
        } else {
            r = c + 1.4020000f * e;
            g = c - 0.3441363f * d - 0.7141363f * e;
            b = c + 1.7720000f * d;
        }
    } else {
        c = (yf - 16.0f) * 1.16438356f;
        if (bt709) {
            r = c + 1.79274107f * e;
            g = c - 0.21324861f * d - 0.53290933f * e;
            b = c + 2.11240179f * d;
        } else {
            r = c + 1.59602678f * e;
            g = c - 0.39176229f * d - 0.81296764f * e;
            b = c + 2.01723214f * d;
        }
    }
    constexpr float inv255 = 1.0f / 255.0f;
    r = fminf(fmaxf(r * inv255, 0.0f), 1.0f);
    g = fminf(fmaxf(g * inv255, 0.0f), 1.0f);
    b = fminf(fmaxf(b * inv255, 0.0f), 1.0f);
}

__device__ __forceinline__ void write_surface_yuv(
    uint8_t* __restrict__ y_plane, int y_pitch,
    uint8_t* __restrict__ uv_plane, int uv_pitch,
    int x2, int y2,
    const float r[4], const float g[4], const float b[4],
    bool bt709, bool full_range, bool is_p010
) {
    float rs = 0.0f, gs = 0.0f, bs = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float rc = fminf(fmaxf(r[i], 0.0f), 1.0f);
        const float gc = fminf(fmaxf(g[i], 0.0f), 1.0f);
        const float bc = fminf(fmaxf(b[i], 0.0f), 1.0f);
        rs += rc;
        gs += gc;
        bs += bc;
        const int dy = i >> 1;
        const int dx = i & 1;
        const float yf = bt709 ? (0.2126f * rc + 0.7152f * gc + 0.0722f * bc)
                               : (0.2990f * rc + 0.5870f * gc + 0.1140f * bc);
        if (is_p010) {
            const float y10 = full_range ? (yf * 1023.0f) : (yf * 876.0f + 64.0f);
            reinterpret_cast<uint16_t*>(y_plane + static_cast<size_t>(y2 + dy) * y_pitch)[x2 + dx] =
                static_cast<uint16_t>(min(max(__float2int_rn(y10), 0), 1023)) << 6;
        } else {
            const float y8 = full_range ? (yf * 255.0f) : (yf * 219.0f + 16.0f);
            y_plane[static_cast<size_t>(y2 + dy) * y_pitch + (x2 + dx)] =
                static_cast<uint8_t>(min(max(__float2int_rn(y8), 0), 255));
        }
    }
    const float ra = rs * 0.25f;
    const float ga = gs * 0.25f;
    const float ba = bs * 0.25f;
    const float uf = bt709 ? (-0.114572f * ra - 0.385428f * ga + 0.5f * ba)
                           : (-0.168736f * ra - 0.331264f * ga + 0.5f * ba);
    const float vf = bt709 ? (0.5f * ra - 0.454153f * ga - 0.045847f * ba)
                           : (0.5f * ra - 0.418688f * ga - 0.081312f * ba);
    if (is_p010) {
        uint16_t* uvr = reinterpret_cast<uint16_t*>(uv_plane + static_cast<size_t>(y2 >> 1) * uv_pitch) + x2;
        uvr[0] = static_cast<uint16_t>(min(max(__float2int_rn((full_range ? uf * 1023.0f : uf * 896.0f) + 512.0f), 0), 1023)) << 6;
        uvr[1] = static_cast<uint16_t>(min(max(__float2int_rn((full_range ? vf * 1023.0f : vf * 896.0f) + 512.0f), 0), 1023)) << 6;
    } else {
        uint8_t* uvr = uv_plane + static_cast<size_t>(y2 >> 1) * uv_pitch + x2;
        uvr[0] = static_cast<uint8_t>(min(max(__float2int_rn((full_range ? uf * 255.0f : uf * 224.0f) + 128.0f), 0), 255));
        uvr[1] = static_cast<uint8_t>(min(max(__float2int_rn((full_range ? vf * 255.0f : vf * 224.0f) + 128.0f), 0), 255));
    }
}

__device__ __forceinline__ void cp_async16_head(void* smem_ptr, const void* glob_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    unsigned smem = static_cast<unsigned>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem), "l"(glob_ptr));
#else
    *reinterpret_cast<uint4*>(smem_ptr) = __ldg(reinterpret_cast<const uint4*>(glob_ptr));
#endif
}

__device__ __forceinline__ void cp_async_commit_wait_head() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n cp.async.wait_group 0;\n" ::);
#endif
}

__device__ __forceinline__ uint4 pack8_half(const float v[8]) {
    uint4 out;
    __half2* h2 = reinterpret_cast<__half2*>(&out);
    h2[0] = __floats2half2_rn(v[0], v[1]);
    h2[1] = __floats2half2_rn(v[2], v[3]);
    h2[2] = __floats2half2_rn(v[4], v[5]);
    h2[3] = __floats2half2_rn(v[6], v[7]);
    return out;
}

// ---------------------------------------------------------------------------
// Fused Stem (v2): NV12/P010 or FP16 NCHW -> 3x3 Conv(3->32) + ReLU -> NHWC
// Vectorized uint4 (8-half) stores + SMEM weight & RGB caching.
// ---------------------------------------------------------------------------
constexpr int STEM_TW = 32;
constexpr int STEM_TH = 8;

template <bool IS_NV12>
__global__ void __launch_bounds__(256, 4) stem_nhwc_v2_kernel(
    const uint8_t* __restrict__ y_plane, int y_pitch,
    const uint8_t* __restrict__ uv_plane, int uv_pitch,
    const __half* __restrict__ in_nchw,
    int frame_w, int frame_h, bool bt709, bool full_range, bool is_p010,
    const __half* __restrict__ w_okhi,  // [32, 27]
    const __half* __restrict__ bias,    // [32]
    __half* __restrict__ out_nhwc,      // [out_h, out_w, 32]
    int ox, int oy, int out_w, int out_h
) {
    __shared__ __half s_rgb[STEM_TH + 2][STEM_TW + 2][3];
    __shared__ __half s_w[32][28];  // padded to 28 halves
    __shared__ float s_b[32];

    const int tid = threadIdx.y * blockDim.x + threadIdx.x;
    for (int i = tid; i < 32 * 27; i += 256) {
        s_w[i / 27][i % 27] = w_okhi[i];
    }
    if (tid < 32) {
        s_b[tid] = __half2float(bias[tid]);
    }

    const int base_x = blockIdx.x * STEM_TW;
    const int base_y = blockIdx.y * STEM_TH;
    const size_t plane = static_cast<size_t>(frame_w) * frame_h;
    const int smem_elems = (STEM_TH + 2) * (STEM_TW + 2);
    for (int i = tid; i < smem_elems; i += 256) {
        const int sy = i / (STEM_TW + 2);
        const int sx = i % (STEM_TW + 2);
        const int fx = ox + base_x + sx - 1;
        const int fy = oy + base_y + sy - 1;
        if (fx >= 0 && fx < frame_w && fy >= 0 && fy < frame_h) {
            if constexpr (IS_NV12) {
                float r, g, b;
                sample_surface_rgb(y_plane, y_pitch, uv_plane, uv_pitch,
                                   fx, fy, bt709, full_range, is_p010, r, g, b);
                s_rgb[sy][sx][0] = __float2half(r);
                s_rgb[sy][sx][1] = __float2half(g);
                s_rgb[sy][sx][2] = __float2half(b);
            } else {
                const size_t idx = static_cast<size_t>(fy) * frame_w + fx;
                s_rgb[sy][sx][0] = in_nchw[idx];
                s_rgb[sy][sx][1] = in_nchw[plane + idx];
                s_rgb[sy][sx][2] = in_nchw[2 * plane + idx];
            }
        } else {
            s_rgb[sy][sx][0] = __float2half(0.0f);
            s_rgb[sy][sx][1] = __float2half(0.0f);
            s_rgb[sy][sx][2] = __float2half(0.0f);
        }
    }
    __syncthreads();

    const int lx = base_x + threadIdx.x;
    const int ly = base_y + threadIdx.y;
    if (lx >= out_w || ly >= out_h) return;

    uint4* dst4 = reinterpret_cast<uint4*>(out_nhwc + (static_cast<size_t>(ly) * out_w + lx) * 32);
    const int gx = ox + lx;
    const int gy = oy + ly;
    // Zero outside frame bounds so macro-tiles match full-frame zero padding identically.
    if (gx < 0 || gy < 0 || gx >= frame_w || gy >= frame_h) {
        const uint4 z = make_uint4(0, 0, 0, 0);
        dst4[0] = z; dst4[1] = z; dst4[2] = z; dst4[3] = z;
        return;
    }

    #pragma unroll
    for (int og = 0; og < 4; ++og) {
        float acc[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc[j] = s_b[og * 8 + j];
        #pragma unroll
        for (int ky = 0; ky < 3; ++ky) {
            #pragma unroll
            for (int kx = 0; kx < 3; ++kx) {
                const int k = (ky * 3 + kx) * 3;
                const float p0 = __half2float(s_rgb[threadIdx.y + ky][threadIdx.x + kx][0]);
                const float p1 = __half2float(s_rgb[threadIdx.y + ky][threadIdx.x + kx][1]);
                const float p2 = __half2float(s_rgb[threadIdx.y + ky][threadIdx.x + kx][2]);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int o = og * 8 + j;
                    acc[j] = fmaf(p0, __half2float(s_w[o][k + 0]), acc[j]);
                    acc[j] = fmaf(p1, __half2float(s_w[o][k + 1]), acc[j]);
                    acc[j] = fmaf(p2, __half2float(s_w[o][k + 2]), acc[j]);
                }
            }
        }
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc[j] = fmaxf(acc[j], 0.0f);
        dst4[og] = pack8_half(acc);
    }
}

// Tensor Core WMMA head for S=2,3,4 (16 px/row x 32 in_ch x O_PAD out_ch).
// Cuts head latency from 2.69 ms (scalar) -> ~0.7 ms on RTX 3060 Ti!
template <int S, bool TO_SURFACE>
__global__ void __launch_bounds__(128, 3) head_wmma_v5_kernel(
    const __half* __restrict__ feat_nhwc, int feat_w, int feat_h, int feat_ox, int feat_oy,
    const uint8_t* __restrict__ in_y, int in_yp,
    const uint8_t* __restrict__ in_uv, int in_uvp,
    const __half* __restrict__ in_nchw,
    int frame_w, int frame_h, bool in_bt709, bool in_full, bool in_p010,
    int frame_ox, int frame_oy,
    uint8_t* __restrict__ out_y, int out_yp,
    uint8_t* __restrict__ out_uv, int out_uvp,
    bool out_bt709, bool out_full, bool out_p010,
    __half* __restrict__ out_nchw,
    const __half* __restrict__ w_res_kio,  // [9, 32, O]
    const __half* __restrict__ b_res,      // [O]
    const __half* __restrict__ w_near,     // [O, 9]
    const __half* __restrict__ b_near,     // [O]
    int tile_w, int tile_h
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    constexpr int O = 3 * S * S;              // 12, 27, 48
    constexpr int O_PAD = ((O + 15) / 16) * 16;  // 16, 32, 48
    constexpr int NT = O_PAD / 16;            // 1, 2, 3
    constexpr int S2 = S * S;
    constexpr int TH = 4;                     // 4 warps = 4 rows x 16 cols = 64 px/CTA
    constexpr int TW = 16;
    constexpr int IN_STRIDE = 40;             // bank-conflict-free!

    __shared__ alignas(16) __half s_feat[TH + 2][TW + 2][IN_STRIDE];
    __shared__ alignas(16) __half s_wres[9][32][O_PAD];
    __shared__ float s_wnear[O][9];
    __shared__ float s_bias[O];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int bx = blockIdx.x * TW;
    const int by = blockIdx.y * TH;

    // Load w_res padded to O_PAD (zero extra columns)
    for (int i = tid; i < 9 * 32 * O_PAD; i += 128) {
        const int o = i % O_PAD;
        const int rem = i / O_PAD;
        const int ci = rem & 31;
        const int kp = rem >> 5;
        s_wres[kp][ci][o] = (o < O) ? w_res_kio[(kp * 32 + ci) * O + o] : __float2half(0.0f);
    }
    for (int i = tid; i < O * 9; i += 128) {
        reinterpret_cast<float*>(s_wnear)[i] = __half2float(w_near[i]);
    }
    if (tid < O) {
        s_bias[tid] = __half2float(b_res[tid]) + __half2float(b_near[tid]);
    }

    // Load feature tile [TH+2][TW+2][32] via cp.async (sm_80+) or vectorized __ldg (sm_75).
    const uint4 zero4 = make_uint4(0, 0, 0, 0);
    const int feat_vecs = (TH + 2) * (TW + 2) * 4;
    for (int i = tid; i < feat_vecs; i += 128) {
        const int pix = i >> 2;
        const int c8 = (i & 3) << 3;
        const int sy = pix / (TW + 2);
        const int sx = pix % (TW + 2);
        const int fgy = feat_oy + by + sy - 1;
        const int fgx = feat_ox + bx + sx - 1;
        if (fgx >= 0 && fgx < feat_w && fgy >= 0 && fgy < feat_h) {
            cp_async16_head(&s_feat[sy][sx][c8], feat_nhwc + (static_cast<size_t>(fgy) * feat_w + fgx) * 32 + c8);
        } else {
            *reinterpret_cast<uint4*>(&s_feat[sy][sx][c8]) = zero4;
        }
    }
    cp_async_commit_wait_head();
    __syncthreads();

    // Each warp computes 1 row (warp_id) x 16 cols x O_PAD channels using WMMA!
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[NT];
    #pragma unroll
    for (int n = 0; n < NT; ++n) wmma::fill_fragment(acc[n], 0.0f);
    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> af0, af1;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> bf0, bf1;

    #pragma unroll
    for (int ky = 0; ky < 3; ++ky) {
        #pragma unroll
        for (int kx = 0; kx < 3; ++kx) {
            const int kp = ky * 3 + kx;
            wmma::load_matrix_sync(af0, &s_feat[warp_id + ky][kx][0], IN_STRIDE);
            wmma::load_matrix_sync(af1, &s_feat[warp_id + ky][kx][16], IN_STRIDE);
            #pragma unroll
            for (int n = 0; n < NT; ++n) {
                wmma::load_matrix_sync(bf0, &s_wres[kp][0][n * 16], O_PAD);
                wmma::load_matrix_sync(bf1, &s_wres[kp][16][n * 16], O_PAD);
                wmma::mma_sync(acc[n], af0, bf0, acc[n]);
                wmma::mma_sync(acc[n], af1, bf1, acc[n]);
            }
        }
    }
    __syncthreads();

    // Stage into reused s_wres (9*32*O_PAD*2B >= 4*16*O_PAD*4B for S=2,3,4!)
    float* s_out = reinterpret_cast<float*>(s_wres);
    #pragma unroll
    for (int n = 0; n < NT; ++n) {
        wmma::store_matrix_sync(s_out + (warp_id * TW) * O_PAD + n * 16, acc[n], O_PAD, wmma::mem_row_major);
    }
    __syncthreads();

    // 64 threads handle 64 pixels (first 16 lanes per warp = 16 cols of warp's row)
    if (lane >= 16) return;
    const int lx = bx + lane;
    const int ly = by + warp_id;
    if (lx >= tile_w || ly >= tile_h) return;
    const int fx = frame_ox + lx;
    const int fy = frame_oy + ly;
    if (fx >= frame_w || fy >= frame_h) return;

    float out_vals[O];
    const float* rp = s_out + (warp_id * TW + lane) * O_PAD;
    #pragma unroll
    for (int o = 0; o < O; ++o) out_vals[o] = rp[o] + s_bias[o];

    const size_t in_plane = static_cast<size_t>(frame_w) * frame_h;
    #pragma unroll
    for (int ky = 0; ky < 3; ++ky) {
        const int sy = fy + ky - 1;
        if (sy < 0 || sy >= frame_h) continue;
        #pragma unroll
        for (int kx = 0; kx < 3; ++kx) {
            const int sx = fx + kx - 1;
            if (sx < 0 || sx >= frame_w) continue;
            const int kpos = ky * 3 + kx;
            float r, g, b;
            if constexpr (TO_SURFACE) {
                sample_surface_rgb(in_y, in_yp, in_uv, in_uvp,
                                   sx, sy, in_bt709, in_full, in_p010, r, g, b);
            } else {
                const size_t idx = static_cast<size_t>(sy) * frame_w + sx;
                r = __half2float(in_nchw[idx]);
                g = __half2float(in_nchw[in_plane + idx]);
                b = __half2float(in_nchw[2 * in_plane + idx]);
            }
            #pragma unroll
            for (int q = 0; q < S2; ++q) {
                out_vals[0 * S2 + q] = fmaf(r, s_wnear[0 * S2 + q][kpos], out_vals[0 * S2 + q]);
                out_vals[1 * S2 + q] = fmaf(g, s_wnear[1 * S2 + q][kpos], out_vals[1 * S2 + q]);
                out_vals[2 * S2 + q] = fmaf(b, s_wnear[2 * S2 + q][kpos], out_vals[2 * S2 + q]);
            }
        }
    }

    const int abs_ox = fx * S;
    const int abs_oy = fy * S;
    if constexpr (!TO_SURFACE) {
        const int out_w = frame_w * S;
        const int out_h = frame_h * S;
        const size_t out_plane = static_cast<size_t>(out_w) * out_h;
        if constexpr (S == 2 || S == 4) {
            #pragma unroll
            for (int dy = 0; dy < S; ++dy) {
                #pragma unroll
                for (int dx = 0; dx < S; dx += 2) {
                    const int q0 = dy * S + dx;
                    const size_t oidx = static_cast<size_t>(abs_oy + dy) * out_w + (abs_ox + dx);
                    *reinterpret_cast<__half2*>(out_nchw + oidx) =
                        __floats2half2_rn(out_vals[0 * S2 + q0], out_vals[0 * S2 + q0 + 1]);
                    *reinterpret_cast<__half2*>(out_nchw + out_plane + oidx) =
                        __floats2half2_rn(out_vals[1 * S2 + q0], out_vals[1 * S2 + q0 + 1]);
                    *reinterpret_cast<__half2*>(out_nchw + 2 * out_plane + oidx) =
                        __floats2half2_rn(out_vals[2 * S2 + q0], out_vals[2 * S2 + q0 + 1]);
                }
            }
        } else {
            #pragma unroll
            for (int dy = 0; dy < S; ++dy) {
                #pragma unroll
                for (int dx = 0; dx < S; ++dx) {
                    const int q = dy * S + dx;
                    const size_t oidx = static_cast<size_t>(abs_oy + dy) * out_w + (abs_ox + dx);
                    out_nchw[oidx] = __float2half(out_vals[0 * S2 + q]);
                    out_nchw[out_plane + oidx] = __float2half(out_vals[1 * S2 + q]);
                    out_nchw[2 * out_plane + oidx] = __float2half(out_vals[2 * S2 + q]);
                }
            }
        }
    } else {
        if constexpr (S == 2 || S == 4) {
            #pragma unroll
            for (int by2 = 0; by2 < S; by2 += 2) {
                #pragma unroll
                for (int bx2 = 0; bx2 < S; bx2 += 2) {
                    float r4[4], g4[4], b4[4];
                    #pragma unroll
                    for (int dy = 0; dy < 2; ++dy) {
                        #pragma unroll
                        for (int dx = 0; dx < 2; ++dx) {
                            const int q = (by2 + dy) * S + (bx2 + dx);
                            const int idx = dy * 2 + dx;
                            r4[idx] = out_vals[0 * S2 + q];
                            g4[idx] = out_vals[1 * S2 + q];
                            b4[idx] = out_vals[2 * S2 + q];
                        }
                    }
                    write_surface_yuv(out_y, out_yp, out_uv, out_uvp,
                                      abs_ox + bx2, abs_oy + by2, r4, g4, b4,
                                      out_bt709, out_full, out_p010);
                }
            }
        } else {
            #pragma unroll
            for (int dy = 0; dy < 3; ++dy) {
                #pragma unroll
                for (int dx = 0; dx < 3; ++dx) {
                    const int q = dy * 3 + dx;
                    const float rc = fminf(fmaxf(out_vals[0 * S2 + q], 0.0f), 1.0f);
                    const float gc = fminf(fmaxf(out_vals[1 * S2 + q], 0.0f), 1.0f);
                    const float bc = fminf(fmaxf(out_vals[2 * S2 + q], 0.0f), 1.0f);
                    const float yf = out_bt709 ? (0.2126f * rc + 0.7152f * gc + 0.0722f * bc)
                                               : (0.2990f * rc + 0.5870f * gc + 0.1140f * bc);
                    const int ox_p = abs_ox + dx;
                    const int oy_p = abs_oy + dy;
                    if (out_p010) {
                        reinterpret_cast<uint16_t*>(out_y + static_cast<size_t>(oy_p) * out_yp)[ox_p] =
                            static_cast<uint16_t>(min(max(__float2int_rn(out_full ? yf * 1023.0f : yf * 876.0f + 64.0f), 0), 1023)) << 6;
                    } else {
                        out_y[static_cast<size_t>(oy_p) * out_yp + ox_p] =
                            static_cast<uint8_t>(min(max(__float2int_rn(out_full ? yf * 255.0f : yf * 219.0f + 16.0f), 0), 255));
                    }
                    if (((ox_p & 1) == 0) && ((oy_p & 1) == 0)) {
                        const float uf = out_bt709 ? (-0.114572f * rc - 0.385428f * gc + 0.5f * bc)
                                                   : (-0.168736f * rc - 0.331264f * gc + 0.5f * bc);
                        const float vf = out_bt709 ? (0.5f * rc - 0.454153f * gc - 0.045847f * bc)
                                                   : (0.5f * rc - 0.418688f * gc - 0.081312f * bc);
                        if (out_p010) {
                            uint16_t* uvr = reinterpret_cast<uint16_t*>(out_uv + static_cast<size_t>(oy_p >> 1) * out_uvp) + ox_p;
                            uvr[0] = static_cast<uint16_t>(min(max(__float2int_rn((out_full ? uf * 1023.0f : uf * 896.0f) + 512.0f), 0), 1023)) << 6;
                            uvr[1] = static_cast<uint16_t>(min(max(__float2int_rn((out_full ? vf * 1023.0f : vf * 896.0f) + 512.0f), 0), 1023)) << 6;
                        } else {
                            uint8_t* uvr = out_uv + static_cast<size_t>(oy_p >> 1) * out_uvp + ox_p;
                            uvr[0] = static_cast<uint8_t>(min(max(__float2int_rn((out_full ? uf * 255.0f : uf * 224.0f) + 128.0f), 0), 255));
                            uvr[1] = static_cast<uint8_t>(min(max(__float2int_rn((out_full ? vf * 255.0f : vf * 224.0f) + 128.0f), 0), 255));
                        }
                    }
                }
            }
        }
    }
#endif
}

inline void ensure_head_attrs() {
    static bool done = false;
    if (done) return;
    cudaFuncSetAttribute(head_wmma_v5_kernel<2, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(head_wmma_v5_kernel<3, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(head_wmma_v5_kernel<4, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(head_wmma_v5_kernel<2, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(head_wmma_v5_kernel<3, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(head_wmma_v5_kernel<4, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    done = true;
}

}  // namespace

void launch_nv12_stem_nhwc(
    const FrameDesc& in, const __half* w_okhi, const __half* bias,
    __half* out_nhwc, int ox, int oy, int out_w, int out_h, cudaStream_t stream
) {
    dim3 block(STEM_TW, STEM_TH);
    dim3 grid((out_w + STEM_TW - 1) / STEM_TW, (out_h + STEM_TH - 1) / STEM_TH);
    stem_nhwc_v2_kernel<true><<<grid, block, 0, stream>>>(
        in.y, in.y_pitch, in.uv, in.uv_pitch, nullptr,
        in.width, in.height, in.bt709, in.full_range, in.is_p010,
        w_okhi, bias, out_nhwc, ox, oy, out_w, out_h
    );
}

void launch_rgb_fp16_stem_nhwc(
    const __half* in_nchw, int frame_w, int frame_h,
    const __half* w_okhi, const __half* bias,
    __half* out_nhwc, int ox, int oy, int out_w, int out_h, cudaStream_t stream
) {
    dim3 block(STEM_TW, STEM_TH);
    dim3 grid((out_w + STEM_TW - 1) / STEM_TW, (out_h + STEM_TH - 1) / STEM_TH);
    stem_nhwc_v2_kernel<false><<<grid, block, 0, stream>>>(
        nullptr, 0, nullptr, 0, in_nchw,
        frame_w, frame_h, false, false, false,
        w_okhi, bias, out_nhwc, ox, oy, out_w, out_h
    );
}

// SIMT FP16-storage / FP32-accumulation fused head (Pascal SM61 & GTX 16 SM75).
template <int SCALE, bool TO_SURFACE>
__global__ void head_simt_fp32_kernel(
    const __half* __restrict__ feat_nhwc,
    int feat_w, int feat_h,
    int feat_ox, int feat_oy,
    const uint8_t* __restrict__ in_y, int in_y_pitch,
    const uint8_t* __restrict__ in_uv, int in_uv_pitch,
    const __half* __restrict__ in_nchw,
    int frame_w, int frame_h,
    bool in_bt709, bool in_full_range, bool in_p010,
    int frame_ox, int frame_oy,
    uint8_t* __restrict__ out_y, int out_y_pitch,
    uint8_t* __restrict__ out_uv, int out_uv_pitch,
    bool out_bt709, bool out_full_range, bool out_p010,
    __half* __restrict__ out_nchw,
    const __half* __restrict__ w_res_kio,
    const __half* __restrict__ b_res,
    const __half* __restrict__ w_near,
    const __half* __restrict__ b_near,
    int tile_w, int tile_h
) {
    constexpr int OUT_C = 3 * SCALE * SCALE;
    constexpr int S2 = SCALE * SCALE;
    const int lx = blockIdx.x * blockDim.x + threadIdx.x;
    const int ly = blockIdx.y * blockDim.y + threadIdx.y;
    if (lx >= tile_w || ly >= tile_h) return;

    const int fy = feat_oy + ly;
    const int fx = feat_ox + lx;
    const int gx = frame_ox + lx;
    const int gy = frame_oy + ly;

    float res_v[OUT_C];
    for (int oc = 0; oc < OUT_C; ++oc) {
        float acc = __half2float(__ldg(&b_res[oc]));
        for (int ky = 0; ky < 3; ++ky) {
            int sy = fy + ky - 1;
            if (sy < 0 || sy >= feat_h) continue;
            for (int kx = 0; kx < 3; ++kx) {
                int sx = fx + kx - 1;
                if (sx < 0 || sx >= feat_w) continue;
                const __half* fptr = feat_nhwc + (static_cast<size_t>(sy) * feat_w + sx) * 32;
                const __half* wk = w_res_kio + (ky * 3 + kx) * 32 * OUT_C + oc;
                #pragma unroll
                for (int ic = 0; ic < 32; ++ic) {
                    acc = fmaf(__half2float(__ldg(&fptr[ic])), __half2float(__ldg(&wk[ic * OUT_C])), acc);
                }
            }
        }
        res_v[oc] = acc;
    }

    float rgb_s[3][3][3];
    for (int ky = 0; ky < 3; ++ky) {
        int sy = gy + ky - 1;
        for (int kx = 0; kx < 3; ++kx) {
            int sx = gx + kx - 1;
            if (sx < 0 || sx >= frame_w || sy < 0 || sy >= frame_h) {
                rgb_s[0][ky][kx] = 0.0f;
                rgb_s[1][ky][kx] = 0.0f;
                rgb_s[2][ky][kx] = 0.0f;
            } else if constexpr (TO_SURFACE) {
                float r, g, b;
                sample_surface_rgb(in_y, in_y_pitch, in_uv, in_uv_pitch,
                                   sx, sy, in_bt709, in_full_range, in_p010, r, g, b);
                rgb_s[0][ky][kx] = r;
                rgb_s[1][ky][kx] = g;
                rgb_s[2][ky][kx] = b;
            } else {
                size_t plane = static_cast<size_t>(frame_h) * frame_w;
                size_t idx = static_cast<size_t>(sy) * frame_w + sx;
                rgb_s[0][ky][kx] = __half2float(__ldg(&in_nchw[idx]));
                rgb_s[1][ky][kx] = __half2float(__ldg(&in_nchw[plane + idx]));
                rgb_s[2][ky][kx] = __half2float(__ldg(&in_nchw[2 * plane + idx]));
            }
        }
    }

    const int oh = frame_h * SCALE;
    const int ow = frame_w * SCALE;
    const size_t o_plane = static_cast<size_t>(oh) * ow;
    float out_r[S2], out_g[S2], out_b[S2];
    for (int py = 0; py < SCALE; ++py) {
        for (int px = 0; px < SCALE; ++px) {
            int p_i = py * SCALE + px;
            float rgb[3];
            for (int c = 0; c < 3; ++c) {
                int oc = c * S2 + p_i;
                float nv = __half2float(__ldg(&b_near[oc]));
                const __half* wn = w_near + oc * 9;
                #pragma unroll
                for (int ky = 0; ky < 3; ++ky) {
                    #pragma unroll
                    for (int kx = 0; kx < 3; ++kx) {
                        nv = fmaf(rgb_s[c][ky][kx], __half2float(__ldg(&wn[ky * 3 + kx])), nv);
                    }
                }
                if constexpr (TO_SURFACE) {
                    rgb[c] = fminf(fmaxf(res_v[oc] + nv, 0.0f), 1.0f);
                } else {
                    rgb[c] = res_v[oc] + nv;
                }
            }
            out_r[p_i] = rgb[0];
            out_g[p_i] = rgb[1];
            out_b[p_i] = rgb[2];
            if constexpr (!TO_SURFACE) {
                size_t oi = static_cast<size_t>(gy * SCALE + py) * ow + (gx * SCALE + px);
                out_nchw[oi] = __float2half(rgb[0]);
                out_nchw[o_plane + oi] = __float2half(rgb[1]);
                out_nchw[2 * o_plane + oi] = __float2half(rgb[2]);
            }
        }
    }
    if constexpr (TO_SURFACE) {
        if constexpr (SCALE == 2) {
            write_surface_yuv(out_y, out_y_pitch, out_uv, out_uv_pitch,
                              gx * 2, gy * 2, out_r, out_g, out_b,
                              out_bt709, out_full_range, out_p010);
        } else {
            // For 3x/4x write pixel-wise luma + 2x2 subsampled chroma
            for (int py = 0; py < SCALE; ++py) {
                for (int px = 0; px < SCALE; ++px) {
                    int oy = gy * SCALE + py;
                    int ox = gx * SCALE + px;
                    int pi = py * SCALE + px;
                    float yf = out_bt709 ? (0.2126f * out_r[pi] + 0.7152f * out_g[pi] + 0.0722f * out_b[pi])
                                         : (0.2990f * out_r[pi] + 0.5870f * out_g[pi] + 0.1140f * out_b[pi]);
                    if (out_p010) {
                        float y10 = out_full_range ? (yf * 1023.0f) : (yf * 876.0f + 64.0f);
                        reinterpret_cast<uint16_t*>(out_y + static_cast<size_t>(oy) * out_y_pitch)[ox] =
                            static_cast<uint16_t>(min(max(__float2int_rn(y10), 0), 1023)) << 6;
                    } else {
                        float y8 = out_full_range ? (yf * 255.0f) : (yf * 219.0f + 16.0f);
                        out_y[static_cast<size_t>(oy) * out_y_pitch + ox] =
                            static_cast<uint8_t>(min(max(__float2int_rn(y8), 0), 255));
                    }
                    if ((ox & 1) == 0 && (oy & 1) == 0) {
                        float cb = out_bt709 ? (-0.114572f * out_r[pi] - 0.385428f * out_g[pi] + 0.5f * out_b[pi])
                                             : (-0.168736f * out_r[pi] - 0.331264f * out_g[pi] + 0.5f * out_b[pi]);
                        float cr = out_bt709 ? (0.5f * out_r[pi] - 0.454153f * out_g[pi] - 0.045847f * out_b[pi])
                                             : (0.5f * out_r[pi] - 0.418688f * out_g[pi] - 0.081312f * out_b[pi]);
                        if (out_p010) {
                            float sc = out_full_range ? 1023.0f : 896.0f;
                            uint16_t u10 = static_cast<uint16_t>(min(max(__float2int_rn(cb * sc + 512.0f), 0), 1023)) << 6;
                            uint16_t v10 = static_cast<uint16_t>(min(max(__float2int_rn(cr * sc + 512.0f), 0), 1023)) << 6;
                            uint16_t* uvr = reinterpret_cast<uint16_t*>(out_uv + static_cast<size_t>(oy >> 1) * out_uv_pitch);
                            uvr[ox] = u10;
                            uvr[ox + 1] = v10;
                        } else {
                            float sc = out_full_range ? 255.0f : 224.0f;
                            uint8_t* uvr = out_uv + static_cast<size_t>(oy >> 1) * out_uv_pitch + ox;
                            uvr[0] = static_cast<uint8_t>(min(max(__float2int_rn(cb * sc + 128.0f), 0), 255));
                            uvr[1] = static_cast<uint8_t>(min(max(__float2int_rn(cr * sc + 128.0f), 0), 255));
                        }
                    }
                }
            }
        }
    }
}

void launch_head_to_surface(
    const __half* feat_nhwc, int feat_w, int feat_h, int feat_ox, int feat_oy,
    const FrameDesc& in, int frame_ox, int frame_oy, const OutputFrameDesc& out,
    const __half* w_res_kio, const __half* b_res,
    const __half* w_near, const __half* b_near,
    int scale, int tile_w, int tile_h, cudaStream_t stream,
    bool use_simt
) {
    if (use_simt) {
        dim3 sb(16, 8);
        dim3 sg((tile_w + 15) / 16, (tile_h + 7) / 8);
        if (scale == 2) {
            head_simt_fp32_kernel<2, true><<<sg, sb, 0, stream>>>(
                feat_nhwc, feat_w, feat_h, feat_ox, feat_oy,
                in.y, in.y_pitch, in.uv, in.uv_pitch, nullptr,
                in.width, in.height, in.bt709, in.full_range, in.is_p010,
                frame_ox, frame_oy, out.y, out.y_pitch, out.uv, out.uv_pitch,
                out.bt709, out.full_range, out.is_p010, nullptr,
                w_res_kio, b_res, w_near, b_near, tile_w, tile_h);
        } else if (scale == 3) {
            head_simt_fp32_kernel<3, true><<<sg, sb, 0, stream>>>(
                feat_nhwc, feat_w, feat_h, feat_ox, feat_oy,
                in.y, in.y_pitch, in.uv, in.uv_pitch, nullptr,
                in.width, in.height, in.bt709, in.full_range, in.is_p010,
                frame_ox, frame_oy, out.y, out.y_pitch, out.uv, out.uv_pitch,
                out.bt709, out.full_range, out.is_p010, nullptr,
                w_res_kio, b_res, w_near, b_near, tile_w, tile_h);
        } else {
            head_simt_fp32_kernel<4, true><<<sg, sb, 0, stream>>>(
                feat_nhwc, feat_w, feat_h, feat_ox, feat_oy,
                in.y, in.y_pitch, in.uv, in.uv_pitch, nullptr,
                in.width, in.height, in.bt709, in.full_range, in.is_p010,
                frame_ox, frame_oy, out.y, out.y_pitch, out.uv, out.uv_pitch,
                out.bt709, out.full_range, out.is_p010, nullptr,
                w_res_kio, b_res, w_near, b_near, tile_w, tile_h);
        }
        return;
    }
    ensure_head_attrs();
    dim3 block(128, 1);
    dim3 grid((tile_w + 15) / 16, (tile_h + 3) / 4);
    if (scale == 2) {
        head_wmma_v5_kernel<2, true><<<grid, block, 0, stream>>>(
            feat_nhwc, feat_w, feat_h, feat_ox, feat_oy,
            in.y, in.y_pitch, in.uv, in.uv_pitch, nullptr,
            in.width, in.height, in.bt709, in.full_range, in.is_p010,
            frame_ox, frame_oy, out.y, out.y_pitch, out.uv, out.uv_pitch,
            out.bt709, out.full_range, out.is_p010, nullptr,
            w_res_kio, b_res, w_near, b_near, tile_w, tile_h);
    } else if (scale == 3) {
        head_wmma_v5_kernel<3, true><<<grid, block, 0, stream>>>(
            feat_nhwc, feat_w, feat_h, feat_ox, feat_oy,
            in.y, in.y_pitch, in.uv, in.uv_pitch, nullptr,
            in.width, in.height, in.bt709, in.full_range, in.is_p010,
            frame_ox, frame_oy, out.y, out.y_pitch, out.uv, out.uv_pitch,
            out.bt709, out.full_range, out.is_p010, nullptr,
            w_res_kio, b_res, w_near, b_near, tile_w, tile_h);
    } else {
        head_wmma_v5_kernel<4, true><<<grid, block, 0, stream>>>(
            feat_nhwc, feat_w, feat_h, feat_ox, feat_oy,
            in.y, in.y_pitch, in.uv, in.uv_pitch, nullptr,
            in.width, in.height, in.bt709, in.full_range, in.is_p010,
            frame_ox, frame_oy, out.y, out.y_pitch, out.uv, out.uv_pitch,
            out.bt709, out.full_range, out.is_p010, nullptr,
            w_res_kio, b_res, w_near, b_near, tile_w, tile_h);
    }
}

void launch_head_to_rgb_fp16(
    const __half* feat_nhwc, int feat_w, int feat_h, int feat_ox, int feat_oy,
    const __half* in_nchw, int frame_w, int frame_h, int frame_ox, int frame_oy,
    __half* out_nchw,
    const __half* w_res_kio, const __half* b_res,
    const __half* w_near, const __half* b_near,
    int scale, int tile_w, int tile_h, cudaStream_t stream,
    bool use_simt
) {
    if (use_simt) {
        dim3 sb(16, 8);
        dim3 sg((tile_w + 15) / 16, (tile_h + 7) / 8);
        if (scale == 2) {
            head_simt_fp32_kernel<2, false><<<sg, sb, 0, stream>>>(
                feat_nhwc, feat_w, feat_h, feat_ox, feat_oy,
                nullptr, 0, nullptr, 0, in_nchw,
                frame_w, frame_h, false, false, false,
                frame_ox, frame_oy, nullptr, 0, nullptr, 0,
                false, false, false, out_nchw,
                w_res_kio, b_res, w_near, b_near, tile_w, tile_h);
        } else if (scale == 3) {
            head_simt_fp32_kernel<3, false><<<sg, sb, 0, stream>>>(
                feat_nhwc, feat_w, feat_h, feat_ox, feat_oy,
                nullptr, 0, nullptr, 0, in_nchw,
                frame_w, frame_h, false, false, false,
                frame_ox, frame_oy, nullptr, 0, nullptr, 0,
                false, false, false, out_nchw,
                w_res_kio, b_res, w_near, b_near, tile_w, tile_h);
        } else {
            head_simt_fp32_kernel<4, false><<<sg, sb, 0, stream>>>(
                feat_nhwc, feat_w, feat_h, feat_ox, feat_oy,
                nullptr, 0, nullptr, 0, in_nchw,
                frame_w, frame_h, false, false, false,
                frame_ox, frame_oy, nullptr, 0, nullptr, 0,
                false, false, false, out_nchw,
                w_res_kio, b_res, w_near, b_near, tile_w, tile_h);
        }
        return;
    }
    ensure_head_attrs();
    dim3 block(128, 1);
    dim3 grid((tile_w + 15) / 16, (tile_h + 3) / 4);
    if (scale == 2) {
        head_wmma_v5_kernel<2, false><<<grid, block, 0, stream>>>(
            feat_nhwc, feat_w, feat_h, feat_ox, feat_oy,
            nullptr, 0, nullptr, 0, in_nchw,
            frame_w, frame_h, false, false, false,
            frame_ox, frame_oy, nullptr, 0, nullptr, 0,
            false, false, false, out_nchw,
            w_res_kio, b_res, w_near, b_near, tile_w, tile_h);
    } else if (scale == 3) {
        head_wmma_v5_kernel<3, false><<<grid, block, 0, stream>>>(
            feat_nhwc, feat_w, feat_h, feat_ox, feat_oy,
            nullptr, 0, nullptr, 0, in_nchw,
            frame_w, frame_h, false, false, false,
            frame_ox, frame_oy, nullptr, 0, nullptr, 0,
            false, false, false, out_nchw,
            w_res_kio, b_res, w_near, b_near, tile_w, tile_h);
    } else {
        head_wmma_v5_kernel<4, false><<<grid, block, 0, stream>>>(
            feat_nhwc, feat_w, feat_h, feat_ox, feat_oy,
            nullptr, 0, nullptr, 0, in_nchw,
            frame_w, frame_h, false, false, false,
            frame_ox, frame_oy, nullptr, 0, nullptr, 0,
            false, false, false, out_nchw,
            w_res_kio, b_res, w_near, b_near, tile_w, tile_h);
    }
}

}  // namespace anires
