#include "anires/v2_backend.hpp"
#include "kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cuda_fp16.h>
#include <mma.h>
#include <stdexcept>

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
using namespace nvcuda;
#endif

namespace anires {

namespace {

__device__ __forceinline__ void cp_async16_v2(void* smem_ptr, const void* glob_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    unsigned smem = static_cast<unsigned>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem), "l"(glob_ptr));
#else
    *reinterpret_cast<uint4*>(smem_ptr) = __ldg(reinterpret_cast<const uint4*>(glob_ptr));
#endif
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void cp_async16_ca_v2(void* smem_ptr, const void* glob_ptr) {
    unsigned smem = static_cast<unsigned>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(smem), "l"(glob_ptr));
}

__device__ __forceinline__ void cp_async_commit_v2() {
    asm volatile("cp.async.commit_group;\n" ::);
}

__device__ __forceinline__ void cp_async_wait_all_v2() {
    asm volatile("cp.async.wait_group 0;\n" ::);
}
#endif

__device__ __forceinline__ void cp_async_wait_v2() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;\n" ::);
#endif
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void ldmatrix_x4_v2(uint32_t d[4], const void* smem_ptr) {
    unsigned smem = static_cast<unsigned>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(smem)
    );
}

__device__ __forceinline__ void ldmatrix_x4_trans_v2(uint32_t d[4], const void* smem_ptr) {
    unsigned smem = static_cast<unsigned>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(smem)
    );
}

__device__ __forceinline__ void mma_m16n8k16_f16_v2(
    uint32_t d[2], const uint32_t a[4], uint32_t b0, uint32_t b1, const uint32_t c[2]
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
        "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%8, %9};\n"
        : "=r"(d[0]), "=r"(d[1])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b0), "r"(b1),
          "r"(c[0]), "r"(c[1])
    );
}

__device__ __forceinline__ void mma_m16n8k16_f32_v2(
    float d[4], const uint32_t a[4], uint32_t b0, uint32_t b1, const float c[4]
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b0), "r"(b1),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3])
    );
}

__device__ __forceinline__ float fast_tanh_v2(float x) {
    float y;
    asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ bool swizzle_cta_2d_v2(
    int grid_x, int grid_y, int swizzle_log2, int& tile_x, int& tile_y
) {
    if (swizzle_log2 <= 0) {
        tile_x = static_cast<int>(blockIdx.x);
        tile_y = static_cast<int>(blockIdx.y);
        return (tile_x < grid_x && tile_y < grid_y);
    }
    const int linear = static_cast<int>(blockIdx.x);
    const int sw = 1 << swizzle_log2;
    const int group_blocks = sw * grid_y;
    const int group_id = linear / group_blocks;
    const int in_group = linear - group_id * group_blocks;
    const int x_base = group_id * sw;
    const int cur_sw = min(sw, grid_x - x_base);
    tile_y = in_group / cur_sw;
    tile_x = x_base + (in_group - tile_y * cur_sw);
    return (tile_x < grid_x && tile_y < grid_y);
}
#endif

__device__ __forceinline__ float keys_cubic_weight(float x) {
    constexpr float a = -0.75f;  // Matches PyTorch F.interpolate(mode="bicubic")
    float d = fabsf(x);
    if (d <= 1.0f) return ((a + 2.0f) * d - (a + 3.0f)) * d * d + 1.0f;
    if (d < 2.0f) return ((a * d - 5.0f * a) * d + 8.0f * a) * d - 4.0f * a;
    return 0.0f;
}

__device__ __forceinline__ float sample_bicubic_nchw(
    const __half* __restrict__ in_nchw, int w, int h, int c, int ox, int oy, int scale
) {
    float y_in = (static_cast<float>(oy) + 0.5f) / static_cast<float>(scale) - 0.5f;
    float x_in = (static_cast<float>(ox) + 0.5f) / static_cast<float>(scale) - 0.5f;
    int yi = static_cast<int>(floorf(y_in));
    int xi = static_cast<int>(floorf(x_in));
    float ty = y_in - static_cast<float>(yi);
    float tx = x_in - static_cast<float>(xi);
    const __half* plane = in_nchw + static_cast<size_t>(c) * h * w;
    float wy[4], wx[4];
    float sy = 0.0f, sx = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        wy[i] = keys_cubic_weight(ty - static_cast<float>(i - 1));
        wx[i] = keys_cubic_weight(tx - static_cast<float>(i - 1));
        sy += wy[i];
        sx += wx[i];
    }
    float inv_s = 1.0f / (sy * sx);
    float acc = 0.0f;
    #pragma unroll
    for (int dy = 0; dy < 4; ++dy) {
        int yy = min(max(yi + dy - 1, 0), h - 1);
        const __half* row = plane + static_cast<size_t>(yy) * w;
        float r_acc = 0.0f;
        #pragma unroll
        for (int dx = 0; dx < 4; ++dx) {
            int xx = min(max(xi + dx - 1, 0), w - 1);
            r_acc += __half2float(row[xx]) * wx[dx];
        }
        acc += r_acc * wy[dy];
    }
    return acc * inv_s;
}

__device__ __forceinline__ void sample_surface_rgb_v2(
    const FrameDesc& in, int x, int y, float& r, float& g, float& b
) {
    x = min(max(x, 0), in.width - 1);
    y = min(max(y, 0), in.height - 1);
    float yf, u, v;
    if (in.is_p010) {
        const uint16_t* yr = reinterpret_cast<const uint16_t*>(in.y + static_cast<size_t>(y) * in.y_pitch);
        const uint16_t* uvr = reinterpret_cast<const uint16_t*>(in.uv + static_cast<size_t>(y >> 1) * in.uv_pitch);
        yf = static_cast<float>(yr[x] >> 6) * 0.25f;
        u = static_cast<float>(uvr[x & ~1] >> 6) * 0.25f;
        v = static_cast<float>(uvr[(x & ~1) + 1] >> 6) * 0.25f;
    } else {
        yf = static_cast<float>(in.y[static_cast<size_t>(y) * in.y_pitch + x]);
        const uint8_t* uvr = in.uv + static_cast<size_t>(y >> 1) * in.uv_pitch + (x & ~1);
        u = static_cast<float>(uvr[0]);
        v = static_cast<float>(uvr[1]);
    }
    const float d = u - 128.0f;
    const float e = v - 128.0f;
    if (in.full_range) {
        if (in.bt709) {
            r = yf + 1.5748000f * e;
            g = yf - 0.1873243f * d - 0.4681243f * e;
            b = yf + 1.8556000f * d;
        } else {
            r = yf + 1.4020000f * e;
            g = yf - 0.3441363f * d - 0.7141363f * e;
            b = yf + 1.7720000f * d;
        }
    } else {
        const float c = (yf - 16.0f) * 1.16438356f;
        if (in.bt709) {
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

// ============================================================================
// SM80+ Generalized p=2 polyphase stem (RGB NCHW or NV12/P010) -> NHWC [ch, cw, C]
// Tile: 8x16 = 128 coarse px/CTA, BN=64, BK=16 (12 ch + 4 zeros), 128 threads.
// Zero s_a copy via direct ldmatrix.x4 on s_in[10][18][24].
// SMEM: compute = 10*18*24*2 + 16*72*2 = 10,944 B, epilogue = 128*64*2 = 16,384 B.
// ============================================================================
template <bool FROM_SURFACE>
__global__ void __launch_bounds__(128, 4) p2_stem_mma_sm80_kernel(
    const __half* __restrict__ in_nchw,
    FrameDesc in_surf,
    int in_w, int in_h,
    const __half* __restrict__ w_kio,  // [9, 16, C]
    const __half* __restrict__ bias,   // [C]
    __half* __restrict__ out_nhwc,     // [ch, cw, C]
    int cw, int ch, int C
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int TW = 16, TH = 8, BN = 64, BK = 16;
    constexpr int IN_H = TH + 2, IN_W = TW + 2;
    constexpr int IN_STRIDE = 24;  // 48B bank-conflict-free for ldmatrix.x4
    constexpr int W_STRIDE = 72;   // 144B bank-conflict-free for ldmatrix.x4.trans

    const int bx = static_cast<int>(blockIdx.x) * TW;
    const int by = static_cast<int>(blockIdx.y) * TH;
    const int oc_base = static_cast<int>(blockIdx.z) * BN;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    __shared__ alignas(16) __half s_in[IN_H][IN_W][IN_STRIDE];
    __shared__ union {
        alignas(16) __half w[2][BK][W_STRIDE];  // 4,608 B
        alignas(16) __half acc[TH * TW * BN];   // 16,384 B
    } s_work;
    __shared__ alignas(16) __half s_b[BN];

    if (tid < BN) {
        s_b[tid] = (oc_base + tid < C) ? bias[oc_base + tid] : __float2half(0.0f);
    }

    const uint4 zero4 = make_uint4(0, 0, 0, 0);
    const bool full_n = (oc_base + BN <= C);

    auto load_w_tile = [&](__half dst[BK][W_STRIDE], int kp) {
        const __half* wbase = w_kio + static_cast<size_t>(kp) * BK * C + oc_base;
        // 16 * 64 / 8 = 128 uint4s -> 1 per thread
        const int r = tid >> 3;
        const int c8 = (tid & 7) << 3;
        if (full_n || oc_base + c8 < C) {
            cp_async16_ca_v2(&dst[r][c8], wbase + static_cast<size_t>(r) * C + c8);
        } else {
            *reinterpret_cast<uint4*>(&dst[r][c8]) = zero4;
        }
    };

    load_w_tile(s_work.w[0], 0);
    cp_async_commit_v2();

    // Load 10x18 coarse polyphase pixels (180 px across 128 threads)
    const size_t plane = static_cast<size_t>(in_w) * in_h;
    for (int idx = tid; idx < IN_H * IN_W; idx += 128) {
        const int sy = idx / IN_W;
        const int sx = idx - sy * IN_W;
        const int gy = by + sy - 1;
        const int gx = bx + sx - 1;
        __half* dst = s_in[sy][sx];
        if (gx < 0 || gx >= cw || gy < 0 || gy >= ch) {
            *reinterpret_cast<uint4*>(dst) = zero4;
            *reinterpret_cast<uint4*>(dst + 8) = zero4;
        } else {
            __half vals[16];
            #pragma unroll
            for (int py = 0; py < 2; ++py) {
                const int y = gy * 2 + py;
                #pragma unroll
                for (int px = 0; px < 2; ++px) {
                    const int x = gx * 2 + px;
                    const int ph = py * 2 + px;
                    if (x < in_w && y < in_h) {
                        if constexpr (FROM_SURFACE) {
                            float r, g, b;
                            sample_surface_rgb_v2(in_surf, x, y, r, g, b);
                            vals[ph] = __float2half(r);
                            vals[4 + ph] = __float2half(g);
                            vals[8 + ph] = __float2half(b);
                        } else {
                            const size_t off = static_cast<size_t>(y) * in_w + x;
                            vals[ph] = in_nchw[off];
                            vals[4 + ph] = in_nchw[plane + off];
                            vals[8 + ph] = in_nchw[2 * plane + off];
                        }
                    } else {
                        vals[ph] = __float2half(0.0f);
                        vals[4 + ph] = __float2half(0.0f);
                        vals[8 + ph] = __float2half(0.0f);
                    }
                }
            }
            vals[12] = __float2half(0.0f);
            vals[13] = __float2half(0.0f);
            vals[14] = __float2half(0.0f);
            vals[15] = __float2half(0.0f);
            *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(vals);
            *reinterpret_cast<uint4*>(dst + 8) = *reinterpret_cast<const uint4*>(vals + 8);
        }
    }
    cp_async_wait_all_v2();
    __syncthreads();

    const int ry0 = warp_id * 2;
    const int ry1 = ry0 + 1;
    const int a_row = lane & 15;
    const int a_col = (lane >> 4) << 3;
    const int b_row = lane & 15;
    const int b_col = (lane >> 4) << 3;

    uint32_t acc[2][8][2] = {};

    #pragma unroll
    for (int kp = 0; kp < 9; ++kp) {
        const int ky = kp / 3;
        const int kx = kp - ky * 3;
        const int cur = kp & 1;
        const int nxt = cur ^ 1;

        if (kp + 1 < 9) {
            load_w_tile(s_work.w[nxt], kp + 1);
            cp_async_commit_v2();
        }

        uint32_t a[2][4];
        ldmatrix_x4_v2(a[0], &s_in[ry0 + ky][kx + a_row][a_col]);
        ldmatrix_x4_v2(a[1], &s_in[ry1 + ky][kx + a_row][a_col]);

        #pragma unroll
        for (int np = 0; np < 4; ++np) {
            uint32_t b[4];
            ldmatrix_x4_trans_v2(b, &s_work.w[cur][b_row][np * 16 + b_col]);
            #pragma unroll
            for (int r = 0; r < 2; ++r) {
                mma_m16n8k16_f16_v2(acc[r][np * 2],     a[r], b[0], b[1], acc[r][np * 2]);
                mma_m16n8k16_f16_v2(acc[r][np * 2 + 1], a[r], b[2], b[3], acc[r][np * 2 + 1]);
            }
        }

        if (kp + 1 < 9) {
            cp_async_wait_all_v2();
            __syncthreads();
        }
    }
    __syncthreads();

    const int group = lane >> 2;
    const int tig = lane & 3;
    const int c_off0 = tig * 2;
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int ly = (r == 0 ? ry0 : ry1);
        __half2* d0 = reinterpret_cast<__half2*>(&s_work.acc[(ly * TW + group) * BN + c_off0]);
        __half2* d1 = reinterpret_cast<__half2*>(&s_work.acc[(ly * TW + group + 8) * BN + c_off0]);
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            d0[nt * 4] = *reinterpret_cast<const __half2*>(&acc[r][nt][0]);
            d1[nt * 4] = *reinterpret_cast<const __half2*>(&acc[r][nt][1]);
        }
    }
    __syncthreads();

    const __half2 zero2 = __float2half2_rn(0.0f);
    #pragma unroll
    for (int i = tid; i < (TH * TW * BN) / 8; i += 128) {
        const int pix = i >> 3;
        const int c8 = (i & 7) << 3;
        const int ly = pix / TW;
        const int lx = pix - ly * TW;
        const int gy = by + ly;
        const int gx = bx + lx;
        if (gx < cw && gy < ch && (full_n || oc_base + c8 < C)) {
            const uint4 av = *reinterpret_cast<const uint4*>(s_work.acc + (i << 3));
            const __half2* ah2 = reinterpret_cast<const __half2*>(&av);
            const __half2* bh2 = reinterpret_cast<const __half2*>(&s_b[c8]);
            uint4 packed;
            __half2* oh2 = reinterpret_cast<__half2*>(&packed);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                oh2[j] = __hmax2(__hadd2(ah2[j], bh2[j]), zero2);
            }
            *reinterpret_cast<uint4*>(out_nhwc + (static_cast<size_t>(gy) * cw + gx) * C + oc_base + c8) = packed;
        }
    }
#endif
}

// ============================================================================
// Generalized p=2 polyphase stem (RGB NCHW or NV12/P010) -> NHWC [ch, cw, C]
// Each CTA computes 8x8 coarse pixels x 32 output channels (10x10x16 smem input).
// ============================================================================
template <bool FROM_SURFACE>
__global__ void p2_stem_nhwc_kernel(
    const __half* __restrict__ in_nchw,
    FrameDesc in_surf,
    int in_w, int in_h,
    const __half* __restrict__ w_kio,  // [9, 16, C]
    const __half* __restrict__ bias,   // [C]
    __half* __restrict__ out_nhwc,     // [ch, cw, C]
    int cw, int ch, int C
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    constexpr int TW = 8, TH = 8, BN = 32;
    const int bx = blockIdx.x * TW;
    const int by = blockIdx.y * TH;
    const int oc_base = blockIdx.z * BN;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;

    __shared__ __half s_in[10][10][16];
    __shared__ __half s_a[64][16];
    __shared__ __half s_w[16][BN];
    __shared__ float s_out[64][BN];

    // Load 10x10 coarse polyphase pixels (each gathers 2x2 RGB -> 12 ch + 4 zeros)
    for (int idx = tid; idx < 100; idx += blockDim.x) {
        int sy = idx / 10;
        int sx = idx % 10;
        int gy = by + sy - 1;
        int gx = bx + sx - 1;
        __half* dst = s_in[sy][sx];
        if (gx < 0 || gx >= cw || gy < 0 || gy >= ch) {
            #pragma unroll
            for (int c = 0; c < 16; ++c) dst[c] = __float2half(0.0f);
        } else {
            #pragma unroll
            for (int py = 0; py < 2; ++py) {
                int y = gy * 2 + py;
                #pragma unroll
                for (int px = 0; px < 2; ++px) {
                    int x = gx * 2 + px;
                    int ph = py * 2 + px;
                    if (x < in_w && y < in_h) {
                        if constexpr (FROM_SURFACE) {
                            float r, g, b;
                            sample_surface_rgb_v2(in_surf, x, y, r, g, b);
                            dst[ph] = __float2half(r);
                            dst[4 + ph] = __float2half(g);
                            dst[8 + ph] = __float2half(b);
                        } else {
                            size_t off = static_cast<size_t>(y) * in_w + x;
                            size_t plane = static_cast<size_t>(in_w) * in_h;
                            dst[ph] = in_nchw[off];
                            dst[4 + ph] = in_nchw[plane + off];
                            dst[8 + ph] = in_nchw[2 * plane + off];
                        }
                    } else {
                        dst[ph] = __float2half(0.0f);
                        dst[4 + ph] = __float2half(0.0f);
                        dst[8 + ph] = __float2half(0.0f);
                    }
                }
            }
            dst[12] = __float2half(0.0f);
            dst[13] = __float2half(0.0f);
            dst[14] = __float2half(0.0f);
            dst[15] = __float2half(0.0f);
        }
    }
    __syncthreads();

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2];
    wmma::fill_fragment(acc[0], 0.0f);
    wmma::fill_fragment(acc[1], 0.0f);

    for (int k = 0; k < 9; ++k) {
        int ky = k / 3, kx = k % 3;
        // Pack 64x16 A matrix
        for (int idx = tid; idx < 64 * 2; idx += blockDim.x) {
            int p = idx >> 1;
            int c8 = (idx & 1) << 3;
            int py = p >> 3, px = p & 7;
            *reinterpret_cast<uint4*>(&s_a[p][c8]) =
                *reinterpret_cast<const uint4*>(&s_in[py + ky][px + kx][c8]);
        }
        // Load 16x32 weight slice (guarded for C not divisible by 32)
        const __half* wbase = w_kio + static_cast<size_t>(k) * 16 * C + oc_base;
        for (int idx = tid; idx < 16 * 4; idx += blockDim.x) {
            int r = idx >> 2;
            int c8 = (idx & 3) << 3;
            if (oc_base + c8 < C) {
                *reinterpret_cast<uint4*>(&s_w[r][c8]) =
                    __ldg(reinterpret_cast<const uint4*>(wbase + r * C + c8));
            } else {
                *reinterpret_cast<uint4*>(&s_w[r][c8]) = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> fb0, fb1;
        wmma::load_matrix_sync(fa, &s_a[warp * 16][0], 16);
        wmma::load_matrix_sync(fb0, &s_w[0][0], BN);
        wmma::load_matrix_sync(fb1, &s_w[0][16], BN);
        wmma::mma_sync(acc[0], fa, fb0, acc[0]);
        wmma::mma_sync(acc[1], fa, fb1, acc[1]);
        __syncthreads();
    }

    wmma::store_matrix_sync(&s_out[warp * 16][0], acc[0], BN, wmma::mem_row_major);
    wmma::store_matrix_sync(&s_out[warp * 16][16], acc[1], BN, wmma::mem_row_major);
    __syncthreads();

    for (int idx = tid; idx < 64 * 4; idx += blockDim.x) {
        int p = idx >> 2;
        int c8 = (idx & 3) << 3;
        int py = p >> 3, px = p & 7;
        int gy = by + py, gx = bx + px;
        if (gx < cw && gy < ch && (oc_base + c8) < C) {
            uint4 packed;
            __half2* op = reinterpret_cast<__half2*>(&packed);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float v0 = fmaxf(s_out[p][c8 + 2 * j] + __half2float(bias[oc_base + c8 + 2 * j]), 0.0f);
                float v1 = fmaxf(s_out[p][c8 + 2 * j + 1] + __half2float(bias[oc_base + c8 + 2 * j + 1]), 0.0f);
                op[j] = __floats2half2_rn(v0, v1);
            }
            *reinterpret_cast<uint4*>(out_nhwc + (static_cast<size_t>(gy) * cw + gx) * C + oc_base + c8) = packed;
        }
    }
#endif
}

// ============================================================================
// SM80+ (Ampere/Ada/Blackwell) High-Throughput 3x3 Implicit-GEMM
// Direct ldmatrix.x4 from s_in (zero s_a copy), double-buffered L1-cached
// weights (cp.async.ca), mma.sync.aligned.m16n8k16.f16, optional fused residual.
// Tile: 8x16 = 128 px/CTA, BN=64, BK=32, 128 threads (4 warps).
// SMEM: compute = 23,616 B, epilogue = 16,384 B (union -> 4 CTAs/SM on SM86).
// ============================================================================
template <bool APPLY_RELU, bool FP32_ACC = false>
__global__ void __launch_bounds__(128, FP32_ACC ? 3 : 4) conv3x3_tc_mma_sm80_kernel(
    const __half* __restrict__ in_nhwc,   // [ch, cw, Cin]
    const __half* __restrict__ w_kio,     // [9, Cin, Cout]
    const __half* __restrict__ bias,      // [Cout]
    const __half* __restrict__ res_nhwc,  // optional residual [ch, cw, Cout]
    __half* __restrict__ out_nhwc,        // [ch, cw, Cout]
    int cw, int ch, int Cin, int Cout,
    int grid_x, int grid_y, int swizzle_log2
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int TW = 16, TH = 8, BN = 64, BK = 32;
    constexpr int IN_H = TH + 2, IN_W = TW + 2;
    constexpr int IN_STRIDE = 40;  // 80B bank-conflict-free for ldmatrix.x4
    constexpr int W_STRIDE = 72;   // 144B bank-conflict-free for ldmatrix.x4.trans

    int tile_x, tile_y;
    if (!swizzle_cta_2d_v2(grid_x, grid_y, swizzle_log2, tile_x, tile_y)) return;

    const int oc_base = static_cast<int>(blockIdx.z) * BN;
    const int bx = tile_x * TW;
    const int by = tile_y * TH;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    extern __shared__ unsigned char smem_raw[];
    __half (*s_in)[IN_W][IN_STRIDE] = reinterpret_cast<__half (*)[IN_W][IN_STRIDE]>(smem_raw);
    __half (*s_w)[BK][W_STRIDE] = reinterpret_cast<__half (*)[BK][W_STRIDE]>(
        smem_raw + IN_H * IN_W * IN_STRIDE * sizeof(__half)
    );
    __half* s_acc = reinterpret_cast<__half*>(smem_raw);  // [128 * 64] = 16,384 B

    __shared__ alignas(16) __half s_b[BN];
    if (tid < BN) {
        s_b[tid] = (oc_base + tid < Cout) ? bias[oc_base + tid] : __float2half(0.0f);
    }

    const int ry0 = warp_id * 2;
    const int ry1 = ry0 + 1;
    const int a_row = lane & 15;
    const int a_col = (lane >> 4) << 3;
    const int b_row = lane & 15;
    const int b_col = (lane >> 4) << 3;

    uint32_t acc16[2][8][2] = {};
    float acc32[2][8][4] = {};
    const uint4 zero4 = make_uint4(0, 0, 0, 0);
    const bool full_n = (oc_base + BN <= Cout);

    auto load_w_tile = [&](__half dst[BK][W_STRIDE], int kp, int ic) {
        const __half* wbase = w_kio + (static_cast<size_t>(kp) * Cin + ic) * Cout + oc_base;
        // 32 * 64 / 8 = 256 uint4s -> 2 per thread
        #pragma unroll
        for (int i = tid; i < BK * (BN / 8); i += 128) {
            const int r = i >> 3;
            const int c8 = (i & 7) << 3;
            const bool valid_r = (ic + r < Cin);
            const bool valid_c = full_n || (oc_base + c8 < Cout);
            if (valid_r && valid_c) {
                cp_async16_ca_v2(&dst[r][c8], wbase + static_cast<size_t>(r) * Cout + c8);
            } else {
                *reinterpret_cast<uint4*>(&dst[r][c8]) = zero4;
            }
        }
    };

    for (int ic = 0; ic < Cin; ic += BK) {
        const bool full_k = (ic + BK <= Cin);
        // Load 10 x 18 x 32 halfs = 720 uint4s via cp.async.cg (L2-streaming)
        for (int i = tid; i < IN_H * IN_W * (BK / 8); i += 128) {
            const int pix = i >> 2;
            const int c8 = (i & 3) << 3;
            const int sy = pix / IN_W;
            const int sx = pix - sy * IN_W;
            const int gy = by + sy - 1;
            const int gx = bx + sx - 1;
            if (gx >= 0 && gx < cw && gy >= 0 && gy < ch && (full_k || ic + c8 < Cin)) {
                cp_async16_v2(&s_in[sy][sx][c8], in_nhwc + (static_cast<size_t>(gy) * cw + gx) * Cin + ic + c8);
            } else {
                *reinterpret_cast<uint4*>(&s_in[sy][sx][c8]) = zero4;
            }
        }
        load_w_tile(s_w[0], 0, ic);
        cp_async_commit_v2();
        cp_async_wait_all_v2();
        __syncthreads();

        #pragma unroll
        for (int kp = 0; kp < 9; ++kp) {
            const int ky = kp / 3;
            const int kx = kp - ky * 3;
            const int cur = kp & 1;
            const int nxt = cur ^ 1;

            if (kp + 1 < 9) {
                load_w_tile(s_w[nxt], kp + 1, ic);
                cp_async_commit_v2();
            }

            uint32_t a0[2][4], a1[2][4];
            #pragma unroll
            for (int r = 0; r < 2; ++r) {
                const int sy = (r == 0 ? ry0 : ry1) + ky;
                ldmatrix_x4_v2(a0[r], &s_in[sy][kx + a_row][a_col]);
                ldmatrix_x4_v2(a1[r], &s_in[sy][kx + a_row][16 + a_col]);
            }

            #pragma unroll
            for (int np = 0; np < 4; ++np) {
                const int n_off = np * 16;
                uint32_t b_k0[4], b_k1[4];
                ldmatrix_x4_trans_v2(b_k0, &s_w[cur][b_row][n_off + b_col]);
                ldmatrix_x4_trans_v2(b_k1, &s_w[cur][16 + b_row][n_off + b_col]);
                #pragma unroll
                for (int r = 0; r < 2; ++r) {
                    if constexpr (FP32_ACC) {
                        mma_m16n8k16_f32_v2(acc32[r][np * 2],     a0[r], b_k0[0], b_k0[1], acc32[r][np * 2]);
                        mma_m16n8k16_f32_v2(acc32[r][np * 2 + 1], a0[r], b_k0[2], b_k0[3], acc32[r][np * 2 + 1]);
                        mma_m16n8k16_f32_v2(acc32[r][np * 2],     a1[r], b_k1[0], b_k1[1], acc32[r][np * 2]);
                        mma_m16n8k16_f32_v2(acc32[r][np * 2 + 1], a1[r], b_k1[2], b_k1[3], acc32[r][np * 2 + 1]);
                    } else {
                        mma_m16n8k16_f16_v2(acc16[r][np * 2],     a0[r], b_k0[0], b_k0[1], acc16[r][np * 2]);
                        mma_m16n8k16_f16_v2(acc16[r][np * 2 + 1], a0[r], b_k0[2], b_k0[3], acc16[r][np * 2 + 1]);
                        mma_m16n8k16_f16_v2(acc16[r][np * 2],     a1[r], b_k1[0], b_k1[1], acc16[r][np * 2]);
                        mma_m16n8k16_f16_v2(acc16[r][np * 2 + 1], a1[r], b_k1[2], b_k1[3], acc16[r][np * 2 + 1]);
                    }
                }
            }

            if (kp + 1 < 9) {
                cp_async_wait_all_v2();
                __syncthreads();
            }
        }
        __syncthreads();
    }

    // Stage FP16 accumulators through s_acc for coalesced uint4 stores
    const int group = lane >> 2;
    const int tig = lane & 3;
    const int c_off0 = tig * 2;
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int ly = (r == 0 ? ry0 : ry1);
        __half2* d0 = reinterpret_cast<__half2*>(&s_acc[(ly * TW + group) * BN + c_off0]);
        __half2* d1 = reinterpret_cast<__half2*>(&s_acc[(ly * TW + group + 8) * BN + c_off0]);
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            if constexpr (FP32_ACC) {
                d0[nt * 4] = __floats2half2_rn(acc32[r][nt][0], acc32[r][nt][1]);
                d1[nt * 4] = __floats2half2_rn(acc32[r][nt][2], acc32[r][nt][3]);
            } else {
                d0[nt * 4] = *reinterpret_cast<const __half2*>(&acc16[r][nt][0]);
                d1[nt * 4] = *reinterpret_cast<const __half2*>(&acc16[r][nt][1]);
            }
        }
    }
    __syncthreads();

    const __half2 zero2 = __float2half2_rn(0.0f);
    // 128 * 64 / 8 = 1024 uint4s -> 8 per thread
    #pragma unroll
    for (int i = tid; i < (TH * TW * BN) / 8; i += 128) {
        const int pix = i >> 3;
        const int c8 = (i & 7) << 3;
        const int ly = pix / TW;
        const int lx = pix - ly * TW;
        const int gy = by + ly;
        const int gx = bx + lx;
        if (gx < cw && gy < ch && (full_n || oc_base + c8 < Cout)) {
            const size_t goff = (static_cast<size_t>(gy) * cw + gx) * Cout + oc_base + c8;
            const uint4 av = *reinterpret_cast<const uint4*>(s_acc + (i << 3));
            const __half2* ah2 = reinterpret_cast<const __half2*>(&av);
            const __half2* bh2 = reinterpret_cast<const __half2*>(&s_b[c8]);
            uint4 rv;
            const __half2* rh2 = reinterpret_cast<const __half2*>(&rv);
            if (res_nhwc != nullptr) {
                rv = *reinterpret_cast<const uint4*>(res_nhwc + goff);
            }
            uint4 packed;
            __half2* oh2 = reinterpret_cast<__half2*>(&packed);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                __half2 v = __hadd2(ah2[j], bh2[j]);
                if constexpr (APPLY_RELU) v = __hmax2(v, zero2);
                if (res_nhwc != nullptr) v = __hadd2(v, rh2[j]);
                oh2[j] = v;
            }
            *reinterpret_cast<uint4*>(out_nhwc + goff) = packed;
        }
    }
#endif
}

// ============================================================================
// Generalized Tensor Core 3x3 Implicit-GEMM (SM75 Turing wmma fallback)
// Works for ANY Cin, Cout that are multiples of 16.
// Tile: BM=64 (8x8), BN=64, BK=16, 256 threads (8 warps: 4x2 grid, 2 accs/warp)
// ============================================================================
template <bool APPLY_RELU>
__global__ void conv3x3_tc_nhwc_kernel(
    const __half* __restrict__ in_nhwc,  // [ch, cw, Cin]
    const __half* __restrict__ w_kio,    // [9, Cin, Cout]
    const __half* __restrict__ bias,     // [Cout]
    const __half* __restrict__ res_nhwc, // optional residual [ch, cw, Cout]
    __half* __restrict__ out_nhwc,       // [ch, cw, Cout]
    int cw, int ch, int Cin, int Cout
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    constexpr int TW = 8, TH = 8, BN = 64, BK = 16;
    const int bx = blockIdx.x * TW;
    const int by = blockIdx.y * TH;
    const int oc_base = blockIdx.z * BN;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int wm = warp >> 1;   // 0..3 -> 16px slice of BM=64
    const int wn = warp & 1;    // 0..1 -> 32ch slice of BN=64

    extern __shared__ unsigned char smem_raw[];
    __half (*s_in)[10][BK] = reinterpret_cast<__half (*)[10][BK]>(smem_raw);
    __half (*s_a)[BK] = reinterpret_cast<__half (*)[BK]>(smem_raw + 10 * 10 * BK * sizeof(__half));
    __half (*s_w)[BN] = reinterpret_cast<__half (*)[BN]>(smem_raw + (10 * 10 + 64) * BK * sizeof(__half));
    float (*s_out)[BN] = reinterpret_cast<float (*)[BN]>(smem_raw);

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2];
    wmma::fill_fragment(acc[0], 0.0f);
    wmma::fill_fragment(acc[1], 0.0f);

    const uint4 zero4 = make_uint4(0, 0, 0, 0);
    for (int ic = 0; ic < Cin; ic += BK) {
        // Load 10x10x16 input halo (200 uint4 loads across 256 threads)
        if (tid < 200) {
            int p = tid >> 1;
            int c8 = (tid & 1) << 3;
            int sy = p / 10;
            int sx = p % 10;
            int gy = by + sy - 1;
            int gx = bx + sx - 1;
            if (gx >= 0 && gx < cw && gy >= 0 && gy < ch) {
                cp_async16_v2(&s_in[sy][sx][c8], in_nhwc + (static_cast<size_t>(gy) * cw + gx) * Cin + ic + c8);
            } else {
                *reinterpret_cast<uint4*>(&s_in[sy][sx][c8]) = zero4;
            }
        }
        cp_async_wait_v2();
        __syncthreads();

        for (int k = 0; k < 9; ++k) {
            int ky = k / 3, kx = k % 3;
            // Pack 64x16 A (128 uint4)
            if (tid < 128) {
                int p = tid >> 1;
                int c8 = (tid & 1) << 3;
                int py = p >> 3, px = p & 7;
                *reinterpret_cast<uint4*>(&s_a[p][c8]) =
                    *reinterpret_cast<const uint4*>(&s_in[py + ky][px + kx][c8]);
            }
            // Load 16x64 W (128 uint4, guarded for Cout not divisible by 64)
            const __half* wbase = w_kio + (static_cast<size_t>(k) * Cin + ic) * Cout + oc_base;
            if (tid >= 128) {
                int wi = tid - 128;
                int r = wi >> 3;
                int c8 = (wi & 7) << 3;
                if (oc_base + c8 < Cout) {
                    cp_async16_v2(&s_w[r][c8], wbase + r * Cout + c8);
                } else {
                    *reinterpret_cast<uint4*>(&s_w[r][c8]) = zero4;
                }
            }
            cp_async_wait_v2();
            __syncthreads();

            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> fb0, fb1;
            wmma::load_matrix_sync(fa, &s_a[wm * 16][0], BK);
            wmma::load_matrix_sync(fb0, &s_w[0][wn * 32], BN);
            wmma::load_matrix_sync(fb1, &s_w[0][wn * 32 + 16], BN);
            wmma::mma_sync(acc[0], fa, fb0, acc[0]);
            wmma::mma_sync(acc[1], fa, fb1, acc[1]);
            __syncthreads();
        }
    }

    // Reuse smem_raw as [64][64] float epilogue staging
    wmma::store_matrix_sync(&s_out[wm * 16][wn * 32], acc[0], BN, wmma::mem_row_major);
    wmma::store_matrix_sync(&s_out[wm * 16][wn * 32 + 16], acc[1], BN, wmma::mem_row_major);
    __syncthreads();

    // Write 64 * 64 = 4096 halfs = 512 uint4 across 256 threads (2 stores/thread)
    for (int idx = tid; idx < 512; idx += blockDim.x) {
        int p = idx >> 3;
        int c8 = (idx & 7) << 3;
        int py = p >> 3, px = p & 7;
        int gy = by + py, gx = bx + px;
        if (gx < cw && gy < ch && (oc_base + c8) < Cout) {
            const size_t goff = (static_cast<size_t>(gy) * cw + gx) * Cout + oc_base + c8;
            uint4 rv;
            const __half2* rp = reinterpret_cast<const __half2*>(&rv);
            if (res_nhwc != nullptr) rv = *reinterpret_cast<const uint4*>(res_nhwc + goff);
            uint4 packed;
            __half2* op = reinterpret_cast<__half2*>(&packed);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float v0 = s_out[p][c8 + 2 * j] + __half2float(bias[oc_base + c8 + 2 * j]);
                float v1 = s_out[p][c8 + 2 * j + 1] + __half2float(bias[oc_base + c8 + 2 * j + 1]);
                if constexpr (APPLY_RELU) {
                    v0 = fmaxf(v0, 0.0f);
                    v1 = fmaxf(v1, 0.0f);
                }
                if (res_nhwc != nullptr) {
                    float2 rf = __half22float2(rp[j]);
                    v0 += rf.x;
                    v1 += rf.y;
                }
                op[j] = __floats2half2_rn(v0, v1);
            }
            *reinterpret_cast<uint4*>(out_nhwc + goff) = packed;
        }
    }
#endif
}

// ============================================================================
// SM80+ Fused 1x1 Gate + Residual: out = (x + r) * (1 + g(Wg @ r + bg))
// BM=128, BN=64, BK=32, 128 threads (4 warps), double-buffered s_a & s_w.
// SMEM: 2*128*40*2 + 2*32*72*2 = 29,696 B (3 CTAs/SM on SM86).
// ============================================================================
__global__ void __launch_bounds__(128, 3) gate_1x1_res_mma_sm80_kernel(
    const __half* __restrict__ x_nhwc,
    const __half* __restrict__ r_nhwc,
    const __half* __restrict__ wg_io,  // [C, C]
    const __half* __restrict__ bg,     // [C]
    GateKind gate_kind,
    __half* __restrict__ out_nhwc,
    int total_px, int C
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int BM = 128, BN = 64, BK = 32;
    constexpr int A_STRIDE = 40;
    constexpr int W_STRIDE = 72;

    const int p_base = static_cast<int>(blockIdx.x) * BM;
    const int oc_base = static_cast<int>(blockIdx.y) * BN;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    extern __shared__ unsigned char smem_raw[];
    __half (*s_a)[BM][A_STRIDE] = reinterpret_cast<__half (*)[BM][A_STRIDE]>(smem_raw);
    __half (*s_w)[BK][W_STRIDE] = reinterpret_cast<__half (*)[BK][W_STRIDE]>(
        smem_raw + 2 * BM * A_STRIDE * sizeof(__half)
    );
    __half* s_acc = reinterpret_cast<__half*>(smem_raw);

    __shared__ alignas(16) __half s_bg[BN];
    if (tid < BN) {
        s_bg[tid] = (oc_base + tid < C) ? bg[oc_base + tid] : __float2half(0.0f);
    }

    const uint4 zero4 = make_uint4(0, 0, 0, 0);
    const bool full_n = (oc_base + BN <= C);
    const bool full_m = (p_base + BM <= total_px);
    const int n_steps = (C + BK - 1) / BK;

    auto issue_step = [&](int buf, int ic) {
        const bool full_k = (ic + BK <= C);
        // s_a: 128 * 32 / 8 = 512 uint4s -> 4 per thread
        #pragma unroll
        for (int i = tid; i < BM * (BK / 8); i += 128) {
            const int p = i >> 2;
            const int c8 = (i & 3) << 3;
            const int gp = p_base + p;
            if ((full_m || gp < total_px) && (full_k || ic + c8 < C)) {
                cp_async16_v2(&s_a[buf][p][c8], r_nhwc + static_cast<size_t>(gp) * C + ic + c8);
            } else {
                *reinterpret_cast<uint4*>(&s_a[buf][p][c8]) = zero4;
            }
        }
        // s_w: 32 * 64 / 8 = 256 uint4s -> 2 per thread
        #pragma unroll
        for (int i = tid; i < BK * (BN / 8); i += 128) {
            const int r = i >> 3;
            const int c8 = (i & 7) << 3;
            if ((full_k || ic + r < C) && (full_n || oc_base + c8 < C)) {
                cp_async16_ca_v2(&s_w[buf][r][c8], wg_io + static_cast<size_t>(ic + r) * C + oc_base + c8);
            } else {
                *reinterpret_cast<uint4*>(&s_w[buf][r][c8]) = zero4;
            }
        }
    };

    const int m0 = warp_id * 32;
    const int a_row = lane & 15;
    const int a_col = (lane >> 4) << 3;
    const int b_row = lane & 15;
    const int b_col = (lane >> 4) << 3;

    uint32_t acc[2][8][2] = {};

    issue_step(0, 0);
    cp_async_commit_v2();
    cp_async_wait_all_v2();
    __syncthreads();

    for (int st = 0; st < n_steps; ++st) {
        const int cur = st & 1;
        const int nxt = cur ^ 1;
        if (st + 1 < n_steps) {
            issue_step(nxt, (st + 1) * BK);
            cp_async_commit_v2();
        }

        uint32_t a0[2][4], a1[2][4];
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int mr = m0 + r * 16 + a_row;
            ldmatrix_x4_v2(a0[r], &s_a[cur][mr][a_col]);
            ldmatrix_x4_v2(a1[r], &s_a[cur][mr][16 + a_col]);
        }

        #pragma unroll
        for (int np = 0; np < 4; ++np) {
            const int n_off = np * 16;
            uint32_t b_k0[4], b_k1[4];
            ldmatrix_x4_trans_v2(b_k0, &s_w[cur][b_row][n_off + b_col]);
            ldmatrix_x4_trans_v2(b_k1, &s_w[cur][16 + b_row][n_off + b_col]);
            #pragma unroll
            for (int r = 0; r < 2; ++r) {
                mma_m16n8k16_f16_v2(acc[r][np * 2],     a0[r], b_k0[0], b_k0[1], acc[r][np * 2]);
                mma_m16n8k16_f16_v2(acc[r][np * 2 + 1], a0[r], b_k0[2], b_k0[3], acc[r][np * 2 + 1]);
                mma_m16n8k16_f16_v2(acc[r][np * 2],     a1[r], b_k1[0], b_k1[1], acc[r][np * 2]);
                mma_m16n8k16_f16_v2(acc[r][np * 2 + 1], a1[r], b_k1[2], b_k1[3], acc[r][np * 2 + 1]);
            }
        }

        if (st + 1 < n_steps) {
            cp_async_wait_all_v2();
            __syncthreads();
        }
    }
    __syncthreads();

    const int group = lane >> 2;
    const int tig = lane & 3;
    const int c_off0 = tig * 2;
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int mr = m0 + r * 16;
        __half2* d0 = reinterpret_cast<__half2*>(&s_acc[(mr + group) * BN + c_off0]);
        __half2* d1 = reinterpret_cast<__half2*>(&s_acc[(mr + group + 8) * BN + c_off0]);
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            d0[nt * 4] = *reinterpret_cast<const __half2*>(&acc[r][nt][0]);
            d1[nt * 4] = *reinterpret_cast<const __half2*>(&acc[r][nt][1]);
        }
    }
    __syncthreads();

    const bool use_tanh = (gate_kind == GateKind::Tanh);
    for (int i = tid; i < (BM * BN) / 8; i += 128) {
        const int p = i >> 3;
        const int c8 = (i & 7) << 3;
        const int gp = p_base + p;
        if ((full_m || gp < total_px) && (full_n || oc_base + c8 < C)) {
            const size_t off = static_cast<size_t>(gp) * C + oc_base + c8;
            const uint4 xv = *reinterpret_cast<const uint4*>(x_nhwc + off);
            const uint4 rv = *reinterpret_cast<const uint4*>(r_nhwc + off);
            const uint4 gv = *reinterpret_cast<const uint4*>(s_acc + (i << 3));
            const __half2* xp = reinterpret_cast<const __half2*>(&xv);
            const __half2* rp = reinterpret_cast<const __half2*>(&rv);
            const __half2* gp2 = reinterpret_cast<const __half2*>(&gv);
            const __half2* bp2 = reinterpret_cast<const __half2*>(&s_bg[c8]);
            uint4 ov;
            __half2* op = reinterpret_cast<__half2*>(&ov);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 xf = __half22float2(xp[j]);
                float2 rf = __half22float2(rp[j]);
                float2 gf = __half22float2(__hadd2(gp2[j], bp2[j]));
                if (use_tanh) {
                    gf.x = 0.5f * fast_tanh_v2(gf.x);
                    gf.y = 0.5f * fast_tanh_v2(gf.y);
                }
                op[j] = __floats2half2_rn((xf.x + rf.x) * (1.0f + gf.x), (xf.y + rf.y) * (1.0f + gf.y));
            }
            *reinterpret_cast<uint4*>(out_nhwc + off) = ov;
        }
    }
#endif
}

// ============================================================================
// Fused 1x1 Gate + Residual (SM75 wmma fallback)
// ============================================================================
__global__ void gate_1x1_res_kernel(
    const __half* __restrict__ x_nhwc,
    const __half* __restrict__ r_nhwc,
    const __half* __restrict__ wg_io,  // [C, C] or nullptr
    const __half* __restrict__ bg,     // [C] or nullptr
    GateKind gate_kind,
    __half* __restrict__ out_nhwc,
    int total_px, int C
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    constexpr int BM = 64, BN = 64, BK = 16;
    const int p_base = blockIdx.x * BM;
    const int oc_base = blockIdx.y * BN;
    const int tid = threadIdx.x;

    if (gate_kind == GateKind::None || wg_io == nullptr) {
        for (int idx = tid; idx < BM * (BN / 8); idx += blockDim.x) {
            int p = p_base + (idx >> 3);
            int c8 = oc_base + ((idx & 7) << 3);
            if (p < total_px && c8 < C) {
                size_t off = static_cast<size_t>(p) * C + c8;
                uint4 xv = *reinterpret_cast<const uint4*>(x_nhwc + off);
                uint4 rv = *reinterpret_cast<const uint4*>(r_nhwc + off);
                uint4 ov;
                const __half2* xp = reinterpret_cast<const __half2*>(&xv);
                const __half2* rp = reinterpret_cast<const __half2*>(&rv);
                __half2* op = reinterpret_cast<__half2*>(&ov);
                #pragma unroll
                for (int j = 0; j < 4; ++j) op[j] = __hadd2(xp[j], rp[j]);
                *reinterpret_cast<uint4*>(out_nhwc + off) = ov;
            }
        }
        return;
    }

    const int warp = tid >> 5;
    const int wm = warp >> 1;
    const int wn = warp & 1;

    extern __shared__ unsigned char smem_raw[];
    __half (*s_a)[BK] = reinterpret_cast<__half (*)[BK]>(smem_raw);
    __half (*s_w)[BN] = reinterpret_cast<__half (*)[BN]>(smem_raw + BM * BK * sizeof(__half));
    float (*s_out)[BN] = reinterpret_cast<float (*)[BN]>(smem_raw);

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2];
    wmma::fill_fragment(acc[0], 0.0f);
    wmma::fill_fragment(acc[1], 0.0f);
    const uint4 zero4 = make_uint4(0, 0, 0, 0);

    for (int ic = 0; ic < C; ic += BK) {
        if (tid < 128) {
            int p = tid >> 1;
            int c8 = (tid & 1) << 3;
            int gp = p_base + p;
            if (gp < total_px && (ic + c8) < C) {
                cp_async16_v2(&s_a[p][c8], r_nhwc + static_cast<size_t>(gp) * C + ic + c8);
            } else {
                *reinterpret_cast<uint4*>(&s_a[p][c8]) = zero4;
            }
        } else {
            int wi = tid - 128;
            int r = wi >> 3;
            int c8 = (wi & 7) << 3;
            if (oc_base + c8 < C) {
                cp_async16_v2(&s_w[r][c8], wg_io + static_cast<size_t>(ic + r) * C + oc_base + c8);
            } else {
                *reinterpret_cast<uint4*>(&s_w[r][c8]) = zero4;
            }
        }
        cp_async_wait_v2();
        __syncthreads();

        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> fb0, fb1;
        wmma::load_matrix_sync(fa, &s_a[wm * 16][0], BK);
        wmma::load_matrix_sync(fb0, &s_w[0][wn * 32], BN);
        wmma::load_matrix_sync(fb1, &s_w[0][wn * 32 + 16], BN);
        wmma::mma_sync(acc[0], fa, fb0, acc[0]);
        wmma::mma_sync(acc[1], fa, fb1, acc[1]);
        __syncthreads();
    }

    wmma::store_matrix_sync(&s_out[wm * 16][wn * 32], acc[0], BN, wmma::mem_row_major);
    wmma::store_matrix_sync(&s_out[wm * 16][wn * 32 + 16], acc[1], BN, wmma::mem_row_major);
    __syncthreads();

    for (int idx = tid; idx < 512; idx += blockDim.x) {
        int p = idx >> 3;
        int c8 = (idx & 7) << 3;
        int gp = p_base + p;
        if (gp < total_px && (oc_base + c8) < C) {
            size_t off = static_cast<size_t>(gp) * C + oc_base + c8;
            uint4 xv = *reinterpret_cast<const uint4*>(x_nhwc + off);
            uint4 rv = *reinterpret_cast<const uint4*>(r_nhwc + off);
            const __half2* xp = reinterpret_cast<const __half2*>(&xv);
            const __half2* rp = reinterpret_cast<const __half2*>(&rv);
            uint4 ov;
            __half2* op = reinterpret_cast<__half2*>(&ov);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 xf = __half22float2(xp[j]);
                float2 rf = __half22float2(rp[j]);
                float g0 = s_out[p][c8 + 2 * j] + __half2float(bg[oc_base + c8 + 2 * j]);
                float g1 = s_out[p][c8 + 2 * j + 1] + __half2float(bg[oc_base + c8 + 2 * j + 1]);
                if (gate_kind == GateKind::Tanh) {
                    g0 = 0.5f * tanhf(g0);
                    g1 = 0.5f * tanhf(g1);
                }
                op[j] = __floats2half2_rn((xf.x + rf.x) * (1.0f + g0), (xf.y + rf.y) * (1.0f + g1));
            }
            *reinterpret_cast<uint4*>(out_nhwc + off) = ov;
        }
    }
#endif
}

// ============================================================================
// Phase shuffle + aligned bicubic skip -> RGB FP16 NCHW or NV12/P010 surface
// ============================================================================
__global__ void p2_shuffle_skip_rgb_kernel(
    const __half* __restrict__ head_nhwc,  // [ch, cw, out_c_pad]
    const __half* __restrict__ in_nchw,    // [1, 3, H, W]
    __half* __restrict__ out_nchw,         // [1, 3, H*s, W*s]
    int w, int h, int cw, int out_c_pad, int scale
) {
    int ox = blockIdx.x * blockDim.x + threadIdx.x;
    int oy = blockIdx.y * blockDim.y + threadIdx.y;
    int ow = w * scale, oh = h * scale;
    if (ox >= ow || oy >= oh) return;

    int ps = 2 * scale;
    int cy = oy / ps;
    int cx = ox / ps;
    int py = oy - cy * ps;
    int px = ox - cx * ps;
    const __half* hptr = head_nhwc + (static_cast<size_t>(cy) * cw + cx) * out_c_pad;
    size_t plane = static_cast<size_t>(ow) * oh;
    size_t ooff = static_cast<size_t>(oy) * ow + ox;
    int phase_n = ps * ps;

    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        float dy = __half2float(hptr[(c * phase_n) + py * ps + px]);
        float base = sample_bicubic_nchw(in_nchw, w, h, c, ox, oy, scale);
        out_nchw[c * plane + ooff] = __float2half(fminf(fmaxf(base + dy, 0.0f), 1.0f));
    }
}

__global__ void p2_shuffle_skip_surface_kernel(
    const __half* __restrict__ head_nhwc,
    FrameDesc in_surf,
    OutputFrameDesc out_surf,
    int cw, int out_c_pad, int scale
) {
    // Each 16x16 CTA emits 32x32 output pixels (16x16 2x2 UV blocks).
    // Cooperatively load the required LR RGB window once into shared memory
    // (<= 20x20 for s=2, <= 16x16 for s=3, <= 12x12 for s=4).
    const int block_ox0 = static_cast<int>(blockIdx.x) * 32;
    const int block_oy0 = static_cast<int>(blockIdx.y) * 32;
    const int lx_base = static_cast<int>(floorf((static_cast<float>(block_ox0) + 0.5f) / static_cast<float>(scale) - 0.5f)) - 1;
    const int ly_base = static_cast<int>(floorf((static_cast<float>(block_oy0) + 0.5f) / static_cast<float>(scale) - 0.5f)) - 1;
    const int lx_max = static_cast<int>(floorf((static_cast<float>(block_ox0 + 31) + 0.5f) / static_cast<float>(scale) - 0.5f)) + 2;
    const int ly_max = static_cast<int>(floorf((static_cast<float>(block_oy0 + 31) + 0.5f) / static_cast<float>(scale) - 0.5f)) + 2;
    const int lw = min(lx_max - lx_base + 1, 22);
    const int lh = min(ly_max - ly_base + 1, 22);

    __shared__ float s_r[22][22];
    __shared__ float s_g[22][22];
    __shared__ float s_b[22][22];

    const int tid = threadIdx.y * 16 + threadIdx.x;
    const int total_lr = lw * lh;
    for (int idx = tid; idx < total_lr; idx += 256) {
        const int sy = idx / lw;
        const int sx = idx - sy * lw;
        float r, g, b;
        sample_surface_rgb_v2(in_surf, lx_base + sx, ly_base + sy, r, g, b);
        s_r[sy][sx] = r;
        s_g[sy][sx] = g;
        s_b[sy][sx] = b;
    }
    __syncthreads();

    // One thread emits a 2x2 output block (1 UV sample + 4 Y samples)
    const int bx = block_ox0 + static_cast<int>(threadIdx.x) * 2;
    const int by = block_oy0 + static_cast<int>(threadIdx.y) * 2;
    if (bx + 1 >= out_surf.width || by + 1 >= out_surf.height) return;

    const int ps = 2 * scale;
    const int phase_n = ps * ps;
    const float inv_s = 1.0f / static_cast<float>(scale);
    float rs = 0.0f, gs = 0.0f, bs = 0.0f;

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int dy_i = i >> 1;
        const int dx_i = i & 1;
        const int oy = by + dy_i;
        const int ox = bx + dx_i;
        const float y_in = (static_cast<float>(oy) + 0.5f) * inv_s - 0.5f;
        const float x_in = (static_cast<float>(ox) + 0.5f) * inv_s - 0.5f;
        const int yi = static_cast<int>(floorf(y_in));
        const int xi = static_cast<int>(floorf(x_in));
        const float ty = y_in - static_cast<float>(yi);
        const float tx = x_in - static_cast<float>(xi);

        float wy[4], wx[4];
        float sy_w = 0.0f, sx_w = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            wy[k] = keys_cubic_weight(ty - static_cast<float>(k - 1));
            wx[k] = keys_cubic_weight(tx - static_cast<float>(k - 1));
            sy_w += wy[k];
            sx_w += wx[k];
        }
        const float norm = 1.0f / (sy_w * sx_w);
        const int sy0 = yi - 1 - ly_base;
        const int sx0 = xi - 1 - lx_base;
        float br = 0.0f, bg = 0.0f, bb = 0.0f;
        #pragma unroll
        for (int ky = 0; ky < 4; ++ky) {
            const float wk = wy[ky];
            float rr = 0.0f, rg = 0.0f, rb = 0.0f;
            #pragma unroll
            for (int kx = 0; kx < 4; ++kx) {
                const float w = wx[kx];
                rr += s_r[sy0 + ky][sx0 + kx] * w;
                rg += s_g[sy0 + ky][sx0 + kx] * w;
                rb += s_b[sy0 + ky][sx0 + kx] * w;
            }
            br += rr * wk;
            bg += rg * wk;
            bb += rb * wk;
        }
        const int cy = oy / ps;
        const int cx = ox / ps;
        const int py = oy - cy * ps;
        const int px = ox - cx * ps;
        const __half* hptr = head_nhwc + (static_cast<size_t>(cy) * cw + cx) * out_c_pad;
        const int ph = py * ps + px;
        float r = fminf(fmaxf(br * norm + __half2float(hptr[0 * phase_n + ph]), 0.0f), 1.0f);
        float g = fminf(fmaxf(bg * norm + __half2float(hptr[1 * phase_n + ph]), 0.0f), 1.0f);
        float b = fminf(fmaxf(bb * norm + __half2float(hptr[2 * phase_n + ph]), 0.0f), 1.0f);
        rs += r; gs += g; bs += b;
        float yf = out_surf.bt709 ? (0.2126f * r + 0.7152f * g + 0.0722f * b)
                                  : (0.2990f * r + 0.5870f * g + 0.1140f * b);
        if (out_surf.is_p010) {
            float y10 = out_surf.full_range ? (yf * 1023.0f) : (yf * 876.0f + 64.0f);
            reinterpret_cast<uint16_t*>(out_surf.y + static_cast<size_t>(oy) * out_surf.y_pitch)[ox] =
                static_cast<uint16_t>(min(max(__float2int_rn(y10), 0), 1023)) << 6;
        } else {
            float y8 = out_surf.full_range ? (yf * 255.0f) : (yf * 219.0f + 16.0f);
            out_surf.y[static_cast<size_t>(oy) * out_surf.y_pitch + ox] =
                static_cast<uint8_t>(min(max(__float2int_rn(y8), 0), 255));
        }
    }
    float ra = rs * 0.25f, ga = gs * 0.25f, ba = bs * 0.25f;
    float uf = out_surf.bt709 ? (-0.114572f * ra - 0.385428f * ga + 0.5f * ba)
                              : (-0.168736f * ra - 0.331264f * ga + 0.5f * ba);
    float vf = out_surf.bt709 ? (0.5f * ra - 0.454153f * ga - 0.045847f * ba)
                              : (0.5f * ra - 0.418688f * ga - 0.081312f * ba);
    if (out_surf.is_p010) {
        uint16_t* uvr = reinterpret_cast<uint16_t*>(out_surf.uv + static_cast<size_t>(by >> 1) * out_surf.uv_pitch) + bx;
        uvr[0] = static_cast<uint16_t>(min(max(__float2int_rn((out_surf.full_range ? uf * 1023.0f : uf * 896.0f) + 512.0f), 0), 1023)) << 6;
        uvr[1] = static_cast<uint16_t>(min(max(__float2int_rn((out_surf.full_range ? vf * 1023.0f : vf * 896.0f) + 512.0f), 0), 1023)) << 6;
    } else {
        uint8_t* uvr = out_surf.uv + static_cast<size_t>(by >> 1) * out_surf.uv_pitch + bx;
        uvr[0] = static_cast<uint8_t>(min(max(__float2int_rn((out_surf.full_range ? uf * 255.0f : uf * 224.0f) + 128.0f), 0), 255));
        uvr[1] = static_cast<uint8_t>(min(max(__float2int_rn((out_surf.full_range ? vf * 255.0f : vf * 224.0f) + 128.0f), 0), 255));
    }
}

void cuda_check(cudaError_t err, const char* msg) {
    if (err != cudaSuccess) throw std::runtime_error(std::string(msg) + ": " + cudaGetErrorString(err));
}

}  // namespace

NativeAniResV2Backend::NativeAniResV2Backend(
    const std::string& model_path,
    KernelVariant kernel_override,
    Precision precision
)
    : model_(load_asr_model(model_path)),
      gpu_info_(detect_gpu_info(0)),
      precision_(precision),
      active_kernel_(resolve_kernel_variant(kernel_override, gpu_info_, precision)) {
    if (!model_.is_v2) {
        throw std::runtime_error("NativeAniResV2Backend requires an ASR2 model");
    }
    if (active_kernel_ == KernelVariant::Dp4aInt8) {
        precision_ = Precision::INT8;
    }
    const int C = static_cast<int>(model_.width());
    const int E = static_cast<int>(model_.expand());
    const int B = static_cast<int>(model_.blocks());
    const int s = static_cast<int>(model_.scale());
    out_c_logical_ = 3 * (2 * s) * (2 * s);
    out_c_pad_ = ((out_c_logical_ + 15) / 16) * 16;

    cuda_check(cudaMalloc(&d_weights_, model_.payload.size()), "cudaMalloc v2 weights");
    cuda_check(cudaMemcpy(d_weights_, model_.payload.data(), model_.payload.size(), cudaMemcpyHostToDevice),
               "cudaMemcpy v2 weights");

    const __half* ptr = reinterpret_cast<const __half*>(d_weights_);
    w_stem_ = ptr; ptr += 9 * 16 * C;
    b_stem_ = ptr; ptr += C;
    blocks_.resize(B);
    for (int i = 0; i < B; ++i) {
        blocks_[i].w0 = ptr; ptr += 9 * C * E;
        blocks_[i].b0 = ptr; ptr += E;
        blocks_[i].w1 = ptr; ptr += 9 * E * C;
        blocks_[i].b1 = ptr; ptr += C;
        if (model_.gate_kind() != GateKind::None) {
            blocks_[i].wg = ptr; ptr += C * C;
            blocks_[i].bg = ptr; ptr += C;
        }
    }
    w_head_ = ptr; ptr += 9 * C * out_c_pad_;
    b_head_ = ptr; ptr += out_c_pad_;

    const char* env_dp4a = std::getenv("ANIRES_FORCE_DP4A");
    const bool force_dp4a = env_dp4a && env_dp4a[0] == '1';
    if (force_dp4a && gpu_info_.has_dp4a) {
        active_kernel_ = KernelVariant::Dp4aInt8;
        precision_ = Precision::INT8;
    }

    if (precision_ == Precision::INT8 || active_kernel_ == KernelVariant::Dp4aInt8) {
        if ((C % 4) != 0 || (E % 4) != 0) {
            throw std::runtime_error("DP4A INT8 ASR2 requires C and E divisible by 4");
        }
        allocate_int8_weights();
    }

    const char* arch_tag = (active_kernel_ == KernelVariant::Dp4aInt8) ? "dp4a-int8"
                         : (active_kernel_ == KernelVariant::SimtFp32 || !gpu_info_.has_tensor_cores) ? "simt-fp32"
                         : (gpu_info_.cc_major >= 8) ? "mma-sm80" : "wmma-sm75";
    backend_name_ = std::string("native-v2-p2-exp-") + arch_tag + "-" +
                    std::to_string(C) + "x" + std::to_string(E) + "b" + std::to_string(B);
}

void NativeAniResV2Backend::allocate_int8_weights() {
    const int C = static_cast<int>(model_.width());
    const int E = static_cast<int>(model_.expand());
    const size_t w0_i32 = 9 * static_cast<size_t>(E) * (C / 4);
    const size_t w1_i32 = 9 * static_cast<size_t>(C) * (E / 4);
    const size_t align = 256;
    const size_t q_bytes = ((blocks_.size() * (w0_i32 + w1_i32) * sizeof(int32_t) + align - 1) / align) * align;
    const size_t sc_bytes = blocks_.size() * static_cast<size_t>(E + C) * sizeof(float);

    cuda_check(cudaMalloc(&d_int8_weights_, q_bytes + sc_bytes), "cudaMalloc v2 int8 weights");
    int32_t* qp = static_cast<int32_t*>(d_int8_weights_);
    float* sp = reinterpret_cast<float*>(static_cast<uint8_t*>(d_int8_weights_) + q_bytes);

    cudaStream_t init_stream = nullptr;
    cuda_check(cudaStreamCreate(&init_stream), "cudaStreamCreate v2 int8 init");
    for (auto& blk : blocks_) {
        blk.w0_i8 = qp; qp += w0_i32;
        blk.w0_i8_sc = sp; sp += E;
        launch_quantize_weights_int8(blk.w0, blk.w0_i8, blk.w0_i8_sc, 9, C, E, init_stream);

        blk.w1_i8 = qp; qp += w1_i32;
        blk.w1_i8_sc = sp; sp += C;
        launch_quantize_weights_int8(blk.w1, blk.w1_i8, blk.w1_i8_sc, 9, E, C, init_stream);
    }
    cuda_check(cudaStreamSynchronize(init_stream), "v2 int8 weight quantization sync");
    cudaStreamDestroy(init_stream);
}

NativeAniResV2Backend::~NativeAniResV2Backend() {
    if (d_int8_weights_) cudaFree(d_int8_weights_);
    if (d_weights_) cudaFree(d_weights_);
    if (d_feat_a_) cudaFree(d_feat_a_);
    if (d_feat_b_) cudaFree(d_feat_b_);
    if (d_exp_) cudaFree(d_exp_);
    if (d_head_) cudaFree(d_head_);
}

void NativeAniResV2Backend::ensure_workspace(int cw, int ch, int out_c_pad) {
    if (cw <= ws_cw_ && ch <= ws_ch_ && d_feat_a_) return;
    if (d_feat_a_) cudaFree(d_feat_a_);
    if (d_feat_b_) cudaFree(d_feat_b_);
    if (d_exp_) cudaFree(d_exp_);
    if (d_head_) cudaFree(d_head_);
    const int C = static_cast<int>(model_.width());
    const int E = static_cast<int>(model_.expand());
    size_t px = static_cast<size_t>(cw) * ch;
    size_t b_c = px * C * sizeof(__half);
    size_t b_e = px * E * sizeof(__half);
    size_t b_h = px * out_c_pad * sizeof(__half);
    cuda_check(cudaMalloc(&d_feat_a_, b_c), "cudaMalloc v2 feat_a");
    cuda_check(cudaMalloc(&d_feat_b_, b_c), "cudaMalloc v2 feat_b");
    cuda_check(cudaMalloc(&d_exp_, b_e), "cudaMalloc v2 exp");
    cuda_check(cudaMalloc(&d_head_, b_h), "cudaMalloc v2 head");
    ws_cw_ = cw;
    ws_ch_ = ch;
    workspace_bytes_ = 2 * b_c + b_e + b_h;
}

namespace {

// ---------------------------------------------------------------------------
// SIMT FP16-storage / FP32-accumulation ASR2 kernels (Pascal SM61 & GTX 16 SM75)
// ---------------------------------------------------------------------------
template <bool FROM_SURFACE>
__global__ void p2_stem_simt_fp32_kernel(
    const __half* __restrict__ in_nchw,
    FrameDesc in_surf,
    int in_w, int in_h,
    const __half* __restrict__ w_kio,  // [9, 16, C]
    const __half* __restrict__ bias,   // [C]
    __half* __restrict__ out_nhwc,
    int cw, int ch, int C
) {
    constexpr int TW = 8, TH = 8;
    const int bx = blockIdx.x * TW;
    const int by = blockIdx.y * TH;
    const int oc_base = blockIdx.z * 32;
    const int tid = threadIdx.x;  // 128 threads: 2 threads per pixel, 16 ch/thread
    __shared__ __half s_in[TH + 2][TW + 2][16];

    for (int idx = tid; idx < (TH + 2) * (TW + 2); idx += blockDim.x) {
        int sy = idx / (TW + 2);
        int sx = idx % (TW + 2);
        int gy = by + sy - 1;
        int gx = bx + sx - 1;
        __half* dst = s_in[sy][sx];
        if (gx < 0 || gx >= cw || gy < 0 || gy >= ch) {
            #pragma unroll
            for (int c = 0; c < 16; ++c) dst[c] = __float2half(0.0f);
        } else {
            #pragma unroll
            for (int py = 0; py < 2; ++py) {
                int y = gy * 2 + py;
                #pragma unroll
                for (int px = 0; px < 2; ++px) {
                    int x = gx * 2 + px;
                    int ph = py * 2 + px;
                    if (x < in_w && y < in_h) {
                        if constexpr (FROM_SURFACE) {
                            float r, g, b;
                            sample_surface_rgb_v2(in_surf, x, y, r, g, b);
                            dst[ph] = __float2half(r);
                            dst[4 + ph] = __float2half(g);
                            dst[8 + ph] = __float2half(b);
                        } else {
                            size_t pl = static_cast<size_t>(in_h) * in_w;
                            size_t oi = static_cast<size_t>(y) * in_w + x;
                            dst[ph] = __ldg(&in_nchw[oi]);
                            dst[4 + ph] = __ldg(&in_nchw[pl + oi]);
                            dst[8 + ph] = __ldg(&in_nchw[2 * pl + oi]);
                        }
                    } else {
                        dst[ph] = __float2half(0.0f);
                        dst[4 + ph] = __float2half(0.0f);
                        dst[8 + ph] = __float2half(0.0f);
                    }
                }
            }
            #pragma unroll
            for (int c = 12; c < 16; ++c) dst[c] = __float2half(0.0f);
        }
    }
    __syncthreads();

    const int px = tid >> 1;
    const int half_g = tid & 1;
    const int ly = px / TW;
    const int lx = px % TW;
    const int gx = bx + lx;
    const int gy = by + ly;
    if (gx >= cw || gy >= ch) return;

    const int oc_off = oc_base + half_g * 16;
    float acc[16];
    #pragma unroll
    for (int o = 0; o < 16; ++o) acc[o] = (oc_off + o < C) ? __half2float(__ldg(&bias[oc_off + o])) : 0.0f;

    for (int ky = 0; ky < 3; ++ky) {
        for (int kx = 0; kx < 3; ++kx) {
            const __half* src = s_in[ly + ky][lx + kx];
            const __half* wk = w_kio + (ky * 3 + kx) * 16 * C;
            #pragma unroll
            for (int ic = 0; ic < 12; ++ic) {
                float a = __half2float(src[ic]);
                const __half* wr = wk + ic * C + oc_off;
                #pragma unroll
                for (int o = 0; o < 16; ++o) {
                    if (oc_off + o < C) acc[o] = fmaf(a, __half2float(__ldg(&wr[o])), acc[o]);
                }
            }
        }
    }
    __half* dst = out_nhwc + (static_cast<size_t>(gy) * cw + gx) * C + oc_off;
    #pragma unroll
    for (int o = 0; o < 16; ++o) {
        if (oc_off + o < C) dst[o] = __float2half(acc[o] > 0.0f ? acc[o] : 0.0f);
    }
}

template <bool ACT_RELU>
__global__ void conv3x3_simt_fp32_nhwc_kernel(
    const __half* __restrict__ in_nhwc,
    const __half* __restrict__ w_kio,
    const __half* __restrict__ bias,
    const __half* __restrict__ res_nhwc,
    __half* __restrict__ out_nhwc,
    int cw, int ch, int C_in, int C_out
) {
    // Shared-memory tiled + 4x4 register-blocked implicit-GEMM.
    // Tile: 8x16 = 128 px/CTA, BN=32, BK=16, 256 threads (32 px-groups x 8 ch-groups).
    constexpr int TW = 16, TH = 8, IN_W = TW + 2, IN_H = TH + 2;
    constexpr int BN = 32, BK = 16;
    __shared__ alignas(16) __half s_in[IN_H][IN_W][BK];  // 5,760 B
    __shared__ alignas(16) __half s_w[BK][BN];           // 1,024 B

    const int bx = blockIdx.x * TW;
    const int by = blockIdx.y * TH;
    const int oc_base = blockIdx.z * BN;
    const int tid = threadIdx.x;
    const int pg = tid >> 3;   // 0..31 -> 4 pixels each (128 px)
    const int cg = tid & 7;    // 0..7  -> 4 output channels each (32 ch)
    const int p0 = pg * 4;
    const int oc0 = cg * 4;

    int lx[4], ly[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int p = p0 + i;
        ly[i] = p / TW;
        lx[i] = p % TW;
    }

    float acc[4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        #pragma unroll
        for (int o = 0; o < 4; ++o) {
            int goc = oc_base + oc0 + o;
            acc[i][o] = (goc < C_out) ? __half2float(__ldg(&bias[goc])) : 0.0f;
        }
    }

    const uint4 zero4 = make_uint4(0, 0, 0, 0);
    for (int ic_base = 0; ic_base < C_in; ic_base += BK) {
        // Cooperatively load [10][18][16] FP16 tile via uint4 (8 halves each).
        for (int idx = tid; idx < IN_H * IN_W * 2; idx += 256) {
            int pix = idx >> 1;
            int c8 = (idx & 1) << 3;
            int sy = pix / IN_W;
            int sx = pix % IN_W;
            int gy = by + sy - 1;
            int gx = bx + sx - 1;
            if (gx >= 0 && gx < cw && gy >= 0 && gy < ch && (ic_base + c8) < C_in) {
                *reinterpret_cast<uint4*>(&s_in[sy][sx][c8]) =
                    *reinterpret_cast<const uint4*>(in_nhwc + (static_cast<size_t>(gy) * cw + gx) * C_in + ic_base + c8);
            } else {
                *reinterpret_cast<uint4*>(&s_in[sy][sx][c8]) = zero4;
            }
        }
        __syncthreads();

        #pragma unroll
        for (int ky = 0; ky < 3; ++ky) {
            #pragma unroll
            for (int kx = 0; kx < 3; ++kx) {
                // Load s_w[16][32] = 64 uint4 vectors once per CTA for this tap.
                if (tid < 64) {
                    int r = tid >> 2;
                    int c8 = (tid & 3) << 3;
                    int gic = ic_base + r;
                    int goc = oc_base + c8;
                    if (gic < C_in && goc < C_out) {
                        *reinterpret_cast<uint4*>(&s_w[r][c8]) =
                            *reinterpret_cast<const uint4*>(w_kio + ((ky * 3 + kx) * C_in + gic) * C_out + goc);
                    } else {
                        *reinterpret_cast<uint4*>(&s_w[r][c8]) = zero4;
                    }
                }
                __syncthreads();

                #pragma unroll
                for (int k = 0; k < BK; ++k) {
                    float wv[4];
                    #pragma unroll
                    for (int o = 0; o < 4; ++o) wv[o] = __half2float(s_w[k][oc0 + o]);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        float av = __half2float(s_in[ly[i] + ky][lx[i] + kx][k]);
                        #pragma unroll
                        for (int o = 0; o < 4; ++o) acc[i][o] = fmaf(av, wv[o], acc[i][o]);
                    }
                }
                __syncthreads();
            }
        }
    }

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int gx = bx + lx[i];
        int gy = by + ly[i];
        if (gx >= cw || gy >= ch) continue;
        size_t oi = (static_cast<size_t>(gy) * cw + gx) * C_out + oc_base + oc0;
        #pragma unroll
        for (int o = 0; o < 4; ++o) {
            if (oc_base + oc0 + o < C_out) {
                float v = acc[i][o];
                if (res_nhwc != nullptr) v += __half2float(__ldg(&res_nhwc[oi + o]));
                if constexpr (ACT_RELU) v = (v > 0.0f) ? v : 0.0f;
                out_nhwc[oi + o] = __float2half(v);
            }
        }
    }
}

__global__ void gate_1x1_res_simt_fp32_kernel(
    const __half* __restrict__ x_nhwc,
    const __half* __restrict__ r_nhwc,
    const __half* __restrict__ wg_io,
    const __half* __restrict__ bg,
    GateKind gate_kind,
    __half* __restrict__ out_nhwc,
    int total_px, int C
) {
    // Shared-memory tiled 4x4 register-blocked 1x1 gate GEMM (zero local-memory spill).
    // Tile: BM=32 px, BN=32 ch, BK=32, 256 threads (8 px-groups x 8 ch-groups).
    constexpr int BM = 32, BN = 32, BK = 32;
    __shared__ alignas(16) __half s_r[BM][BK];  // 2,048 B
    __shared__ alignas(16) __half s_w[BK][BN];  // 2,048 B

    const int p_base = blockIdx.x * BM;
    const int oc_base = blockIdx.y * BN;
    const int tid = threadIdx.x;
    const int pg = tid >> 3;  // 0..31 -> wait: 256 / 8 = 32, so 1 px? Use pg=tid>>3 (0..31) x cg=tid&7 (0..7)
    const int oc0 = (tid & 7) * 4;
    const int gp = p_base + pg;

    float acc[4];
    #pragma unroll
    for (int o = 0; o < 4; ++o) {
        int goc = oc_base + oc0 + o;
        acc[o] = (goc < C) ? __half2float(__ldg(&bg[goc])) : 0.0f;
    }

    const uint4 zero4 = make_uint4(0, 0, 0, 0);
    for (int ic_base = 0; ic_base < C; ic_base += BK) {
        // Load s_r[32][32] = 128 uint4 vectors + s_w[32][32] = 128 uint4 vectors = 256 threads!
        if (tid < 128) {
            int r = tid >> 2;
            int c8 = (tid & 3) << 3;
            int rp = p_base + r;
            if (rp < total_px && (ic_base + c8) < C) {
                *reinterpret_cast<uint4*>(&s_r[r][c8]) =
                    *reinterpret_cast<const uint4*>(r_nhwc + static_cast<size_t>(rp) * C + ic_base + c8);
            } else {
                *reinterpret_cast<uint4*>(&s_r[r][c8]) = zero4;
            }
        } else {
            int wtid = tid - 128;
            int r = wtid >> 2;
            int c8 = (wtid & 3) << 3;
            int gic = ic_base + r;
            int goc = oc_base + c8;
            if (gic < C && goc < C) {
                *reinterpret_cast<uint4*>(&s_w[r][c8]) =
                    *reinterpret_cast<const uint4*>(wg_io + static_cast<size_t>(gic) * C + goc);
            } else {
                *reinterpret_cast<uint4*>(&s_w[r][c8]) = zero4;
            }
        }
        __syncthreads();

        #pragma unroll
        for (int k = 0; k < BK; ++k) {
            float rv = __half2float(s_r[pg][k]);
            #pragma unroll
            for (int o = 0; o < 4; ++o) {
                acc[o] = fmaf(rv, __half2float(s_w[k][oc0 + o]), acc[o]);
            }
        }
        __syncthreads();
    }

    if (gp >= total_px) return;
    const size_t off = static_cast<size_t>(gp) * C + oc_base + oc0;
    #pragma unroll
    for (int o = 0; o < 4; ++o) {
        if (oc_base + oc0 + o < C) {
            float g = acc[o];
            if (gate_kind == GateKind::Tanh) g = 0.5f * tanhf(g);
            float xv = __half2float(__ldg(&x_nhwc[off + o]));
            float rv = __half2float(__ldg(&r_nhwc[off + o]));
            out_nhwc[off + o] = __float2half((xv + rv) * (1.0f + g));
        }
    }
}

// ---------------------------------------------------------------------------
// Mixed-Precision DP4A INT8 ASR2 3x3 conv (shared-memory tiled + 4x4 reg blocked)
// ---------------------------------------------------------------------------
__device__ __forceinline__ int8_t v2_clamp_i8_sym(float v) {
    int q = __float2int_rn(v);
    return static_cast<int8_t>(max(-127, min(127, q)));
}

__device__ __forceinline__ int32_t v2_dp4a_i8(int32_t a4, int32_t b4, int32_t c) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
    return __dp4a(a4, b4, c);
#else
    const int8_t* a = reinterpret_cast<const int8_t*>(&a4);
    const int8_t* b = reinterpret_cast<const int8_t*>(&b4);
    return c + int32_t(a[0]) * int32_t(b[0]) + int32_t(a[1]) * int32_t(b[1])
             + int32_t(a[2]) * int32_t(b[2]) + int32_t(a[3]) * int32_t(b[3]);
#endif
}

template <bool ACT_RELU>
__global__ void conv3x3_dp4a_int8_nhwc_kernel(
    const __half* __restrict__ in_nhwc,
    const int32_t* __restrict__ w_i8_koi4,  // [9, C_out, C_in/4]
    const float* __restrict__ w_scale,      // [C_out]
    const __half* __restrict__ bias,        // [C_out]
    const __half* __restrict__ res_nhwc,
    __half* __restrict__ out_nhwc,
    int cw, int ch, int C_in, int C_out
) {
    // Tile: 8x16 = 128 px/CTA, BN=32, BK=32 (BK4=8 int32_t), 256 threads (32 px-groups x 8 ch-groups).
    constexpr int TW = 16, TH = 8, IN_W = TW + 2, IN_H = TH + 2, IN_PX = IN_W * IN_H;
    constexpr int BN = 32, BK = 32, BK4 = BK / 4;
    __shared__ float s_act_sc[IN_PX];              // 720 B
    __shared__ float s_act_inv[IN_PX];             // 720 B
    __shared__ int32_t s_in_q[IN_H][IN_W][BK4];    // 5,760 B
    __shared__ int32_t s_w_q[BN][BK4];             // 1,024 B

    const int bx = blockIdx.x * TW;
    const int by = blockIdx.y * TH;
    const int oc_base = blockIdx.z * BN;
    const int tid = threadIdx.x;
    const int C_in4 = C_in >> 2;
    const int pg = tid >> 3;   // 0..31 -> 4 pixels each
    const int cg = tid & 7;    // 0..7  -> 4 output channels each
    const int p0 = pg * 4;
    const int oc0 = cg * 4;

    int lx[4], ly[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int p = p0 + i;
        ly[i] = p / TW;
        lx[i] = p % TW;
    }

    // Pass 1: compute exact per-pixel amax & symmetric INT8 scale once across full C_in.
    if (tid < IN_PX) {
        const int sy = tid / IN_W;
        const int sx = tid % IN_W;
        const int gy = by + sy - 1;
        const int gx = bx + sx - 1;
        if (gx >= 0 && gx < cw && gy >= 0 && gy < ch) {
            const uint4* src4 = reinterpret_cast<const uint4*>(in_nhwc + (static_cast<size_t>(gy) * cw + gx) * C_in);
            const int n_vec = C_in >> 3;
            float amax = 0.0f;
            for (int v = 0; v < n_vec; ++v) {
                uint4 raw = __ldg(&src4[v]);
                const __half2* h2 = reinterpret_cast<const __half2*>(&raw);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 f = __half22float2(h2[j]);
                    amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
                }
            }
            s_act_sc[tid] = amax / 127.0f;
            s_act_inv[tid] = (amax > 1e-8f) ? (127.0f / amax) : 0.0f;
        } else {
            s_act_sc[tid] = 0.0f;
            s_act_inv[tid] = 0.0f;
        }
    }
    __syncthreads();

    float acc_f[4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int o = 0; o < 4; ++o)
            acc_f[i][o] = 0.0f;

    // Pass 2: iterate BK=32 channel slices with shared-memory quantized tiles + 4x4 __dp4a blocking.
    for (int ic_base = 0; ic_base < C_in; ic_base += BK) {
        const int g_base = ic_base >> 2;
        const int rem_g = min(BK4, C_in4 - g_base);
        // Quantize [10][18][8] int32_t cooperatively (1 thread per pixel).
        if (tid < IN_PX) {
            const int sy = tid / IN_W;
            const int sx = tid % IN_W;
            const float inv_sc = s_act_inv[tid];
            if (inv_sc > 0.0f) {
                const int gy = by + sy - 1;
                const int gx = bx + sx - 1;
                const __half* src = in_nhwc + (static_cast<size_t>(gy) * cw + gx) * C_in + ic_base;
                for (int g = 0; g < BK4; ++g) {
                    if (g < rem_g) {
                        const int c0 = g << 2;
                        uint32_t p = 0;
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            uint8_t b = static_cast<uint8_t>(v2_clamp_i8_sym(__half2float(__ldg(&src[c0 + j])) * inv_sc));
                            p |= (static_cast<uint32_t>(b) << (j * 8));
                        }
                        s_in_q[sy][sx][g] = static_cast<int32_t>(p);
                    } else {
                        s_in_q[sy][sx][g] = 0;
                    }
                }
            } else {
                #pragma unroll
                for (int g = 0; g < BK4; ++g) s_in_q[sy][sx][g] = 0;
            }
        }
        __syncthreads();

        #pragma unroll
        for (int ky = 0; ky < 3; ++ky) {
            #pragma unroll
            for (int kx = 0; kx < 3; ++kx) {
                // Load s_w_q[32][8] = 256 int32_t words (1 word per thread!).
                const int wo = tid >> 3;
                const int wg = tid & 7;
                const int goc = oc_base + wo;
                if (goc < C_out && wg < rem_g) {
                    s_w_q[wo][wg] = __ldg(&w_i8_koi4[((ky * 3 + kx) * C_out + goc) * C_in4 + g_base + wg]);
                } else {
                    s_w_q[wo][wg] = 0;
                }
                __syncthreads();

                int32_t tap[4][4];
                #pragma unroll
                for (int i = 0; i < 4; ++i)
                    #pragma unroll
                    for (int o = 0; o < 4; ++o)
                        tap[i][o] = 0;

                #pragma unroll
                for (int g = 0; g < BK4; ++g) {
                    int32_t wv[4];
                    #pragma unroll
                    for (int o = 0; o < 4; ++o) wv[o] = s_w_q[oc0 + o][g];
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        int32_t av = s_in_q[ly[i] + ky][lx[i] + kx][g];
                        #pragma unroll
                        for (int o = 0; o < 4; ++o) tap[i][o] = v2_dp4a_i8(av, wv[o], tap[i][o]);
                    }
                }

                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float a_sc = s_act_sc[(ly[i] + ky) * IN_W + (lx[i] + kx)];
                    if (a_sc > 0.0f) {
                        #pragma unroll
                        for (int o = 0; o < 4; ++o) {
                            acc_f[i][o] = fmaf(static_cast<float>(tap[i][o]), a_sc, acc_f[i][o]);
                        }
                    }
                }
                __syncthreads();
            }
        }
    }

    float ws[4], bs[4];
    #pragma unroll
    for (int o = 0; o < 4; ++o) {
        int goc = oc_base + oc0 + o;
        ws[o] = (goc < C_out) ? __ldg(&w_scale[goc]) : 0.0f;
        bs[o] = (goc < C_out) ? __half2float(__ldg(&bias[goc])) : 0.0f;
    }

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int gx = bx + lx[i];
        int gy = by + ly[i];
        if (gx >= cw || gy >= ch) continue;
        size_t oi = (static_cast<size_t>(gy) * cw + gx) * C_out + oc_base + oc0;
        #pragma unroll
        for (int o = 0; o < 4; ++o) {
            if (oc_base + oc0 + o < C_out) {
                float v = fmaf(acc_f[i][o], ws[o], bs[o]);
                if (res_nhwc != nullptr) v += __half2float(__ldg(&res_nhwc[oi + o]));
                if constexpr (ACT_RELU) v = (v > 0.0f) ? v : 0.0f;
                out_nhwc[oi + o] = __float2half(v);
            }
        }
    }
}

static bool v2_use_simt(const GpuInfo& info, KernelVariant active_kernel) {
    static const bool env_force = []() {
        const char* v = std::getenv("ANIRES_FORCE_SIMT");
        return v && v[0] == '1';
    }();
    return active_kernel == KernelVariant::SimtFp32 || !info.has_tensor_cores || env_force;
}

static bool v2_use_dp4a(const GpuInfo& info, KernelVariant active_kernel, Precision precision) {
    static const bool env_force = []() {
        const char* v = std::getenv("ANIRES_FORCE_DP4A");
        return v && v[0] == '1';
    }();
    return info.has_dp4a && (active_kernel == KernelVariant::Dp4aInt8 || precision == Precision::INT8 || env_force);
}

void launch_v2_body_and_head(
    const GpuInfo& gpu_info,
    KernelVariant active_kernel,
    Precision precision,
    const std::vector<V2BlockWeights>& blocks,
    GateKind gate_kind,
    const __half* w_head,
    const __half* b_head,
    __half* d_feat_a,
    __half* d_feat_b,
    __half* d_exp,
    __half* d_head,
    int cw, int ch, int C, int E, int out_c_pad,
    cudaStream_t stream
) {
    const int total_px = cw * ch;
    if (v2_use_dp4a(gpu_info, active_kernel, precision)) {
        const dim3 grid_e((cw + 15) / 16, (ch + 7) / 8, (E + 31) / 32);
        const dim3 grid_c((cw + 15) / 16, (ch + 7) / 8, (C + 31) / 32);
        const dim3 grid_h((cw + 15) / 16, (ch + 7) / 8, (out_c_pad + 31) / 32);
        const dim3 grid_g((total_px + 31) / 32, (C + 31) / 32);
        __half* cur = d_feat_a;
        __half* nxt = d_feat_b;
        for (const auto& blk : blocks) {
            conv3x3_dp4a_int8_nhwc_kernel<true><<<grid_e, 256, 0, stream>>>(
                cur, blk.w0_i8, blk.w0_i8_sc, blk.b0, nullptr, d_exp, cw, ch, C, E
            );
            if (gate_kind == GateKind::None || blk.wg == nullptr) {
                conv3x3_dp4a_int8_nhwc_kernel<false><<<grid_c, 256, 0, stream>>>(
                    d_exp, blk.w1_i8, blk.w1_i8_sc, blk.b1, cur, nxt, cw, ch, E, C
                );
                std::swap(cur, nxt);
            } else {
                conv3x3_dp4a_int8_nhwc_kernel<false><<<grid_c, 256, 0, stream>>>(
                    d_exp, blk.w1_i8, blk.w1_i8_sc, blk.b1, nullptr, nxt, cw, ch, E, C
                );
                gate_1x1_res_simt_fp32_kernel<<<grid_g, 256, 0, stream>>>(
                    cur, nxt, blk.wg, blk.bg, gate_kind, cur, total_px, C
                );
            }
        }
        // Keep head in FP16-storage/FP32-acc for restoration fidelity.
        conv3x3_simt_fp32_nhwc_kernel<false><<<grid_h, 256, 0, stream>>>(
            cur, w_head, b_head, nullptr, d_head, cw, ch, C, out_c_pad
        );
    } else if (v2_use_simt(gpu_info, active_kernel)) {
        const dim3 grid_e((cw + 15) / 16, (ch + 7) / 8, (E + 31) / 32);
        const dim3 grid_c((cw + 15) / 16, (ch + 7) / 8, (C + 31) / 32);
        const dim3 grid_h((cw + 15) / 16, (ch + 7) / 8, (out_c_pad + 31) / 32);
        const dim3 grid_g((total_px + 31) / 32, (C + 31) / 32);
        __half* cur = d_feat_a;
        __half* nxt = d_feat_b;
        for (const auto& blk : blocks) {
            conv3x3_simt_fp32_nhwc_kernel<true><<<grid_e, 256, 0, stream>>>(
                cur, blk.w0, blk.b0, nullptr, d_exp, cw, ch, C, E
            );
            if (gate_kind == GateKind::None || blk.wg == nullptr) {
                conv3x3_simt_fp32_nhwc_kernel<false><<<grid_c, 256, 0, stream>>>(
                    d_exp, blk.w1, blk.b1, cur, nxt, cw, ch, E, C
                );
                std::swap(cur, nxt);
            } else {
                conv3x3_simt_fp32_nhwc_kernel<false><<<grid_c, 256, 0, stream>>>(
                    d_exp, blk.w1, blk.b1, nullptr, nxt, cw, ch, E, C
                );
                gate_1x1_res_simt_fp32_kernel<<<grid_g, 256, 0, stream>>>(
                    cur, nxt, blk.wg, blk.bg, gate_kind, cur, total_px, C
                );
            }
        }
        conv3x3_simt_fp32_nhwc_kernel<false><<<grid_h, 256, 0, stream>>>(
            cur, w_head, b_head, nullptr, d_head, cw, ch, C, out_c_pad
        );
    } else if (gpu_info.cc_major >= 8) {
        constexpr size_t conv_smem = 23616;  // 10*18*40*2 + 2*32*72*2
        constexpr size_t gate_smem = 29696;  // 2*128*40*2 + 2*32*72*2
        const int gx = (cw + 15) / 16;
        const int gy = (ch + 7) / 8;
        const int swizzle_log2 = (gx >= 16) ? 2 : 0;
        const dim3 grid_e = (swizzle_log2 > 0)
            ? dim3(gx * gy, 1, (E + 63) / 64)
            : dim3(gx, gy, (E + 63) / 64);
        const dim3 grid_c = (swizzle_log2 > 0)
            ? dim3(gx * gy, 1, (C + 63) / 64)
            : dim3(gx, gy, (C + 63) / 64);
        const dim3 grid_h = (swizzle_log2 > 0)
            ? dim3(gx * gy, 1, (out_c_pad + 63) / 64)
            : dim3(gx, gy, (out_c_pad + 63) / 64);
        const dim3 grid_g((total_px + 127) / 128, (C + 63) / 64);

        __half* cur = d_feat_a;
        __half* nxt = d_feat_b;
        for (const auto& blk : blocks) {
            conv3x3_tc_mma_sm80_kernel<true><<<grid_e, 128, conv_smem, stream>>>(
                cur, blk.w0, blk.b0, nullptr, d_exp, cw, ch, C, E, gx, gy, swizzle_log2
            );
            if (gate_kind == GateKind::None || blk.wg == nullptr) {
                conv3x3_tc_mma_sm80_kernel<false><<<grid_c, 128, conv_smem, stream>>>(
                    d_exp, blk.w1, blk.b1, cur, nxt, cw, ch, E, C, gx, gy, swizzle_log2
                );
                std::swap(cur, nxt);
            } else {
                conv3x3_tc_mma_sm80_kernel<false><<<grid_c, 128, conv_smem, stream>>>(
                    d_exp, blk.w1, blk.b1, nullptr, nxt, cw, ch, E, C, gx, gy, swizzle_log2
                );
                gate_1x1_res_mma_sm80_kernel<<<grid_g, 128, gate_smem, stream>>>(
                    cur, nxt, blk.wg, blk.bg, gate_kind, cur, total_px, C
                );
            }
        }
        conv3x3_tc_mma_sm80_kernel<false, false><<<grid_h, 128, conv_smem, stream>>>(
            cur, w_head, b_head, nullptr, d_head, cw, ch, C, out_c_pad, gx, gy, swizzle_log2
        );
        // Copy result pointer expectation: head always reads `cur` into `d_head`
    } else {
        constexpr size_t conv_smem = 64 * 64 * sizeof(float);  // 16 KB union
        const dim3 grid_e((cw + 7) / 8, (ch + 7) / 8, (E + 63) / 64);
        const dim3 grid_c((cw + 7) / 8, (ch + 7) / 8, (C + 63) / 64);
        const dim3 grid_g((total_px + 63) / 64, (C + 63) / 64);
        const dim3 grid_h((cw + 7) / 8, (ch + 7) / 8, (out_c_pad + 63) / 64);
        __half* cur = d_feat_a;
        __half* nxt = d_feat_b;
        for (const auto& blk : blocks) {
            conv3x3_tc_nhwc_kernel<true><<<grid_e, 256, conv_smem, stream>>>(
                cur, blk.w0, blk.b0, nullptr, d_exp, cw, ch, C, E
            );
            if (gate_kind == GateKind::None || blk.wg == nullptr) {
                conv3x3_tc_nhwc_kernel<false><<<grid_c, 256, conv_smem, stream>>>(
                    d_exp, blk.w1, blk.b1, cur, nxt, cw, ch, E, C
                );
                std::swap(cur, nxt);
            } else {
                conv3x3_tc_nhwc_kernel<false><<<grid_c, 256, conv_smem, stream>>>(
                    d_exp, blk.w1, blk.b1, nullptr, nxt, cw, ch, E, C
                );
                gate_1x1_res_kernel<<<grid_g, 256, conv_smem, stream>>>(
                    cur, nxt, blk.wg, blk.bg, gate_kind, cur, total_px, C
                );
            }
        }
        conv3x3_tc_nhwc_kernel<false><<<grid_h, 256, conv_smem, stream>>>(
            cur, w_head, b_head, nullptr, d_head, cw, ch, C, out_c_pad
        );
    }
}

}  // namespace

void NativeAniResV2Backend::infer_rgb_fp16(
    const __half* in_nchw, __half* out_nchw, int width, int height, cudaStream_t stream
) {
    const int C = static_cast<int>(model_.width());
    const int E = static_cast<int>(model_.expand());
    const int s = static_cast<int>(model_.scale());
    const int cw = (width + 1) / 2;
    const int ch = (height + 1) / 2;
    ensure_workspace(cw, ch, out_c_pad_);

    FrameDesc dummy{};
    const bool use_fp32_stem = v2_use_simt(gpu_info_, active_kernel_) ||
                               v2_use_dp4a(gpu_info_, active_kernel_, precision_);
    if (use_fp32_stem) {
        dim3 stem_grid((cw + 7) / 8, (ch + 7) / 8, (C + 31) / 32);
        p2_stem_simt_fp32_kernel<false><<<stem_grid, 128, 0, stream>>>(
            in_nchw, dummy, width, height, w_stem_, b_stem_, d_feat_a_, cw, ch, C
        );
    } else if (gpu_info_.cc_major >= 8) {
        dim3 stem_grid((cw + 15) / 16, (ch + 7) / 8, (C + 63) / 64);
        p2_stem_mma_sm80_kernel<false><<<stem_grid, 128, 0, stream>>>(
            in_nchw, dummy, width, height, w_stem_, b_stem_, d_feat_a_, cw, ch, C
        );
    } else {
        dim3 stem_grid((cw + 7) / 8, (ch + 7) / 8, (C + 31) / 32);
        p2_stem_nhwc_kernel<false><<<stem_grid, 128, 0, stream>>>(
            in_nchw, dummy, width, height, w_stem_, b_stem_, d_feat_a_, cw, ch, C
        );
    }

    launch_v2_body_and_head(
        gpu_info_, active_kernel_, precision_, blocks_, model_.gate_kind(), w_head_, b_head_,
        d_feat_a_, d_feat_b_, d_exp_, d_head_, cw, ch, C, E, out_c_pad_, stream
    );

    dim3 shuf_blk(16, 16);
    dim3 shuf_grd((width * s + 15) / 16, (height * s + 15) / 16);
    p2_shuffle_skip_rgb_kernel<<<shuf_grd, shuf_blk, 0, stream>>>(
        d_head_, in_nchw, out_nchw, width, height, cw, out_c_pad_, s
    );
}

void NativeAniResV2Backend::infer_surface(
    const FrameDesc& in, const OutputFrameDesc& out, cudaStream_t stream
) {
    const int C = static_cast<int>(model_.width());
    const int E = static_cast<int>(model_.expand());
    const int s = static_cast<int>(model_.scale());
    const int cw = (in.width + 1) / 2;
    const int ch = (in.height + 1) / 2;
    ensure_workspace(cw, ch, out_c_pad_);

    const bool use_fp32_stem = v2_use_simt(gpu_info_, active_kernel_) ||
                               v2_use_dp4a(gpu_info_, active_kernel_, precision_);
    if (use_fp32_stem) {
        dim3 stem_grid((cw + 7) / 8, (ch + 7) / 8, (C + 31) / 32);
        p2_stem_simt_fp32_kernel<true><<<stem_grid, 128, 0, stream>>>(
            nullptr, in, in.width, in.height, w_stem_, b_stem_, d_feat_a_, cw, ch, C
        );
    } else if (gpu_info_.cc_major >= 8) {
        dim3 stem_grid((cw + 15) / 16, (ch + 7) / 8, (C + 63) / 64);
        p2_stem_mma_sm80_kernel<true><<<stem_grid, 128, 0, stream>>>(
            nullptr, in, in.width, in.height, w_stem_, b_stem_, d_feat_a_, cw, ch, C
        );
    } else {
        dim3 stem_grid((cw + 7) / 8, (ch + 7) / 8, (C + 31) / 32);
        p2_stem_nhwc_kernel<true><<<stem_grid, 128, 0, stream>>>(
            nullptr, in, in.width, in.height, w_stem_, b_stem_, d_feat_a_, cw, ch, C
        );
    }

    launch_v2_body_and_head(
        gpu_info_, active_kernel_, precision_, blocks_, model_.gate_kind(), w_head_, b_head_,
        d_feat_a_, d_feat_b_, d_exp_, d_head_, cw, ch, C, E, out_c_pad_, stream
    );

    dim3 shuf_blk(16, 16);
    dim3 shuf_grd(((out.width / 2) + 15) / 16, ((out.height / 2) + 15) / 16);
    p2_shuffle_skip_surface_kernel<<<shuf_grd, shuf_blk, 0, stream>>>(
        d_head_, in, out, cw, out_c_pad_, s
    );
}

}  // namespace anires
